//! HTTP + WebSocket server. Static files are compiled into the binary.
//!
//! The dashboard shows live traffic, so by default it listens on 127.0.0.1
//! only and refuses requests a web page on another site could forge:
//! foreign `Host` (DNS rebinding), foreign `Origin`, and POSTs without the
//! `x-ciphersight` header (which forces a CORS preflight that is never granted).

use std::net::SocketAddr;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{header, HeaderMap, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::json;
use tokio::sync::broadcast::error::RecvError;

use crate::capture::{self, Shared, WsMessage};

const INDEX_HTML: &str = include_str!("../static/index.html");
const APP_JS: &str = include_str!("../static/app.js");
const STYLE_CSS: &str = include_str!("../static/style.css");
const MAX_UPLOAD: usize = 1 << 30; // 1 GiB capture files

#[derive(Clone)]
struct AppState {
    shared: Arc<Shared>,
    loopback_only: bool,
}

type ApiResult = Result<Json<serde_json::Value>, (StatusCode, Json<serde_json::Value>)>;

fn api_error(code: StatusCode, msg: impl ToString) -> (StatusCode, Json<serde_json::Value>) {
    (code, Json(json!({ "error": msg.to_string() })))
}

pub async fn serve(shared: Arc<Shared>, addr: SocketAddr) -> anyhow::Result<()> {
    let state = AppState { shared, loopback_only: addr.ip().is_loopback() };
    let app = Router::new()
        .route("/", get(|| async { ([(header::CONTENT_TYPE, "text/html; charset=utf-8")], INDEX_HTML) }))
        .route("/app.js", get(|| async { ([(header::CONTENT_TYPE, "text/javascript; charset=utf-8")], APP_JS) }))
        .route("/style.css", get(|| async { ([(header::CONTENT_TYPE, "text/css; charset=utf-8")], STYLE_CSS) }))
        .route("/ws", get(ws_handler))
        .route("/api/status", get(status))
        .route("/api/interfaces", get(list_interfaces))
        .route("/api/capture/start", post(start_capture))
        .route("/api/capture/stop", post(stop_capture))
        .route("/api/replay", post(replay).layer(DefaultBodyLimit::max(MAX_UPLOAD)))
        .route("/api/clear", post(clear))
        .layer(middleware::from_fn_with_state(state.clone(), guard))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind(addr).await?;
    println!("CipherSight dashboard on http://{addr}");
    axum::serve(listener, app).with_graceful_shutdown(async { let _ = tokio::signal::ctrl_c().await; }).await?;
    Ok(())
}

async fn guard(State(st): State<AppState>, req: Request, next: Next) -> Response {
    let headers = req.headers();
    let host = headers.get(header::HOST).and_then(|h| h.to_str().ok()).unwrap_or("");
    let hostname = match host.rfind(':') {
        Some(i) if !host.ends_with(']') => &host[..i],
        _ => host,
    };
    if st.loopback_only && !matches!(hostname, "localhost" | "127.0.0.1" | "[::1]") {
        return (StatusCode::FORBIDDEN, "unexpected Host header").into_response();
    }
    if let Some(origin) = headers.get(header::ORIGIN).and_then(|o| o.to_str().ok()) {
        if origin != format!("http://{host}") {
            return (StatusCode::FORBIDDEN, "cross-origin request refused").into_response();
        }
    }
    if req.method() == Method::POST && !headers.contains_key("x-ciphersight") {
        return (StatusCode::FORBIDDEN, "missing x-ciphersight header").into_response();
    }
    next.run(req).await
}

async fn status(State(st): State<AppState>) -> Json<serde_json::Value> {
    let s = &st.shared;
    let (running, iface) = match s.capture.lock().unwrap().as_ref() {
        Some(c) => (c.is_running(), Some(c.iface.clone())),
        None => (false, None),
    };
    Json(json!({
        "running": running,
        "interface": iface,
        "packets": s.packets.load(Ordering::Relaxed),
        "flows": s.flows_classified(),
        "error": s.last_error.lock().unwrap().clone(),
        "categories": s.classifier.categories,
        "model": s.classifier.path,
    }))
}

async fn list_interfaces() -> Json<serde_json::Value> {
    let list: Vec<_> = capture::interfaces()
        .iter()
        .map(|i| json!({ "name": i.name, "has_ipv4": i.ips.iter().any(|ip| ip.is_ipv4()), "tunnel": i.is_point_to_point() }))
        .collect();
    Json(json!({ "interfaces": list, "default": capture::default_interface() }))
}

#[derive(Deserialize)]
struct StartBody {
    interface: String,
}

async fn start_capture(State(st): State<AppState>, Json(body): Json<StartBody>) -> ApiResult {
    let shared = st.shared.clone();
    let iface = body.interface.clone();
    tokio::task::spawn_blocking(move || capture::start_live(&shared, &iface))
        .await
        .map_err(|e| api_error(StatusCode::INTERNAL_SERVER_ERROR, e))?
        .map_err(|e| api_error(StatusCode::BAD_REQUEST, e))?;
    Ok(Json(json!({ "ok": true, "interface": body.interface })))
}

async fn stop_capture(State(st): State<AppState>) -> Json<serde_json::Value> {
    capture::stop_live(&st.shared);
    Json(json!({ "ok": true }))
}

async fn replay(State(st): State<AppState>, body: Bytes) -> ApiResult {
    let shared = st.shared.clone();
    let summary = tokio::task::spawn_blocking(move || capture::replay(&shared, &body))
        .await
        .map_err(|e| api_error(StatusCode::INTERNAL_SERVER_ERROR, e))?
        .map_err(|e| api_error(StatusCode::BAD_REQUEST, e))?;
    Ok(Json(json!(summary)))
}

async fn clear(State(st): State<AppState>) -> Json<serde_json::Value> {
    st.shared.clear();
    Json(json!({ "ok": true }))
}

async fn ws_handler(State(st): State<AppState>, _headers: HeaderMap, ws: WebSocketUpgrade) -> Response {
    ws.on_upgrade(move |socket| stream_events(socket, st.shared))
}

async fn stream_events(mut socket: WebSocket, shared: Arc<Shared>) {
    let mut rx = shared.tx.subscribe();
    let history: Vec<_> = shared.history.lock().unwrap().iter().cloned().collect();
    let first = json!({ "type": "history", "events": history }).to_string();
    if socket.send(Message::Text(first.into())).await.is_err() {
        return;
    }
    loop {
        tokio::select! {
            msg = rx.recv() => {
                let text = match msg {
                    Ok(m @ (WsMessage::Flow(_) | WsMessage::Clear)) => serde_json::to_string(&m).unwrap_or_default(),
                    Err(RecvError::Lagged(n)) => json!({ "type": "lagged", "missed": n }).to_string(),
                    Err(RecvError::Closed) => return,
                };
                if socket.send(Message::Text(text.into())).await.is_err() {
                    return;
                }
            }
            incoming = socket.recv() => {
                match incoming {
                    Some(Ok(Message::Close(_))) | None | Some(Err(_)) => return,
                    _ => {}
                }
            }
        }
    }
}
