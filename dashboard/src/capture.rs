//! Live capture (raw AF_PACKET socket via pnet, no libpcap needed), capture
//! file replay, and the shared state that turns finished flows into events.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, Result};
use pnet_datalink::{self as datalink, Channel, Config, NetworkInterface};
use serde::Serialize;
use tokio::sync::broadcast;

use crate::flows::{flow_to_matrix, ip_offset, parse_ip, Flow, FlowTable};
use crate::model::Classifier;
use crate::pcapfile;

const HISTORY: usize = 2000;

/// One classified flow, as sent to the browser. Holds no addresses or ports.
#[derive(Clone, Debug, Serialize)]
pub struct FlowEvent {
    pub id: u64,
    /// Unix time (s) of the last packet used for the prediction.
    pub time: f64,
    pub source: &'static str,
    pub protocol: &'static str,
    pub packets: usize,
    pub category: String,
    pub confidence: f32,
    pub probs: Vec<f32>,
    pub vpn: bool,
    pub vpn_prob: f32,
}

#[derive(Clone, Debug, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum WsMessage {
    Flow(FlowEvent),
    Clear,
}

pub struct Capture {
    pub iface: String,
    stop: Arc<AtomicBool>,
    handle: JoinHandle<()>,
}

impl Capture {
    pub fn is_running(&self) -> bool {
        !self.handle.is_finished()
    }
}

pub struct Shared {
    pub classifier: Classifier,
    pub tx: broadcast::Sender<WsMessage>,
    pub history: Mutex<VecDeque<FlowEvent>>,
    pub packets: AtomicU64,
    next_id: AtomicU64,
    pub capture: Mutex<Option<Capture>>,
    pub last_error: Mutex<Option<String>>,
}

impl Shared {
    pub fn new(classifier: Classifier) -> Arc<Self> {
        let (tx, _) = broadcast::channel(1024);
        Arc::new(Self {
            classifier,
            tx,
            history: Mutex::new(VecDeque::with_capacity(HISTORY)),
            packets: AtomicU64::new(0),
            next_id: AtomicU64::new(1),
            capture: Mutex::new(None),
            last_error: Mutex::new(None),
        })
    }

    pub fn flows_classified(&self) -> u64 {
        self.next_id.load(Ordering::Relaxed) - 1
    }

    /// Classify a finished flow and send it to every connected browser.
    pub fn publish(&self, flow: &Flow, source: &'static str) {
        let pred = match self.classifier.predict(&flow_to_matrix(&flow.packets)) {
            Ok(p) => p,
            Err(e) => {
                *self.last_error.lock().unwrap() = Some(format!("inference failed: {e}"));
                return;
            }
        };
        let (c, conf) = pred.top();
        let event = FlowEvent {
            id: self.next_id.fetch_add(1, Ordering::Relaxed),
            time: flow.packets.last().map_or(flow.last, |p| p.0),
            source,
            protocol: match flow.proto {
                6 => "TCP",
                17 => "UDP",
                _ => "other",
            },
            packets: flow.packets.len(),
            category: self.classifier.categories.get(c).cloned().unwrap_or_default(),
            confidence: conf,
            vpn: pred.vpn_prob > 0.5,
            vpn_prob: pred.vpn_prob,
            probs: pred.probs,
        };
        {
            let mut h = self.history.lock().unwrap();
            if h.len() == HISTORY {
                h.pop_front();
            }
            h.push_back(event.clone());
        }
        let _ = self.tx.send(WsMessage::Flow(event)); // no receivers is fine
    }

    pub fn clear(&self) {
        self.history.lock().unwrap().clear();
        self.packets.store(0, Ordering::Relaxed);
        self.next_id.store(1, Ordering::Relaxed);
        *self.last_error.lock().unwrap() = None;
        let _ = self.tx.send(WsMessage::Clear);
    }
}

fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

/// Interfaces worth capturing on: up, not loopback.
pub fn interfaces() -> Vec<NetworkInterface> {
    datalink::interfaces().into_iter().filter(|i| i.is_up() && !i.is_loopback()).collect()
}

/// Interface with an IPv4 address, preferring Wi-Fi / Ethernet names.
pub fn default_interface() -> Option<String> {
    let list = interfaces();
    let has_v4 = |i: &&NetworkInterface| i.ips.iter().any(|ip| ip.is_ipv4());
    list.iter()
        .filter(has_v4)
        .find(|i| i.name.starts_with('w') || i.name.starts_with('e'))
        .or_else(|| list.iter().find(has_v4))
        .map(|i| i.name.clone())
}

/// Start capturing on `iface_name` in a background thread. The socket is
/// opened here, so permission errors are returned to the caller directly.
pub fn start_live(shared: &Arc<Shared>, iface_name: &str) -> Result<()> {
    let mut slot = shared.capture.lock().unwrap();
    if slot.as_ref().is_some_and(|c| c.is_running()) {
        return Err(anyhow!("a capture is already running"));
    }
    let iface = datalink::interfaces()
        .into_iter()
        .find(|i| i.name == iface_name)
        .ok_or_else(|| anyhow!("no interface named {iface_name}"))?;
    // Tunnel interfaces (tun0, wg0) deliver bare IP packets, not Ethernet frames.
    let linktype = if iface.is_point_to_point() || iface.mac.is_none() { 101 } else { 1 };
    let config = Config { read_timeout: Some(Duration::from_millis(500)), promiscuous: false, ..Default::default() };
    let mut rx = match datalink::channel(&iface, config) {
        Ok(Channel::Ethernet(_tx, rx)) => rx,
        Ok(_) => return Err(anyhow!("unsupported channel type on {iface_name}")),
        Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
            return Err(anyhow!(
                "permission denied opening {iface_name}. Grant capture rights with: \
                 sudo setcap cap_net_raw,cap_net_admin=eip <path to ciphersight binary>"
            ))
        }
        Err(e) => return Err(anyhow!("cannot open {iface_name}: {e}")),
    };

    let stop = Arc::new(AtomicBool::new(false));
    let (stop_t, shared_t) = (stop.clone(), shared.clone());
    *shared.last_error.lock().unwrap() = None;
    let handle = std::thread::Builder::new().name(format!("capture-{iface_name}")).spawn(move || {
        let publisher = shared_t.clone();
        let mut table = FlowTable::with_defaults(true, move |f: &Flow| publisher.publish(f, "live"));
        while !stop_t.load(Ordering::Relaxed) {
            match rx.next() {
                Ok(frame) => {
                    let ts = now();
                    if let Some(p) = ip_offset(linktype, frame).and_then(|o| parse_ip(ts, &frame[o..])) {
                        shared_t.packets.fetch_add(1, Ordering::Relaxed);
                        table.add(p);
                    }
                }
                Err(e) if matches!(e.kind(), std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted) => {}
                Err(e) => {
                    *shared_t.last_error.lock().unwrap() = Some(format!("capture stopped: {e}"));
                    break;
                }
            }
            table.tick(now());
        }
        table.flush();
    })?;
    *slot = Some(Capture { iface: iface_name.to_string(), stop, handle });
    Ok(())
}

pub fn stop_live(shared: &Shared) {
    if let Some(c) = shared.capture.lock().unwrap().as_ref() {
        c.stop.store(true, Ordering::Relaxed);
    }
}

#[derive(Debug, Serialize)]
pub struct ReplaySummary {
    pub packets: usize,
    pub flows: usize,
}

/// Classify every flow in a .pcap/.pcapng file (same rules as live mode).
pub fn replay(shared: &Arc<Shared>, data: &[u8]) -> Result<ReplaySummary> {
    let before = shared.flows_classified();
    let mut used = 0usize;
    let publisher = shared.clone();
    let mut table = FlowTable::with_defaults(true, move |f: &Flow| publisher.publish(f, "replay"));
    pcapfile::read_packets(data, |linktype, ts, frame| {
        if let Some(p) = ip_offset(linktype, frame).and_then(|o| parse_ip(ts, &frame[o..])) {
            used += 1;
            table.add(p);
        }
    })?;
    table.flush();
    shared.packets.fetch_add(used as u64, Ordering::Relaxed);
    Ok(ReplaySummary { packets: used, flows: (shared.flows_classified() - before) as usize })
}
