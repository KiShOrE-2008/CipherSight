"use strict";

const MAX_EVENTS = 2000;
const TABLE_ROWS = 150;
const LABELS = { email: "Email", chat: "Chat", streaming: "Streaming", file_transfer: "File transfer", voip: "VoIP", p2p: "P2P" };

const state = {
  events: [],            // newest last
  categories: Object.keys(LABELS),
  status: null,
  selected: null,        // id of expanded row
  lastRenderedId: 0,
  dirty: true,
};

const $ = (id) => document.getElementById(id);
const label = (c) => LABELS[c] || c;
const colorVar = (c) => `var(--c-${c}, var(--muted))`;
const cssColor = (c) => getComputedStyle(document.documentElement).getPropertyValue(`--c-${c}`).trim() || "#888";
const fmtInt = (n) => Number(n).toLocaleString();
const fmtTime = (t) => new Date(t * 1000).toLocaleTimeString([], { hour12: false });

function el(tag, props = {}, children = []) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "style") e.style.cssText = v;
    else if (k === "class") e.className = v;
    else if (k.startsWith("--")) e.style.setProperty(k, v);
    else e[k] = v;
  }
  for (const c of [].concat(children)) e.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return e;
}

// ---------------------------------------------------------------- API
async function api(path, options = {}) {
  const res = await fetch(path, {
    ...options,
    headers: { "x-ciphersight": "1", ...(options.headers || {}) },
  });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.error || `${res.status} ${res.statusText}`);
  return body;
}

function toast(msg) {
  const t = $("toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => (t.hidden = true), 4000);
}

// Errors from a button press stay visible until the next action succeeds.
function actionFailed(msg) {
  state.actionError = msg;
  showError(msg);
}

function actionOk() {
  state.actionError = null;
}

function showError(msg) {
  const b = $("error");
  b.textContent = msg || "";
  b.hidden = !msg;
}

// ---------------------------------------------------------------- status & controls
async function loadInterfaces() {
  try {
    const { interfaces, default: def } = await api("/api/interfaces");
    const sel = $("iface");
    sel.replaceChildren(...interfaces.map((i) =>
      el("option", { value: i.name, selected: i.name === def }, `${i.name}${i.tunnel ? " (tunnel)" : ""}`)));
    if (!interfaces.length) sel.append(el("option", { value: "", disabled: true }, "no interfaces"));
  } catch (e) {
    actionFailed(`Could not list interfaces: ${e.message}`);
  }
}

async function refreshStatus() {
  try {
    const s = await api("/api/status");
    state.status = s;
    if (s.categories?.length) state.categories = s.categories;
    const pill = $("status");
    pill.classList.toggle("live", s.running);
    pill.classList.toggle("error", !s.running && !!s.error);
    $("status-text").textContent = (s.running ? `Capturing on ${s.interface}` : "Not capturing")
      + (state.wsDown ? " · live feed reconnecting" : "");
    $("start").hidden = s.running;
    $("stop").hidden = !s.running;
    $("iface").disabled = s.running;
    $("k-packets").textContent = fmtInt(s.packets);
    $("k-flows").textContent = fmtInt(s.flows);
    $("model").textContent = s.model ? `model: ${s.model.split("/").pop()}` : "";
    showError(s.error || state.actionError);
  } catch {
    $("status-text").textContent = "Server unreachable";
    $("status").classList.add("error");
  }
}

$("start").addEventListener("click", async () => {
  const iface = $("iface").value;
  if (!iface) return;
  $("start").disabled = true;
  try {
    await api("/api/capture/start", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ interface: iface }),
    });
    actionOk();
  } catch (e) {
    actionFailed(e.message);
  } finally {
    $("start").disabled = false;
    refreshStatus();
  }
});

$("stop").addEventListener("click", async () => {
  await api("/api/capture/stop", { method: "POST" }).then(actionOk, (e) => actionFailed(e.message));
  setTimeout(refreshStatus, 700);
});

$("clear").addEventListener("click", () =>
  api("/api/clear", { method: "POST" }).then(() => { actionOk(); refreshStatus(); }, (e) => actionFailed(e.message)));

$("replay-file").addEventListener("change", async (ev) => {
  const file = ev.target.files[0];
  ev.target.value = "";
  if (!file) return;
  toast(`Classifying ${file.name}…`);
  try {
    const r = await api("/api/replay", {
      method: "POST",
      headers: { "content-type": "application/octet-stream" },
      body: file,
    });
    toast(`${file.name}: ${fmtInt(r.flows)} flows from ${fmtInt(r.packets)} packets`);
    actionOk();
  } catch (e) {
    actionFailed(`Replay failed: ${e.message}`);
  }
  refreshStatus();
});

// ---------------------------------------------------------------- websocket
function connect() {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  ws.onmessage = (m) => {
    const msg = JSON.parse(m.data);
    if (msg.type === "history") {
      state.events = msg.events.slice(-MAX_EVENTS);
      state.lastRenderedId = 0;
    } else if (msg.type === "flow") {
      const { type, ...ev } = msg;
      state.events.push(ev);
      if (state.events.length > MAX_EVENTS) state.events.splice(0, state.events.length - MAX_EVENTS);
    } else if (msg.type === "clear") {
      state.events = [];
      state.selected = null;
      state.lastRenderedId = 0;
    }
    state.dirty = true;
  };
  ws.onopen = () => { state.wsDown = false; refreshStatus(); };
  ws.onclose = () => {
    state.wsDown = true;
    setTimeout(connect, 1500);
  };
}

// ---------------------------------------------------------------- rendering
function renderKpis() {
  const ev = state.events;
  const vpn = ev.filter((e) => e.vpn).length;
  $("k-flows").textContent = fmtInt(state.status?.flows ?? ev.length);
  $("k-vpn").textContent = fmtInt(vpn);
  $("k-vpn-share").textContent = ev.length ? `${Math.round((100 * vpn) / ev.length)}% of shown flows` : "";
  const now = Date.now() / 1000;
  $("k-rate").textContent = fmtInt(ev.filter((e) => e.source === "live" && now - e.time <= 60).length);
}

function renderDonut() {
  const counts = Object.fromEntries(state.categories.map((c) => [c, 0]));
  for (const e of state.events) counts[e.category] = (counts[e.category] || 0) + 1;
  const total = state.events.length;
  const svg = $("donut");
  const NS = "http://www.w3.org/2000/svg";
  const R = 80, W = 22, C = 2 * Math.PI * R;
  const parts = [];
  const track = document.createElementNS(NS, "circle");
  Object.entries({ cx: 100, cy: 100, r: R, fill: "none", stroke: "var(--surface-2)", "stroke-width": W })
    .forEach(([k, v]) => track.setAttribute(k, v));
  parts.push(track);
  let offset = 0;
  for (const c of state.categories) {
    if (!total || !counts[c]) continue;
    const len = (counts[c] / total) * C;
    const arc = document.createElementNS(NS, "circle");
    Object.entries({
      cx: 100, cy: 100, r: R, fill: "none", stroke: colorVar(c), "stroke-width": W,
      "stroke-dasharray": `${Math.max(len - 1.5, 0.5)} ${C}`, "stroke-dashoffset": -offset,
      transform: "rotate(-90 100 100)",
    }).forEach(([k, v]) => arc.setAttribute(k, v));
    const title = document.createElementNS(NS, "title");
    title.textContent = `${label(c)}: ${counts[c]} flows (${Math.round((100 * counts[c]) / total)}%)`;
    arc.append(title);
    parts.push(arc);
    offset += len;
  }
  const big = document.createElementNS(NS, "text");
  Object.entries({ x: 100, y: 104, "text-anchor": "middle", class: "center-value" }).forEach(([k, v]) => big.setAttribute(k, v));
  big.textContent = fmtInt(total);
  const small = document.createElementNS(NS, "text");
  Object.entries({ x: 100, y: 124, "text-anchor": "middle", class: "center-label" }).forEach(([k, v]) => small.setAttribute(k, v));
  small.textContent = "flows";
  parts.push(big, small);
  svg.replaceChildren(...parts);

  $("legend").replaceChildren(...state.categories.map((c) => el("li", {}, [
    el("span", { class: "swatch", style: `background:${colorVar(c)}` }),
    el("span", {}, label(c)),
    el("span", { class: "count" }, total ? `${counts[c]} · ${Math.round((100 * counts[c]) / total)}%` : "0"),
  ])));
  $("share-total").textContent = total ? `${fmtInt(total)} most recent flows` : "";
}

function renderTimeline() {
  const canvas = $("timeline");
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(rect.width * dpr) || canvas.height !== Math.round(rect.height * dpr)) {
    canvas.width = Math.round(rect.width * dpr);
    canvas.height = Math.round(rect.height * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const w = rect.width, h = rect.height;
  ctx.clearRect(0, 0, w, h);

  const styles = getComputedStyle(document.documentElement);
  const muted = styles.getPropertyValue("--muted").trim();
  const grid = styles.getPropertyValue("--border").trim();
  const left = 92, right = 12, top = 6, bottom = 22;
  const cats = state.categories;
  const lane = (h - top - bottom) / cats.length;

  // x range: last 5 minutes for live data, the data's own span otherwise
  const ev = state.events;
  const now = Date.now() / 1000;
  const live = ev.length && ev[ev.length - 1].source === "live";
  let t0, t1;
  if (!ev.length || live) { t1 = now; t0 = now - 300; }
  else {
    t0 = Math.min(...ev.map((e) => e.time)); t1 = Math.max(...ev.map((e) => e.time));
    if (t1 - t0 < 10) { t0 -= 5; t1 += 5; }
  }
  const x = (t) => left + ((t - t0) / (t1 - t0)) * (w - left - right);

  ctx.font = "12px system-ui, sans-serif";
  ctx.textBaseline = "middle";
  cats.forEach((c, i) => {
    const y = top + lane * (i + 0.5);
    ctx.fillStyle = muted;
    ctx.fillText(label(c), 0, y);
    ctx.strokeStyle = grid;
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(left, y + 0.5); ctx.lineTo(w - right, y + 0.5); ctx.stroke();
  });
  // time ticks
  ctx.fillStyle = muted;
  ctx.textAlign = "center";
  for (let i = 0; i <= 4; i++) {
    const t = t0 + ((t1 - t0) * i) / 4;
    ctx.fillText(fmtTime(t), Math.min(Math.max(x(t), left + 24), w - right - 24), h - 8);
  }
  ctx.textAlign = "left";

  const colors = Object.fromEntries(cats.map((c) => [c, cssColor(c)]));
  for (const e of ev) {
    if (e.time < t0) continue;
    const i = cats.indexOf(e.category);
    if (i < 0) continue;
    const jitter = ((e.id * 7919) % 100) / 100 - 0.5;   // stable vertical spread
    const y = top + lane * (i + 0.5) + jitter * lane * 0.5;
    const r = 2.5 + 2.5 * e.confidence;
    ctx.beginPath();
    ctx.arc(x(e.time), y, r, 0, 2 * Math.PI);
    ctx.globalAlpha = 0.85;
    if (e.vpn) { ctx.strokeStyle = colors[e.category]; ctx.lineWidth = 2; ctx.stroke(); }
    else { ctx.fillStyle = colors[e.category]; ctx.fill(); }
    ctx.globalAlpha = 1;
  }
}

function probabilityRow(e) {
  const order = state.categories.map((c, i) => [c, e.probs[i] ?? 0]).sort((a, b) => b[1] - a[1]);
  const probs = el("div", { class: "probs" }, order.map(([c, p]) => el("div", { class: "prob", "--chip": colorVar(c) }, [
    el("span", {}, label(c)),
    el("span", { class: "bar" }, el("span", { style: `width:${(p * 100).toFixed(1)}%` })),
    el("span", { class: "muted" }, `${(p * 100).toFixed(1)}%`),
  ])));
  const vpn = el("div", { class: "muted" }, `VPN probability ${(e.vpn_prob * 100).toFixed(1)}%`);
  return el("tr", { class: "detail" }, el("td", { colSpan: 7 }, [probs, vpn]));
}

function renderTable() {
  const tbody = document.querySelector("#flows tbody");
  const rows = state.events.slice(-TABLE_ROWS).reverse();
  $("empty").hidden = rows.length > 0;
  const prevMax = state.lastRenderedId;
  const out = [];
  for (const e of rows) {
    const tr = el("tr", { class: `flow${e.id > prevMax && prevMax ? " new" : ""}`, "--chip": colorVar(e.category), tabIndex: 0 }, [
      el("td", {}, fmtTime(e.time)),
      el("td", { class: "source" }, e.source),
      el("td", {}, e.protocol),
      el("td", { class: "num" }, e.packets),
      el("td", {}, el("span", { class: "chip" }, label(e.category))),
      el("td", {}, el("span", { class: "conf" }, [
        el("span", { class: "bar" }, el("span", { style: `width:${(e.confidence * 100).toFixed(0)}%` })),
        `${(e.confidence * 100).toFixed(0)}%`,
      ])),
      el("td", { class: e.vpn ? "vpn-yes" : "vpn-no" }, e.vpn ? `Yes · ${(e.vpn_prob * 100).toFixed(0)}%` : "No"),
    ]);
    const toggle = () => { state.selected = state.selected === e.id ? null : e.id; state.dirty = true; };
    tr.addEventListener("click", toggle);
    tr.addEventListener("keydown", (k) => { if (k.key === "Enter" || k.key === " ") { k.preventDefault(); toggle(); } });
    tr.setAttribute("aria-expanded", String(state.selected === e.id));
    out.push(tr);
    if (state.selected === e.id) out.push(probabilityRow(e));
  }
  tbody.replaceChildren(...out);
  state.lastRenderedId = state.events.length ? state.events[state.events.length - 1].id : 0;
}

function frame() {
  if (state.dirty) {
    state.dirty = false;
    renderKpis();
    renderDonut();
    renderTable();
  }
  renderTimeline();   // cheap; keeps the live time axis moving
  setTimeout(() => requestAnimationFrame(frame), 500);
}

window.addEventListener("resize", () => (state.dirty = true));
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => (state.dirty = true));

loadInterfaces();
refreshStatus();
setInterval(refreshStatus, 2000);
connect();
frame();
