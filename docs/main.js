"use strict";

// Illustrative packet patterns (not measured data): what each traffic type
// tends to look like in size, direction and timing.
const PATTERNS = {
  streaming: { label: "Streaming", desc: "large downstream bursts" },
  voip: { label: "VoIP", desc: "small packets, fast and regular" },
  chat: { label: "Chat", desc: "small, irregular, both ways" },
  file_transfer: { label: "File transfer", desc: "long runs of full-size packets" },
};

const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

function rng(seed) {
  // mulberry32: small deterministic PRNG so the illustrations are stable
  return () => {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Packets of `kind` over `seconds`: [{t (s), size (bytes), dir (+1/-1)}]. */
function generate(kind, seconds, seed = 1) {
  const r = rng(seed);
  const out = [];
  let t = 0;
  while (t < seconds) {
    switch (kind) {
      case "streaming": {
        out.push({ t, size: 90 + r() * 60, dir: 1 });
        t += 0.01;
        const n = 10 + Math.floor(r() * 10);
        for (let i = 0; i < n; i++) { out.push({ t, size: 1300 + r() * 200, dir: -1 }); t += 0.002 + r() * 0.004; }
        t += 0.35 + r() * 0.4;
        break;
      }
      case "voip":
        out.push({ t, size: 110 + r() * 70, dir: out.length % 2 ? -1 : 1 });
        t += 0.019 + r() * 0.004;
        break;
      case "chat":
        out.push({ t, size: 70 + r() * 380, dir: r() < 0.5 ? 1 : -1 });
        if (r() < 0.6) out.push({ t: t + 0.03 + r() * 0.05, size: 60 + r() * 40, dir: out[out.length - 1].dir * -1 });
        t += 0.25 + r() * 1.1;
        break;
      case "file_transfer":
        out.push({ t, size: 1400 + r() * 100, dir: -1 });
        if (r() < 0.25) out.push({ t: t + 0.001, size: 60, dir: 1 });
        t += 0.004 + r() * 0.01;
        break;
    }
  }
  return out.filter((p) => p.t < seconds);
}

// --------------------------------------------------------------- hero stream
function heroStream() {
  const canvas = document.getElementById("stream");
  if (!canvas) return;
  const order = ["streaming", "voip", "chat", "file_transfer"];
  const PX_PER_S = 150, SEGMENT = 6; // seconds per traffic type
  const segments = order.map((k, i) => ({ kind: k, start: i * SEGMENT, packets: generate(k, SEGMENT, 11 + i) }));
  const loop = order.length * SEGMENT;
  const labelEl = document.getElementById("stream-label");
  const descEl = document.getElementById("stream-desc");
  let current = null;
  const t0 = performance.now();

  function draw(now) {
    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(rect.width * dpr)) {
      canvas.width = Math.round(rect.width * dpr);
      canvas.height = Math.round(rect.height * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const w = rect.width, h = rect.height, mid = h / 2, amp = mid - 8;
    ctx.clearRect(0, 0, w, h);
    ctx.strokeStyle = css("--border");
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(0, mid + 0.5); ctx.lineTo(w, mid + 0.5); ctx.stroke();

    // Time at the right edge; the window shows the last w/PX_PER_S seconds.
    const elapsed = reduceMotion ? SEGMENT * 0.9 : ((now - t0) / 1000) % loop;
    const span = w / PX_PER_S;
    for (const seg of segments) {
      const color = css(`--c-${seg.kind}`);
      for (const offset of [0, -loop, loop]) {
        const base = seg.start + offset;
        if (base > elapsed || base + SEGMENT < elapsed - span) continue;
        ctx.fillStyle = color;
        for (const p of seg.packets) {
          const at = base + p.t;
          if (at > elapsed || at < elapsed - span) continue;
          const x = w - (elapsed - at) * PX_PER_S;
          const hgt = Math.max(2, (p.size / 1500) * amp);
          ctx.fillRect(x, p.dir > 0 ? mid - hgt : mid + 1, 2, hgt);
        }
      }
    }
    // label = the traffic type in the middle of the window
    const centre = (elapsed - span / 2 + loop) % loop;
    const kind = segments[Math.floor(centre / SEGMENT) % segments.length].kind;
    if (kind !== current) {
      current = kind;
      labelEl.textContent = PATTERNS[kind].label;
      labelEl.style.color = `var(--c-${kind})`;
      descEl.textContent = PATTERNS[kind].desc;
    }
    if (!reduceMotion) requestAnimationFrame(draw);
  }
  requestAnimationFrame(draw);
  if (reduceMotion) window.addEventListener("resize", () => requestAnimationFrame(draw));
}

// --------------------------------------------------------------- rhythm strips
function rhythms() {
  const host = document.getElementById("rhythms");
  if (!host) return;
  const NS = "http://www.w3.org/2000/svg";
  const W = 600, H = 64, SECONDS = 2.5;
  for (const [i, kind] of ["streaming", "voip", "chat"].entries()) {
    const box = document.createElement("div");
    box.className = "rhythm";
    const head = document.createElement("div");
    head.className = "rhythm-head";
    const name = document.createElement("strong");
    name.textContent = PATTERNS[kind].label;
    name.style.color = `var(--c-${kind})`;
    const desc = document.createElement("span");
    desc.className = "muted";
    desc.textContent = PATTERNS[kind].desc;
    head.append(name, desc);
    const svg = document.createElementNS(NS, "svg");
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.setAttribute("preserveAspectRatio", "none");
    svg.setAttribute("aria-hidden", "true");
    const line = document.createElementNS(NS, "line");
    Object.entries({ x1: 0, x2: W, y1: H / 2, y2: H / 2, stroke: "var(--border)" }).forEach(([k, v]) => line.setAttribute(k, v));
    svg.append(line);
    for (const p of generate(kind, SECONDS, 40 + i)) {
      // square-root scale so small packets stay visible at this height
      const hgt = Math.max(2, Math.sqrt(p.size / 1500) * (H / 2 - 2));
      const rect = document.createElementNS(NS, "rect");
      Object.entries({
        x: (p.t / SECONDS) * W, y: p.dir > 0 ? H / 2 - hgt : H / 2, width: 3, height: hgt, fill: `var(--c-${kind})`,
      }).forEach(([k, v]) => rect.setAttribute(k, v));
      svg.append(rect);
    }
    box.append(head, svg);
    host.append(box);
  }
}

// --------------------------------------------------------------- 30x3 matrix
function matrix() {
  const host = document.getElementById("matrix");
  if (!host) return;
  const pkts = generate("streaming", 3, 7).slice(0, 26); // 26 real packets, 4 padding rows
  let prev = null;
  for (let i = 0; i < 30; i++) {
    const p = pkts[i];
    const size = p ? Math.min(p.size, 1500) / 1500 : 0;
    const dir = p ? p.dir : 0;
    const gap = p && prev !== null ? Math.log1p((p.t - prev) * 1000) : 0;
    if (p) prev = p.t;
    const cells = [
      [`color-mix(in srgb, var(--accent) ${Math.round(15 + size * 85)}%, transparent)`, `size ${size.toFixed(2)}`],
      [dir === 0 ? "var(--border)" : dir > 0 ? "var(--c-chat)" : "var(--c-email)", `direction ${dir > 0 ? "+1" : dir}`],
      [`color-mix(in srgb, var(--c-p2p) ${Math.round(10 + Math.min(gap / 7, 1) * 90)}%, transparent)`, `gap ${gap.toFixed(2)}`],
    ];
    for (const [bg, title] of cells) {
      const c = document.createElement("span");
      c.style.background = p ? bg : "var(--border)";
      c.title = p ? `packet ${i + 1}: ${title}` : `packet ${i + 1}: padding`;
      host.append(c);
    }
  }
}

// --------------------------------------------------------------- results
async function results() {
  const host = document.getElementById("results-body");
  let data;
  try {
    const res = await fetch("results.json", { cache: "no-cache" });
    if (!res.ok) return; // keep the "in progress" placeholder
    data = await res.json();
  } catch {
    return;
  }
  if (!data.models?.length) return;

  const cols = [
    ["Accuracy (%)", "max", 2],
    ["Macro F1", "max", 4],
    ["VPN accuracy (%)", "max", 2],
    ["Inference (ms/flow)", "min", 2],
  ];
  const best = Object.fromEntries(cols.map(([c, dir]) => {
    const vals = data.models.map((m) => m[c]).filter((v) => typeof v === "number");
    return [c, dir === "max" ? Math.max(...vals) : Math.min(...vals)];
  }));

  const table = document.createElement("table");
  const thead = table.createTHead().insertRow();
  for (const h of ["Model", ...cols.map((c) => c[0])]) {
    const th = document.createElement("th");
    th.textContent = h;
    thead.append(th);
  }
  const tbody = table.createTBody();
  for (const m of data.models) {
    const tr = tbody.insertRow();
    tr.insertCell().textContent = m.Model;
    for (const [c, , digits] of cols) {
      const td = tr.insertCell();
      const v = m[c];
      td.textContent = typeof v === "number" ? v.toFixed(digits) : "–";
      if (v === best[c]) td.className = "best";
    }
  }
  const wrap = document.createElement("div");
  wrap.className = "table-wrap";
  wrap.append(table);

  const note = document.createElement("p");
  note.className = "muted note";
  note.textContent = [data.dataset && `Test set: ${data.dataset}.`, data.test_flows && `${data.test_flows.toLocaleString()} flows from held-out capture files.`, data.generated && `Updated ${data.generated}.`, "Best value per column highlighted."]
    .filter(Boolean).join(" ");

  const figs = document.createElement("div");
  figs.className = "figs";
  for (const f of data.figures || []) {
    const fig = document.createElement("figure");
    const img = document.createElement("img");
    img.src = f.src;
    img.alt = f.caption;
    img.loading = "lazy";
    const cap = document.createElement("figcaption");
    cap.textContent = f.caption;
    fig.append(img, cap);
    figs.append(fig);
  }
  host.replaceChildren(wrap, note, figs);
}

heroStream();
rhythms();
matrix();
results();
