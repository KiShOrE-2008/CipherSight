"""CipherSight live dashboard.

    streamlit run app.py

Live mode sniffs this machine's own interface (non-promiscuous) with Scapy,
groups packets into flows with the same FlowTable used for training, and
classifies a flow once it has 30 packets or after it times out (10 s idle).
Replay mode classifies a saved .pcap/.pcapng instead and needs no privileges.

Only protocol, packet count and predictions are kept: no IPs, ports or payload.
Live capture needs capture permission, e.g.
    sudo setcap cap_net_raw,cap_net_admin=eip "$(readlink -f "$(which python3)")"
or run streamlit with sudo.
"""
from __future__ import annotations

import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from common import CATEGORIES, SEQ_LEN  # noqa: E402
from flows import FlowTable, flow_to_matrix, parse_ip, read_pcap  # noqa: E402
from inference import available_predictors  # noqa: E402

PROTO = {6: "TCP", 17: "UDP"}
COLORS = {"email": "#4C78A8", "chat": "#F58518", "streaming": "#E45756",
          "file_transfer": "#72B7B2", "voip": "#54A24B", "p2p": "#B279A2"}

st.set_page_config(page_title="CipherSight", page_icon="🔍", layout="wide")


@st.cache_resource
def load_predictors():
    return {p.name: p for p in available_predictors()}


class Monitor:
    """Runs capture in a background thread and keeps the latest classifications."""

    def __init__(self, predictor, max_rows=2000):
        self.predictor = predictor
        self.rows: deque = deque(maxlen=max_rows)
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = None
        self.error = None
        self.packets = 0
        self.table = FlowTable(self._on_flow, idle_timeout=10.0, active_timeout=15.0, emit_early=True)

    def _on_flow(self, flow):
        x = flow_to_matrix(flow.packets)[None]
        pc, pv = self.predictor.predict(x, batch_size=1)
        c = int(pc[0].argmax())
        with self.lock:
            self.rows.append({
                "time": pd.Timestamp.fromtimestamp(flow.packets[min(len(flow.packets), SEQ_LEN) - 1][0]),
                "protocol": PROTO.get(flow.proto, str(flow.proto)),
                "packets": len(flow.packets),
                "category": CATEGORIES[c],
                "confidence": float(pc[0, c]),
                "vpn": bool(pv[0] > 0.5),
                "vpn_prob": float(pv[0]),
            })

    # ---- live capture -------------------------------------------------
    def start_live(self, iface):
        def run():
            try:
                from scapy.all import IP, IPv6, conf, sniff
                conf.sniff_promisc = False  # only this machine's own traffic

                def handle(pkt):
                    layer = pkt.getlayer(IP) or pkt.getlayer(IPv6)
                    if layer is None:
                        return
                    info = parse_ip(float(pkt.time), bytes(layer))
                    if info is not None:
                        self.packets += 1
                        self.table.add(info)

                while not self.stop_event.is_set():
                    sniff(iface=iface or None, filter="tcp or udp", prn=handle, store=False, timeout=1)
                    self.table.sweep(time.time())
            except Exception as e:  # permission errors etc. are shown in the UI
                self.error = f"{type(e).__name__}: {e}"

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    # ---- replay -------------------------------------------------------
    def replay(self, path):
        for info in read_pcap(path):
            self.packets += 1
            self.table.add(info)
        self.table.flush()

    def stop(self):
        self.stop_event.set()

    def frame(self):
        with self.lock:
            return pd.DataFrame(list(self.rows))


def list_interfaces():
    try:
        from scapy.all import get_if_list
        return get_if_list()
    except Exception:
        return []


# ------------------------------------------------------------------------
st.title("🔍 CipherSight")
st.caption("Classifying encrypted traffic from packet size, direction and timing only. "
           "No payload is read and no traffic is decrypted.")

predictors = load_predictors()
if not predictors:
    st.error("No trained model found in `checkpoints/`. Run `python src/train.py --model cnn` first.")
    st.stop()

with st.sidebar:
    st.header("Settings")
    names = list(predictors)
    model_name = st.selectbox("Model", names, index=names.index("cnn") if "cnn" in names else 0,
                              format_func=lambda n: predictors[n].display)
    mode = st.radio("Source", ["Live capture", "Replay a capture file"])
    mon: Monitor | None = st.session_state.get("monitor")

    if mode == "Live capture":
        ifaces = list_interfaces()
        iface = st.selectbox("Interface", ifaces) if ifaces else st.text_input("Interface", "wlan0")
        c1, c2 = st.columns(2)
        if c1.button("Start", type="primary", disabled=bool(mon and mon.thread and mon.thread.is_alive())):
            if mon:
                mon.stop()
            mon = Monitor(predictors[model_name])
            mon.start_live(iface)
            st.session_state.monitor = mon
        if c2.button("Stop", disabled=not mon):
            mon.stop()
        st.info("Capture only your own device's traffic.", icon="ℹ️")
    else:
        up = st.file_uploader("Capture file", type=["pcap", "pcapng", "cap"])
        if up is not None and st.button("Classify", type="primary"):
            if mon:
                mon.stop()
            with tempfile.NamedTemporaryFile(suffix=Path(up.name).suffix, delete=False) as tmp:
                tmp.write(up.getbuffer())
            mon = Monitor(predictors[model_name])
            with st.spinner("Classifying flows…"):
                mon.replay(tmp.name)
            Path(tmp.name).unlink(missing_ok=True)
            st.session_state.monitor = mon
    if mon and st.button("Clear results"):
        mon.stop()
        st.session_state.pop("monitor", None)
        st.rerun()


@st.fragment(run_every=2)
def dashboard():
    mon: Monitor | None = st.session_state.get("monitor")
    if mon is None:
        st.info("Start a live capture or replay a capture file from the sidebar.")
        return
    if mon.error:
        st.error(f"Capture failed: {mon.error}. Live capture needs capture permission (see app.py).")
    df = mon.frame()
    running = bool(mon.thread and mon.thread.is_alive() and not mon.stop_event.is_set())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Status", "Capturing" if running else "Stopped")
    k2.metric("Packets seen", f"{mon.packets:,}")
    k3.metric("Flows classified", f"{len(df):,}")
    k4.metric("VPN flows", f"{int(df['vpn'].sum()) if len(df) else 0:,}")
    if df.empty:
        st.write("Waiting for flows… (a flow is classified at 30 packets or after 10 s)")
        return

    scale = alt.Scale(domain=CATEGORIES, range=[COLORS[c] for c in CATEGORIES])
    left, right = st.columns([1, 2])
    with left:
        st.subheader("Traffic share")
        share = df["category"].value_counts().rename_axis("category").reset_index(name="flows")
        st.altair_chart(alt.Chart(share).mark_arc(innerRadius=50).encode(
            theta="flows:Q", color=alt.Color("category:N", scale=scale),
            tooltip=["category", "flows"]), use_container_width=True)
    with right:
        st.subheader("Timeline")
        st.altair_chart(alt.Chart(df).mark_circle(size=60, opacity=0.8).encode(
            x=alt.X("time:T", title=None), y=alt.Y("category:N", sort=CATEGORIES, title=None),
            color=alt.Color("category:N", scale=scale, legend=None),
            shape=alt.Shape("vpn:N", title="VPN"),
            tooltip=["time", "category", alt.Tooltip("confidence:Q", format=".0%"), "vpn", "protocol"],
        ), use_container_width=True)

    st.subheader("Latest flows")
    show = df.iloc[::-1].head(200).copy()
    show["time"] = show["time"].dt.strftime("%H:%M:%S")
    st.dataframe(show[["time", "protocol", "packets", "category", "confidence", "vpn", "vpn_prob"]],
                 hide_index=True, use_container_width=True,
                 column_config={
                     "confidence": st.column_config.ProgressColumn("confidence", min_value=0, max_value=1, format="%.2f"),
                     "vpn_prob": st.column_config.NumberColumn("VPN prob.", format="%.2f"),
                 })


dashboard()
