"""Flow assembly and feature encoding, shared by offline preprocessing and
the live dashboard so both see exactly the same features.

Only three things per packet are kept: IP length, direction and arrival
time. IP addresses and ports are used *only* to group packets into flows
and are never written out.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from typing import Callable, Iterator

import numpy as np

from common import BACKGROUND_PORTS, MIN_PACKETS, MTU, SEQ_LEN

TCP, UDP = 6, 17


# --------------------------------------------------------------------------
# Packet parsing (header only, payload is never touched)
# --------------------------------------------------------------------------
@dataclass(slots=True)
class PacketInfo:
    ts: float
    src: bytes
    dst: bytes
    sport: int
    dport: int
    proto: int
    size: int  # IP total length in bytes (independent of capture snaplen)


def parse_ip(ts: float, buf: bytes) -> PacketInfo | None:
    """Parse an IPv4/IPv6 packet starting at the IP header."""
    if len(buf) < 1:
        return None
    version = buf[0] >> 4
    if version == 4:
        if len(buf) < 20:
            return None
        ihl = (buf[0] & 0x0F) * 4
        if ihl < 20:  # malformed header
            return None
        total_len = struct.unpack_from("!H", buf, 2)[0]
        frag = struct.unpack_from("!H", buf, 6)[0] & 0x1FFF
        proto = buf[9]
        src, dst = buf[12:16], buf[16:20]
        off = ihl
        if frag:  # non-first fragment: no L4 header
            return None
    elif version == 6:
        if len(buf) < 40:
            return None
        total_len = struct.unpack_from("!H", buf, 4)[0] + 40
        proto = buf[6]
        src, dst = buf[8:24], buf[24:40]
        off = 40
        # skip common extension headers
        while proto in (0, 43, 60) and len(buf) >= off + 2:
            proto, hlen = buf[off], (buf[off + 1] + 1) * 8
            off += hlen
    else:
        return None
    if proto not in (TCP, UDP) or len(buf) < off + 4:
        return None
    sport, dport = struct.unpack_from("!HH", buf, off)
    return PacketInfo(ts, src, dst, sport, dport, proto, total_len)


def ip_offset(linktype: int, buf: bytes) -> int | None:
    """Byte offset of the IP header for common pcap link types."""
    if linktype == 1:  # Ethernet
        off, etype = 14, struct.unpack_from("!H", buf, 12)[0] if len(buf) >= 14 else 0
        while etype in (0x8100, 0x88A8) and len(buf) >= off + 4:  # VLAN tags
            etype = struct.unpack_from("!H", buf, off + 2)[0]
            off += 4
        return off if etype in (0x0800, 0x86DD) else None
    if linktype in (101, 228, 229, 12, 14):  # raw IP
        return 0
    if linktype == 113:  # Linux cooked (SLL)
        return 16 if len(buf) >= 16 and struct.unpack_from("!H", buf, 14)[0] in (0x0800, 0x86DD) else None
    if linktype == 276:  # Linux cooked v2 (SLL2)
        return 20 if len(buf) >= 20 and struct.unpack_from("!H", buf, 0)[0] in (0x0800, 0x86DD) else None
    if linktype == 0:  # BSD loopback
        return 4
    return None


def read_pcap(path: str) -> Iterator[PacketInfo]:
    """Stream TCP/UDP packets from a .pcap or .pcapng file."""
    import dpkt

    with open(path, "rb") as fh:
        magic = fh.read(4)
        fh.seek(0)
        reader = dpkt.pcapng.Reader(fh) if magic == b"\x0a\x0d\x0d\x0a" else dpkt.pcap.Reader(fh)
        linktype = reader.datalink()
        try:
            for ts, buf in reader:
                off = ip_offset(linktype, buf)
                if off is None:
                    continue
                pkt = parse_ip(float(ts), buf[off:])
                if pkt is not None:
                    yield pkt
        except (dpkt.NeedData, dpkt.UnpackError, ValueError):
            return  # truncated tail of a capture; keep what we have


def is_background(pkt: PacketInfo) -> bool:
    if pkt.sport in BACKGROUND_PORTS or pkt.dport in BACKGROUND_PORTS:
        return True
    # multicast / broadcast destinations
    if len(pkt.dst) == 4 and (224 <= pkt.dst[0] <= 239 or pkt.dst == b"\xff\xff\xff\xff"):
        return True
    if len(pkt.dst) == 16 and pkt.dst[0] == 0xFF:
        return True
    return False


# --------------------------------------------------------------------------
# Flow table
# --------------------------------------------------------------------------
@dataclass(slots=True)
class Flow:
    key: tuple
    client: tuple           # (ip, port) of the side that sent the first packet
    proto: int
    start: float
    last: float
    count: int = 0
    emitted: bool = False
    packets: list = field(default_factory=list)  # [(ts, size, direction)]


class FlowTable:
    """Groups packets into bidirectional flows by 5-tuple.

    A flow ends after `idle_timeout` seconds without packets or after
    `active_timeout` seconds in total; later packets on the same 5-tuple
    start a new flow. The active timeout matters for VPN captures, where all
    traffic shares one long tunnel flow.

    `emit_early=True` (live mode) emits a flow as soon as it has SEQ_LEN
    packets instead of waiting for it to expire. The features are identical
    either way, since only the first SEQ_LEN packets are used.
    """

    def __init__(self, on_emit: Callable[[Flow], None], idle_timeout: float = 10.0,
                 active_timeout: float = 15.0, min_packets: int = MIN_PACKETS,
                 emit_early: bool = False):
        self.on_emit = on_emit
        self.idle = idle_timeout
        self.active = active_timeout
        self.min_packets = min_packets
        self.emit_early = emit_early
        self.flows: dict[tuple, Flow] = {}
        self._last_sweep = -math.inf

    @staticmethod
    def key_of(p: PacketInfo) -> tuple:
        a, b = (p.src, p.sport), (p.dst, p.dport)
        return (p.proto,) + ((a, b) if a <= b else (b, a))

    def add(self, p: PacketInfo) -> None:
        if is_background(p):
            return
        key = self.key_of(p)
        f = self.flows.get(key)
        if f is not None and (p.ts - f.last > self.idle or p.ts - f.start > self.active):
            self._finish(key)
            f = None
        if f is None:
            f = Flow(key, (p.src, p.sport), p.proto, p.ts, p.ts)
            self.flows[key] = f
        f.last = p.ts
        f.count += 1
        if len(f.packets) < SEQ_LEN:
            direction = 1 if (p.src, p.sport) == f.client else -1
            f.packets.append((p.ts, p.size, direction))
            if self.emit_early and len(f.packets) == SEQ_LEN and not f.emitted:
                f.emitted = True
                self.on_emit(f)
        if p.ts - self._last_sweep >= 1.0:
            self.sweep(p.ts)

    def sweep(self, now: float) -> None:
        """Expire flows that have timed out at time `now`."""
        self._last_sweep = now
        for key in [k for k, f in self.flows.items()
                    if now - f.last > self.idle or now - f.start > self.active]:
            self._finish(key)

    def flush(self) -> None:
        for key in list(self.flows):
            self._finish(key)

    def _finish(self, key: tuple) -> None:
        f = self.flows.pop(key)
        if not f.emitted and len(f.packets) >= self.min_packets:
            f.emitted = True
            self.on_emit(f)


# --------------------------------------------------------------------------
# Feature encoding
# --------------------------------------------------------------------------
def encode_gap(gap_s: float) -> float:
    """log1p of the inter-arrival time in milliseconds."""
    return math.log1p(max(gap_s, 0.0) * 1000.0)


def flow_to_matrix(packets: list) -> np.ndarray:
    """[(ts, size, dir), ...] -> SEQ_LEN x 3 float32 matrix, zero-padded.

    Columns: size / 1500, direction (+1 client->server, -1 back, 0 padding),
    log1p(gap in ms).
    """
    x = np.zeros((SEQ_LEN, 3), dtype=np.float32)
    prev = None
    for i, (ts, size, d) in enumerate(packets[:SEQ_LEN]):
        x[i, 0] = min(size, MTU) / MTU
        x[i, 1] = d
        x[i, 2] = 0.0 if prev is None else encode_gap(ts - prev)
        prev = ts
    return x
