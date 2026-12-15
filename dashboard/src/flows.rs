//! Port of `src/flows.py`: packet header parsing, the bidirectional flow
//! table and the 30 x 3 feature encoding. It must produce the same matrices
//! as the Python code the model was trained on; `tests/parity.rs` checks this.
//!
//! IP addresses and ports are used only to group packets into flows and are
//! never stored in the output.

use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

pub const SEQ_LEN: usize = 30;
pub const MIN_PACKETS: usize = 5;
const MTU: f64 = 1500.0;
const TCP: u8 = 6;
const UDP: u8 = 17;

/// Ports of background / infrastructure traffic (same list as common.py).
const BACKGROUND_PORTS: [u16; 13] = [53, 5353, 5355, 137, 138, 139, 1900, 67, 68, 546, 547, 123, 3702];

pub type Matrix = [[f32; 3]; SEQ_LEN];

#[derive(Clone, Debug)]
pub struct PacketInfo {
    pub ts: f64,
    pub src: IpAddr,
    pub dst: IpAddr,
    pub sport: u16,
    pub dport: u16,
    pub proto: u8,
    /// IP total length in bytes (independent of capture snaplen).
    pub size: u32,
}

fn be16(b: &[u8], i: usize) -> u16 {
    u16::from_be_bytes([b[i], b[i + 1]])
}

/// Parse an IPv4/IPv6 packet starting at the IP header.
pub fn parse_ip(ts: f64, buf: &[u8]) -> Option<PacketInfo> {
    let version = *buf.first()? >> 4;
    let (src, dst, mut proto, mut off, size): (IpAddr, IpAddr, u8, usize, u32);
    match version {
        4 => {
            if buf.len() < 20 {
                return None;
            }
            let ihl = ((buf[0] & 0x0F) as usize) * 4;
            if ihl < 20 {
                return None;
            }
            if be16(buf, 6) & 0x1FFF != 0 {
                return None; // non-first fragment: no L4 header
            }
            size = be16(buf, 2) as u32;
            proto = buf[9];
            src = IpAddr::V4(Ipv4Addr::new(buf[12], buf[13], buf[14], buf[15]));
            dst = IpAddr::V4(Ipv4Addr::new(buf[16], buf[17], buf[18], buf[19]));
            off = ihl;
        }
        6 => {
            if buf.len() < 40 {
                return None;
            }
            size = be16(buf, 4) as u32 + 40;
            proto = buf[6];
            let s: [u8; 16] = buf[8..24].try_into().ok()?;
            let d: [u8; 16] = buf[24..40].try_into().ok()?;
            src = IpAddr::V6(Ipv6Addr::from(s));
            dst = IpAddr::V6(Ipv6Addr::from(d));
            off = 40;
            // skip common extension headers
            while matches!(proto, 0 | 43 | 60) && buf.len() >= off + 2 {
                let hlen = (buf[off + 1] as usize + 1) * 8;
                proto = buf[off];
                off += hlen;
            }
        }
        _ => return None,
    }
    if !(proto == TCP || proto == UDP) || buf.len() < off + 4 {
        return None;
    }
    Some(PacketInfo { ts, src, dst, sport: be16(buf, off), dport: be16(buf, off + 2), proto, size })
}

/// Byte offset of the IP header for common pcap link types.
pub fn ip_offset(linktype: u32, buf: &[u8]) -> Option<usize> {
    let is_ip = |et: u16| et == 0x0800 || et == 0x86DD;
    match linktype {
        1 => {
            // Ethernet, with optional VLAN tags
            if buf.len() < 14 {
                return None;
            }
            let mut off = 14;
            let mut etype = be16(buf, 12);
            while (etype == 0x8100 || etype == 0x88A8) && buf.len() >= off + 4 {
                etype = be16(buf, off + 2);
                off += 4;
            }
            is_ip(etype).then_some(off)
        }
        101 | 228 | 229 | 12 | 14 => Some(0), // raw IP
        113 => (buf.len() >= 16 && is_ip(be16(buf, 14))).then_some(16), // Linux SLL
        276 => (buf.len() >= 20 && is_ip(be16(buf, 0))).then_some(20),  // Linux SLL2
        0 => Some(4), // BSD loopback
        _ => None,
    }
}

pub fn is_background(p: &PacketInfo) -> bool {
    if BACKGROUND_PORTS.contains(&p.sport) || BACKGROUND_PORTS.contains(&p.dport) {
        return true;
    }
    match p.dst {
        IpAddr::V4(a) => {
            let o = a.octets();
            (224..=239).contains(&o[0]) || o == [255, 255, 255, 255]
        }
        IpAddr::V6(a) => a.octets()[0] == 0xFF,
    }
}

type Endpoint = (IpAddr, u16);
type Key = (u8, Endpoint, Endpoint);

#[derive(Clone, Debug)]
pub struct Flow {
    pub proto: u8,
    client: Endpoint,
    pub start: f64,
    pub last: f64,
    pub count: u64,
    pub emitted: bool,
    /// First SEQ_LEN packets: (timestamp, size, direction)
    pub packets: Vec<(f64, u32, i8)>,
}

/// Groups packets into bidirectional flows by 5-tuple. A flow ends after
/// `idle` seconds without packets or `active` seconds in total; later packets
/// on the same 5-tuple start a new flow. With `emit_early` (live mode) a flow
/// is emitted as soon as it has SEQ_LEN packets.
pub struct FlowTable<F: FnMut(&Flow)> {
    on_emit: F,
    idle: f64,
    active: f64,
    min_packets: usize,
    emit_early: bool,
    flows: HashMap<Key, Flow>,
    last_sweep: f64,
}

impl<F: FnMut(&Flow)> FlowTable<F> {
    pub fn new(idle: f64, active: f64, min_packets: usize, emit_early: bool, on_emit: F) -> Self {
        Self { on_emit, idle, active, min_packets, emit_early, flows: HashMap::new(), last_sweep: f64::NEG_INFINITY }
    }

    /// Default settings used for training (10 s idle, 15 s active).
    pub fn with_defaults(emit_early: bool, on_emit: F) -> Self {
        Self::new(10.0, 15.0, MIN_PACKETS, emit_early, on_emit)
    }

    fn key_of(p: &PacketInfo) -> Key {
        let a = (p.src, p.sport);
        let b = (p.dst, p.dport);
        if a <= b { (p.proto, a, b) } else { (p.proto, b, a) }
    }

    fn expired(&self, f: &Flow, now: f64) -> bool {
        now - f.last > self.idle || now - f.start > self.active
    }

    pub fn add(&mut self, p: PacketInfo) {
        if is_background(&p) {
            return;
        }
        let key = Self::key_of(&p);
        if let Some(f) = self.flows.get(&key) {
            if self.expired(f, p.ts) {
                self.finish(&key);
            }
        }
        let f = self.flows.entry(key).or_insert_with(|| Flow {
            proto: p.proto,
            client: (p.src, p.sport),
            start: p.ts,
            last: p.ts,
            count: 0,
            emitted: false,
            packets: Vec::with_capacity(SEQ_LEN),
        });
        f.last = p.ts;
        f.count += 1;
        if f.packets.len() < SEQ_LEN {
            let dir = if (p.src, p.sport) == f.client { 1 } else { -1 };
            f.packets.push((p.ts, p.size, dir));
            if self.emit_early && f.packets.len() == SEQ_LEN && !f.emitted {
                f.emitted = true;
                (self.on_emit)(f);
            }
        }
        if p.ts - self.last_sweep >= 1.0 {
            self.sweep(p.ts);
        }
    }

    /// Expire flows that have timed out at time `now`.
    pub fn sweep(&mut self, now: f64) {
        self.last_sweep = now;
        let done: Vec<Key> = self.flows.iter().filter(|(_, f)| self.expired(f, now)).map(|(k, _)| *k).collect();
        for k in done {
            self.finish(&k);
        }
    }

    /// Sweep at most once per second; call this when no packets arrive.
    pub fn tick(&mut self, now: f64) {
        if now - self.last_sweep >= 1.0 {
            self.sweep(now);
        }
    }

    pub fn flush(&mut self) {
        let keys: Vec<Key> = self.flows.keys().copied().collect();
        for k in keys {
            self.finish(&k);
        }
    }

    pub fn len(&self) -> usize {
        self.flows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.flows.is_empty()
    }

    fn finish(&mut self, key: &Key) {
        if let Some(mut f) = self.flows.remove(key) {
            if !f.emitted && f.packets.len() >= self.min_packets {
                f.emitted = true;
                (self.on_emit)(&f);
            }
        }
    }
}

/// log1p of the inter-arrival time in milliseconds.
pub fn encode_gap(gap_s: f64) -> f64 {
    (gap_s.max(0.0) * 1000.0).ln_1p()
}

/// Packets -> SEQ_LEN x 3 matrix: size/1500, direction (+1/-1, 0 = padding),
/// log1p(gap ms). Zero-padded.
pub fn flow_to_matrix(packets: &[(f64, u32, i8)]) -> Matrix {
    let mut x = [[0f32; 3]; SEQ_LEN];
    let mut prev: Option<f64> = None;
    for (i, &(ts, size, dir)) in packets.iter().take(SEQ_LEN).enumerate() {
        x[i][0] = ((size as f64).min(MTU) / MTU) as f32;
        x[i][1] = dir as f32;
        x[i][2] = prev.map_or(0.0, |p| encode_gap(ts - p)) as f32;
        prev = Some(ts);
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ipv4_udp(src: [u8; 4], dst: [u8; 4], sport: u16, dport: u16, payload: usize) -> Vec<u8> {
        let total = 20 + 8 + payload;
        let mut b = vec![0x45, 0, (total >> 8) as u8, total as u8, 0, 0, 0x40, 0, 64, UDP, 0, 0];
        b.extend_from_slice(&src);
        b.extend_from_slice(&dst);
        b.extend_from_slice(&sport.to_be_bytes());
        b.extend_from_slice(&dport.to_be_bytes());
        b.extend_from_slice(&((8 + payload) as u16).to_be_bytes());
        b.extend_from_slice(&[0, 0]);
        b.resize(total, 0);
        b
    }

    #[test]
    fn parses_ipv4_udp_and_uses_ip_length() {
        let b = ipv4_udp([10, 0, 0, 1], [10, 0, 0, 2], 5000, 443, 100);
        let p = parse_ip(1.0, &b[..40]).unwrap(); // truncated capture still reports full size
        assert_eq!((p.sport, p.dport, p.proto, p.size), (5000, 443, UDP, 128));
    }

    #[test]
    fn drops_dns_and_multicast() {
        let dns = parse_ip(0.0, &ipv4_udp([10, 0, 0, 1], [10, 0, 0, 2], 5000, 53, 10)).unwrap();
        let mc = parse_ip(0.0, &ipv4_udp([10, 0, 0, 1], [239, 1, 1, 1], 5000, 9000, 10)).unwrap();
        assert!(is_background(&dns) && is_background(&mc));
    }

    #[test]
    fn directions_gaps_and_early_emit() {
        let mut out = Vec::new();
        let mut t = FlowTable::with_defaults(true, |f: &Flow| out.push(flow_to_matrix(&f.packets)));
        for i in 0..40 {
            let (s, d, sp, dp) = if i % 2 == 0 { ([10, 0, 0, 1], [10, 0, 0, 2], 5000, 443) } else { ([10, 0, 0, 2], [10, 0, 0, 1], 443, 5000) };
            t.add(parse_ip(100.0 + i as f64 * 0.01, &ipv4_udp(s, d, sp, dp, 72)).unwrap());
        }
        t.flush();
        drop(t);
        assert_eq!(out.len(), 1);
        let m = out[0];
        assert_eq!((m[0][1], m[1][1]), (1.0, -1.0));
        assert_eq!(m[0][2], 0.0);
        assert!((m[1][2] as f64 - encode_gap(0.01)).abs() < 1e-5);
        assert!((m[0][0] - 100.0 / 1500.0).abs() < 1e-6);
    }

    #[test]
    fn active_timeout_splits_long_flows() {
        let mut n = 0;
        let mut t = FlowTable::with_defaults(false, |_: &Flow| n += 1);
        for i in 0..400 {
            t.add(parse_ip(i as f64 * 0.1, &ipv4_udp([10, 0, 0, 1], [10, 0, 0, 2], 5000, 443, 72)).unwrap());
        }
        t.flush();
        drop(t);
        assert_eq!(n, 3); // 40 s cut into 15 s pieces
    }
}
