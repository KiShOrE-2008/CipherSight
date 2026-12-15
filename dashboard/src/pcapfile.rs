//! Minimal reader for .pcap (micro/nanosecond, either byte order) and .pcapng
//! (Section Header, Interface Description and Enhanced Packet blocks).
//! Bounds-checked so a malformed upload ends the read instead of panicking.

use anyhow::{bail, Result};

#[derive(Clone, Copy)]
enum Endian {
    Little,
    Big,
}

impl Endian {
    fn u16(self, b: &[u8], i: usize) -> Option<u16> {
        let a: [u8; 2] = b.get(i..i + 2)?.try_into().ok()?;
        Some(match self {
            Endian::Little => u16::from_le_bytes(a),
            Endian::Big => u16::from_be_bytes(a),
        })
    }
    fn u32(self, b: &[u8], i: usize) -> Option<u32> {
        let a: [u8; 4] = b.get(i..i + 4)?.try_into().ok()?;
        Some(match self {
            Endian::Little => u32::from_le_bytes(a),
            Endian::Big => u32::from_be_bytes(a),
        })
    }
}

/// Calls `f(linktype, timestamp_seconds, frame)` for every packet.
/// Returns the number of packets read.
pub fn read_packets(data: &[u8], mut f: impl FnMut(u32, f64, &[u8])) -> Result<usize> {
    if data.len() < 4 {
        bail!("file too short to be a capture");
    }
    let magic = [data[0], data[1], data[2], data[3]];
    match magic {
        [0x0A, 0x0D, 0x0D, 0x0A] => Ok(read_pcapng(data, &mut f)),
        _ => read_pcap(data, &mut f),
    }
}

fn read_pcap(data: &[u8], f: &mut impl FnMut(u32, f64, &[u8])) -> Result<usize> {
    let (endian, divisor) = match [data[0], data[1], data[2], data[3]] {
        [0xD4, 0xC3, 0xB2, 0xA1] => (Endian::Little, 1e6),
        [0xA1, 0xB2, 0xC3, 0xD4] => (Endian::Big, 1e6),
        [0x4D, 0x3C, 0xB2, 0xA1] => (Endian::Little, 1e9),
        [0xA1, 0xB2, 0x3C, 0x4D] => (Endian::Big, 1e9),
        _ => bail!("not a pcap or pcapng file"),
    };
    let linktype = endian.u32(data, 20).ok_or_else(|| anyhow::anyhow!("truncated pcap header"))? & 0x0FFF_FFFF;
    let mut off = 24;
    let mut n = 0;
    while let (Some(sec), Some(frac), Some(incl)) =
        (endian.u32(data, off), endian.u32(data, off + 4), endian.u32(data, off + 8))
    {
        let start = off + 16;
        let Some(frame) = data.get(start..start + incl as usize) else { break }; // truncated tail
        f(linktype, sec as f64 + frac as f64 / divisor, frame);
        n += 1;
        off = start + incl as usize;
    }
    Ok(n)
}

struct Interface {
    linktype: u32,
    divisor: f64,
}

fn read_pcapng(data: &[u8], f: &mut impl FnMut(u32, f64, &[u8])) -> usize {
    let mut endian = Endian::Little;
    let mut ifaces: Vec<Interface> = Vec::new();
    let mut off = 0;
    let mut n = 0;
    while off + 12 <= data.len() {
        // Section header: byte-order magic decides how to read everything after it
        if data[off..off + 4] == [0x0A, 0x0D, 0x0D, 0x0A] {
            match data.get(off + 8..off + 12) {
                Some([0x4D, 0x3C, 0x2B, 0x1A]) => endian = Endian::Little,
                Some([0x1A, 0x2B, 0x3C, 0x4D]) => endian = Endian::Big,
                _ => break,
            }
            ifaces.clear();
        }
        let (Some(btype), Some(blen)) = (endian.u32(data, off), endian.u32(data, off + 4)) else { break };
        let blen = blen as usize;
        if blen < 12 || blen % 4 != 0 || off + blen > data.len() {
            break;
        }
        let body = &data[off + 8..off + blen - 4];
        match btype {
            1 => {
                // Interface Description Block
                let linktype = endian.u16(body, 0).unwrap_or(0) as u32;
                ifaces.push(Interface { linktype, divisor: tsresol_divisor(body, endian) });
            }
            6 => {
                // Enhanced Packet Block
                if let (Some(id), Some(hi), Some(lo), Some(cap)) =
                    (endian.u32(body, 0), endian.u32(body, 4), endian.u32(body, 8), endian.u32(body, 12))
                {
                    if let (Some(iface), Some(frame)) = (ifaces.get(id as usize), body.get(20..20 + cap as usize)) {
                        let ts = (((hi as u64) << 32) | lo as u64) as f64 / iface.divisor;
                        f(iface.linktype, ts, frame);
                        n += 1;
                    }
                }
            }
            _ => {} // simple/obsolete packet blocks, statistics, name resolution...
        }
        off += blen;
    }
    n
}

/// Timestamp divisor from the if_tsresol option (default: microseconds).
fn tsresol_divisor(idb_body: &[u8], endian: Endian) -> f64 {
    let mut off = 8; // linktype, reserved, snaplen
    while let (Some(code), Some(len)) = (endian.u16(idb_body, off), endian.u16(idb_body, off + 2)) {
        if code == 0 {
            break;
        }
        if code == 9 && len >= 1 {
            if let Some(&v) = idb_body.get(off + 4) {
                return if v & 0x80 != 0 { (1u64 << (v & 0x7F).min(63)) as f64 } else { 10f64.powi(v as i32) };
            }
        }
        off += 4 + ((len as usize + 3) & !3);
    }
    1e6
}
