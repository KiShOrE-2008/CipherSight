//! Rust features and predictions must match the Python pipeline.
//! Fixtures are written by `python tools/export_onnx.py --fixtures ...`;
//! regenerate them whenever the model is re-exported.

use std::path::{Path, PathBuf};

use ciphersight::flows::{flow_to_matrix, ip_offset, parse_ip, Flow, FlowTable, Matrix};
use ciphersight::model::Classifier;
use ciphersight::pcapfile;
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    pcap: String,
    matrices: Vec<Vec<Vec<f32>>>,
    category_probs: Vec<Vec<f32>>,
    vpn_prob: Vec<f32>,
}

fn dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn fixtures() -> Vec<Fixture> {
    let mut out: Vec<Fixture> = std::fs::read_dir(dir())
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .map(|p| serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap())
        .collect();
    out.sort_by(|a, b| a.pcap.cmp(&b.pcap));
    assert!(!out.is_empty(), "no fixtures in tests/fixtures");
    out
}

fn extract(pcap: &str, emit_early: bool) -> Vec<Vec<f32>> {
    let data = std::fs::read(dir().join(pcap)).unwrap();
    let mut mats: Vec<Matrix> = Vec::new();
    let mut table = FlowTable::with_defaults(emit_early, |f: &Flow| mats.push(flow_to_matrix(&f.packets)));
    pcapfile::read_packets(&data, |lt, ts, frame| {
        if let Some(p) = ip_offset(lt, frame).and_then(|o| parse_ip(ts, &frame[o..])) {
            table.add(p);
        }
    })
    .unwrap();
    table.flush();
    drop(table);
    sorted(mats.iter().map(|m| m.iter().flatten().copied().collect()).collect())
}

fn sorted(mut v: Vec<Vec<f32>>) -> Vec<Vec<f32>> {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v
}

fn max_diff(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    a.iter().zip(b).flat_map(|(x, y)| x.iter().zip(y).map(|(p, q)| (p - q).abs())).fold(0.0, f32::max)
}

#[test]
fn features_match_python() {
    for fx in fixtures() {
        let want = sorted(fx.matrices.iter().map(|m| m.iter().flatten().copied().collect()).collect());
        let got = extract(&fx.pcap, false);
        assert_eq!(got.len(), want.len(), "{}: flow count", fx.pcap);
        let d = max_diff(&got, &want);
        assert!(d < 1e-4, "{}: max feature difference {d}", fx.pcap);
    }
}

#[test]
fn live_mode_gives_same_features() {
    for fx in fixtures() {
        assert_eq!(extract(&fx.pcap, true), extract(&fx.pcap, false), "{}", fx.pcap);
    }
}

#[test]
fn predictions_match_python() {
    let model = Path::new(env!("CARGO_MANIFEST_DIR")).join("model/cnn.onnx");
    let clf = Classifier::load(&model).unwrap();
    for fx in fixtures() {
        for (i, m) in fx.matrices.iter().enumerate() {
            let mut x: Matrix = [[0.0; 3]; 30];
            for (r, row) in m.iter().enumerate() {
                x[r].copy_from_slice(row);
            }
            let p = clf.predict(&x).unwrap();
            let d = p.probs.iter().zip(&fx.category_probs[i]).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(d < 1e-4, "{} flow {i}: category prob difference {d}", fx.pcap);
            assert!((p.vpn_prob - fx.vpn_prob[i]).abs() < 1e-4, "{} flow {i}: vpn prob", fx.pcap);
        }
    }
}
