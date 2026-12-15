//! CipherSight live dashboard.
//!
//!   ciphersight serve                    # http://127.0.0.1:8080
//!   ciphersight serve --interface wlan0  # start capturing right away
//!   ciphersight classify capture.pcap    # print predictions, no server

use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};

use ciphersight::capture::{self, Shared};
use ciphersight::flows::{flow_to_matrix, ip_offset, parse_ip, Flow, FlowTable};
use ciphersight::model::Classifier;
use ciphersight::{pcapfile, server};

#[derive(Parser)]
#[command(version, about = "Classify encrypted traffic from packet size, direction and timing")]
struct Cli {
    /// ONNX model exported by tools/export_onnx.py
    #[arg(long, global = true)]
    model: Option<PathBuf>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run the web dashboard
    Serve {
        /// Address to listen on. Keep 127.0.0.1 unless you know who can reach this machine.
        #[arg(long, default_value = "127.0.0.1")]
        host: IpAddr,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// Start live capture on this interface immediately
        #[arg(long)]
        interface: Option<String>,
    },
    /// Classify the flows of a capture file and print them
    Classify { file: PathBuf },
}

fn model_path(arg: Option<PathBuf>) -> Result<PathBuf> {
    if let Some(p) = arg {
        return Ok(p);
    }
    let candidates = [
        PathBuf::from("model/cnn.onnx"),
        PathBuf::from("dashboard/model/cnn.onnx"),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("model/cnn.onnx"),
    ];
    match candidates.into_iter().find(|p| p.exists()) {
        Some(p) => Ok(p),
        None => bail!("model not found; run `python tools/export_onnx.py` or pass --model"),
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let path = model_path(cli.model)?;
    let classifier = Classifier::load(&path).with_context(|| format!("loading model {}", path.display()))?;

    match cli.command {
        Command::Classify { file } => classify_file(&classifier, &file),
        Command::Serve { host, port, interface } => {
            let shared = Shared::new(classifier);
            if let Some(iface) = interface {
                capture::start_live(&shared, &iface)?;
                println!("capturing on {iface}");
            }
            tokio::runtime::Runtime::new()?.block_on(server::serve(shared, SocketAddr::new(host, port)))
        }
    }
}

fn classify_file(classifier: &Classifier, file: &PathBuf) -> Result<()> {
    let data = std::fs::read(file).with_context(|| format!("reading {}", file.display()))?;
    let mut counts = vec![0usize; classifier.categories.len()];
    let mut vpn = 0;
    let mut table = FlowTable::with_defaults(false, |f: &Flow| match classifier.predict(&flow_to_matrix(&f.packets)) {
        Ok(p) => {
            let (c, conf) = p.top();
            counts[c] += 1;
            vpn += (p.vpn_prob > 0.5) as usize;
            println!(
                "{:>4} pkts  {:<14} {:>5.1}%  vpn {:>5.1}%",
                f.packets.len(),
                classifier.categories[c],
                conf * 100.0,
                p.vpn_prob * 100.0
            );
        }
        Err(e) => eprintln!("inference error: {e}"),
    });
    let n = pcapfile::read_packets(&data, |lt, ts, frame| {
        if let Some(p) = ip_offset(lt, frame).and_then(|o| parse_ip(ts, &frame[o..])) {
            table.add(p);
        }
    })?;
    table.flush();
    drop(table);
    let total: usize = counts.iter().sum();
    println!("\n{n} packets, {total} flows, {vpn} VPN");
    for (c, k) in classifier.categories.iter().zip(&counts) {
        println!("  {c:<14} {k}");
    }
    Ok(())
}
