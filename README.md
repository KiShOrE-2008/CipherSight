# CipherSight

### Deep Learning Based Classification of Encrypted Network Traffic Using Flow-Level Packet Features

> Seeing through encrypted traffic without decrypting it. CipherSight identifies what runs on a network from packet size, direction and timing alone.

**Course:** IT5402 – Deep Learning · **Domain:** Cybersecurity
**Department of IT, Chennai Institute of Technology**

---

## Table of Contents

1. [Overview](#1-overview)
2. [Problem Statement](#2-problem-statement)
3. [Objectives](#3-objectives)
4. [Advantages and Use Cases](#4-advantages-and-use-cases)
5. [Datasets](#5-datasets)
6. [Collecting Our Own Dataset](#6-collecting-our-own-dataset)
7. [System Architecture](#7-system-architecture)
8. [Feature Representation](#8-feature-representation)
9. [Models](#9-models)
10. [Training Setup](#10-training-setup)
11. [Evaluation](#11-evaluation)
12. [Real-Time Dashboard](#12-real-time-dashboard)
13. [Tech Stack](#13-tech-stack)
14. [Project Structure](#14-project-structure)
15. [Setup and Usage](#15-setup-and-usage)
16. [Timeline](#16-timeline)
17. [Limitations and Future Work](#17-limitations-and-future-work)
18. [Ethics](#18-ethics)
19. [References](#19-references)

---

## 1. Overview

Most internet traffic is encrypted with TLS, QUIC, VPNs or Tor. That protects users, but it leaves network administrators unable to see what kind of traffic is running on their network.

**CipherSight** is a deep learning system that classifies encrypted traffic into **application categories** (streaming, VoIP, chat, file transfer, email, P2P) and detects **VPN usage**, using only side-channel features:

- packet **size**
- packet **direction**
- **time gap** between packets

No payload is read, and no traffic is decrypted.

**Main model:** 1D Convolutional Neural Network (1D-CNN), compared with LSTM, Transformer and Random Forest.

---

## 2. Problem Statement

Traditional traffic classification fails on encrypted traffic:

| Method | How it works | Why it fails today |
| --- | --- | --- |
| Port-based | Port 443 = web, 5060 = VoIP | Apps share port 443 or use random ports |
| Deep packet inspection (DPI) | Reads payload signatures | Payload is encrypted; decrypting breaks privacy |
| Classic ML on statistics | Hand-made flow features + Naive Bayes / k-NN | Needs expert features, generalises poorly |
| **Deep learning (this project)** | Learns patterns from packet sequences | Works on encrypted traffic, no manual features |

**Key insight:** encryption hides the *content*, not the *rhythm*. A video stream sends large packets in steady bursts, a voice call sends small packets at a fast regular rate, and chat is small and irregular. A model can learn these patterns.

---

## 3. Objectives

1. Build a pipeline that turns raw packet captures (PCAP) into flow sequences, with no payload, IP addresses or ports.
2. Train a 1D-CNN that classifies flows into **6 categories** and detects **VPN vs non-VPN**.
3. Compare it with LSTM, Transformer and Random Forest models.
4. Build a real-time dashboard that classifies live traffic.
5. Test robustness against packet padding.
6. Collect a small custom dataset of Indian apps to test generalisation.

---

## 4. Advantages and Use Cases

### Why not just decrypt the traffic?

TLS interception (decrypt → inspect → re-encrypt) has real problems:

- **Privacy:** exposes banking, medical and personal data
- **Cost:** needs expensive hardware to decrypt every packet
- **Breakage:** apps with certificate pinning (banking, UPI, WhatsApp) refuse intercepted connections
- **Legal risk:** decrypting users' traffic can violate privacy rules

This project avoids all of that by looking only at metadata.

### Use cases

| Use case | Example |
| --- | --- |
| Quality of service | Prioritise online classes and video calls over bulk downloads on campus Wi-Fi |
| Policy enforcement | Detect VPN or torrent use that bypasses the firewall |
| Security monitoring | Flag unusual encrypted flows, e.g. P2P traffic from a server |
| Bandwidth planning | "40% of traffic is video streaming" guides upgrades |

Industry products such as Cisco Encrypted Traffic Analytics use the same idea.

> **One-line summary:** CipherSight gives network visibility and security monitoring on encrypted traffic, without decryption.

---

## 5. Datasets

### 5.1 Primary: ISCX VPN-nonVPN 2016

- **Source:** Canadian Institute for Cybersecurity, University of New Brunswick
- **Download:** <https://www.unb.ca/cic/datasets/vpn.html> (free; may ask for name and email)
- **Size:** about 28 GB of PCAP files
- **Classes:** 14 (7 traffic types × VPN / non-VPN)
- **Flows after extraction:** roughly 1.5 lakh (published studies report about 146,000–163,000)

| Category | Example apps | Traffic pattern |
| --- | --- | --- |
| Email | Thunderbird, Gmail | Short bursts, small packets |
| Chat | Facebook, Hangouts, Skype chat | Small, irregular, both directions |
| Streaming | YouTube, Netflix, Spotify, Vimeo | Large downstream packets in steady bursts |
| File transfer | SFTP, FTPS, Skype file | Long runs of full-size packets |
| VoIP | Skype, Facebook, Hangouts calls | Small packets at a fast, regular rate |
| P2P | BitTorrent | Many parallel flows, mixed sizes |

Web browsing is excluded because its captures overlap with other categories.

**Known issues to mention in the report:**
- Classes are heavily unbalanced (audio and file classes dominate).
- Some VPN captures have been reported to contain readable, unencrypted content.

**Tips:**
- Download only the **PCAP** files (not the ARFF/CSV feature files).
- Start with 2–3 files per category, build the pipeline, then add more.
- Download straight into Kaggle or Google Drive to avoid moving 28 GB through a laptop.

**How ISCX files are labelled:** `src/preprocess.py` maps file names to categories with keyword rules (`ISCX_RULES`), and a `vpn` prefix marks VPN captures. Files that match no rule (for example browsing) are skipped and listed. Video-call files (`*_video*`) are mapped to VoIP; edit `ISCX_RULES` if you decide otherwise, and say so in the report.

### 5.2 Secondary: MIT Lincoln Laboratory VNAT

A newer set of labelled VPN and non-VPN PCAP files across 10 applications. Useful as a second test set.

### 5.3 Custom dataset

Our own captures of apps common in India. See [Section 6](#6-collecting-our-own-dataset).

---

## 6. Collecting Our Own Dataset

### 6.1 Approach

Capture **one app at a time**. Each capture file then has a single, known label.

| Category | Apps | Sessions (each with and without VPN) |
| --- | --- | --- |
| Streaming | YouTube, Hotstar, Spotify | 5–6 each |
| VoIP | WhatsApp call, Google Meet audio | 5–6 each |
| Chat | WhatsApp, Telegram, Instagram DMs | 5–6 each |
| File transfer | Google Drive upload / download | 5–6 each |
| Email | Gmail | 5–6 each |
| P2P | qBittorrent (Linux ISOs only) | 3–4 each |

Each session runs 5–10 minutes. Spread sessions across different days and Wi-Fi networks.

### 6.2 File naming

```
<category>_<app>_<vpn|nonvpn>_<nn>.pcap

streaming_hotstar_vpn_03.pcap
voip_whatsapp_nonvpn_01.pcap
```

Labels are read straight from the file name. `<category>` must be one of `email`, `chat`, `streaming`, `file_transfer`, `voip`, `p2p`.

### 6.3 Using Wireshark (Linux)

**Install:**

```bash
sudo apt install wireshark tshark
sudo usermod -aG wireshark $USER   # then log out and back in
```

Choose **Yes** when asked whether non-superusers may capture packets.

**Capture with the GUI:**

1. Open Wireshark and double-click your Wi-Fi interface (`wlan0` or `wlp2s0`, the one with a moving graph).
2. Close all other apps and tabs.
3. Use one app for 5–10 minutes.
4. Click **Stop** (red square).
5. **File → Save As** → format **pcap** → name it using the convention above.

**Useful display filters:**

| Filter | Shows |
| --- | --- |
| `tls` | Encrypted HTTPS traffic |
| `udp` | Calls and QUIC (YouTube) |
| `ip.addr == 192.168.1.5` | One device only |
| `!(dns \|\| arp \|\| mdns)` | Hides background noise |

**Capture with TShark (recommended for the dataset):**

```bash
# Record 10 minutes, then stop automatically
tshark -i wlan0 -a duration:600 -w streaming_youtube_nonvpn_01.pcap
```

**Explore a capture:**
- **Statistics → Conversations:** each flow and its byte count
- **Statistics → I/O Graphs:** traffic pattern over time (good for slides: streaming shows bursts, VoIP a flat regular line)

### 6.4 Capturing phone traffic

- **PCAPdroid** (Android, free, open source, no root): captures traffic to a PCAP file and shows which app made each connection.
- Or connect the phone to the laptop's hotspot and capture on the hotspot interface.

### 6.5 VPN captures

Use a free VPN service, or run your own WireGuard server on an Oracle Cloud Always Free VM.

### 6.6 How we use it

- **Train on ISCX, test on our data:** if accuracy holds, the model generalises to new apps and networks.
- **Fine-tune:** train on ISCX, then fine-tune on part of our data and compare before and after.

---

## 7. System Architecture

```
┌──────────────────┐   ┌──────────────────┐   ┌──────────────────────┐
│ 1. Packet capture │──▶│ 2. Flow extraction│──▶│ 3. Feature sequences │
│ PCAP / live Scapy │   │ 5-tuple FlowTable │   │ first 30 packets     │
└──────────────────┘   └──────────────────┘   └──────────┬───────────┘
                                                          │
┌──────────────────┐   ┌──────────────────┐   ┌──────────▼───────────┐
│ 6. Prediction     │◀──│ 5. 1D-CNN model   │◀──│ 4. Remove identifiers│
│ category + VPN    │   │ shared layers,    │   │ drop IPs, ports,     │
│ on dashboard      │   │ two output heads  │   │ payload; normalise   │
└──────────────────┘   └──────────────────┘   └──────────────────────┘
```

The same flow code (`src/flows.py`) is used for training data and for the live dashboard, so the model sees identical features in both.

### Preprocessing steps

1. Split PCAPs into bidirectional flows by 5-tuple (src IP, dst IP, src port, dst port, protocol). A flow ends after **10 s idle** or **15 s total**; later packets on the same 5-tuple start a new flow. The 15 s limit matters for VPN captures, where all traffic runs in one long tunnel flow.
2. Drop flows with fewer than 5 packets; remove DNS, mDNS, LLMNR, NetBIOS, SSDP, DHCP, NTP and multicast traffic (ARP is not IP and never enters a flow).
3. Keep the first 30 packets of each flow; zero-pad shorter flows.
4. Extract size (IP total length), direction and time gap per packet.
5. Normalise: size ÷ 1500, time gap as log(1 + milliseconds).
6. Balance classes: the training set is undersampled to at most 5,000 flows per category, and the loss uses class weights.

### Preventing data leakage

- IP addresses, ports and payload bytes are **never** given to the model. Otherwise it memorises which server belongs to which app.
- Train/test split is done **by capture file**, not by random flow, so flows from one recording session never appear in both sets.
- Split: 70% train · 15% validation · 15% test (by flow count, stratified by category and VPN; saved to `split_session_seed42.npz` so every model uses the same test set). ISCX "a"/"b" file pairs (e.g. `email1a` / `email1b`) look like the same session captured twice, so each pair is kept in one split.

---

## 8. Feature Representation

Each flow becomes a **30 × 3** matrix:

| Packet | Size (÷1500) | Direction | Time gap (log) |
| --- | --- | --- | --- |
| 1 | 0.05 | +1 | 0.00 |
| 2 | 0.97 | −1 | 1.20 |
| 3 | 0.97 | −1 | 0.10 |
| … | … | … | … |
| 30 | 0.03 | +1 | 0.85 |

- **Direction:** +1 client → server, −1 server → client, 0 for padding rows (the client is the side that sent the first packet)
- **Time gap:** log(1 + gap in ms); 0 for the first packet
- Values above are illustrative: a small request, then full-size downstream packets (typical start of a video stream).

---

## 9. Models

### 9.1 Main model: 1D-CNN

| Layer | Configuration | Output shape |
| --- | --- | --- |
| Input | 30 packets × 3 features | 30 × 3 |
| Conv1D + BatchNorm + ReLU | 64 filters, kernel 3 | 30 × 64 |
| MaxPool1D | pool 2 | 15 × 64 |
| Conv1D + BatchNorm + ReLU | 128 filters, kernel 3 | 15 × 128 |
| MaxPool1D | pool 2 | 7 × 128 |
| Conv1D + BatchNorm + ReLU | 128 filters, kernel 3 | 7 × 128 |
| Global average pooling | — | 128 |
| Dropout | 0.3 | 128 |
| Dense + ReLU | 64 units | 64 |
| Head 1: Softmax | application category | 6 |
| Head 2: Sigmoid | VPN or non-VPN | 1 |

**Multi-task loss:** `loss = CrossEntropy(category) + BCE(vpn)`

### 9.2 Comparison models

| Model | Configuration | Role |
| --- | --- | --- |
| Random Forest | 200 trees on flow statistics (mean, std, min, max of size and gap, packet count, upload share) | Classic ML baseline |
| LSTM | 2 layers, 128 hidden units, padding skipped | Models packet order and timing |
| Transformer encoder | 2 layers, 4 heads, d_model 64, learned positions, padding masked | Links packets far apart |
| **1D-CNN** | As above | Main model |

All deep models share the same two-headed output block (`src/models.py`).

---

## 10. Training Setup

| Setting | Value |
| --- | --- |
| Optimiser | Adam, learning rate 0.001 |
| Batch size | 128 |
| Epochs | Up to 50, early stopping after 7 with no validation improvement |
| Class imbalance | Class-weighted cross-entropy + cap of 5,000 training flows per category |
| LR schedule | Halve on validation-loss plateau (patience 3) |
| Hardware | Kaggle Notebooks or Google Colab free GPU (CPU works for small runs) |
| Model selection | Best validation macro F1 |

---

## 11. Evaluation

### Metrics

- **Accuracy:** share of flows classified correctly
- **Precision, recall, F1:** per class and macro-averaged (primary metric: macro F1)
- **Confusion matrix:** which categories get mixed up
- **Inference time:** ms per flow on a laptop CPU (one flow at a time, as in live use)
- **Robustness:** F1 drop when 0–100 random bytes are padded onto packets

### Results (fill in after training)

`python src/evaluate.py` writes this table to `results/results.md`.

| Model | Accuracy (%) | Macro F1 | VPN accuracy (%) | Inference (ms/flow) |
| --- | --- | --- | --- | --- |
| Random Forest | | | | |
| LSTM | | | | |
| Transformer | | | | |
| 1D-CNN | | | | |

**Targets:** over 90% category accuracy and over 95% VPN detection. These are goals, not results yet.

**Expected observations:**
- Deep models beat the Random Forest baseline.
- VoIP and streaming are easiest; chat and email are most often confused.
- Inference takes a few ms per flow on CPU, fast enough for live use.

---

## 12. Real-Time Dashboard

There are two dashboards. The **Rust dashboard** is the main demo; the **Streamlit app** is a quick Python fallback.

### 12.1 Rust dashboard (`dashboard/`)

One binary captures packets, builds flows, runs the 1D-CNN and serves the web page. No Python is needed at runtime.

```
Browser (HTML/JS, compiled into the binary)
   ▲  WebSocket: one message per classified flow
Rust server (axum)
   ├─ live capture      raw AF_PACKET socket via pnet (no libpcap needed)
   ├─ replay            built-in .pcap / .pcapng reader
   ├─ flow features     src/flows.rs, a line-by-line port of src/flows.py
   └─ inference         tract (pure-Rust ONNX runtime), cnn.onnx from tools/export_onnx.py
```

1. Packets are read from the laptop's own interface (non-promiscuous).
2. Flows are grouped exactly as in training (10 s idle, 15 s active timeout).
3. When a flow reaches 30 packets (or times out), the CNN classifies it.
4. The page shows live KPIs, a traffic-share donut, a timeline (hollow dots = VPN) and a table of flows; click a row for all class probabilities.

**Train/serve parity:** `tools/export_onnx.py` writes the features and predictions Python produces for the PCAPs in `dashboard/tests/fixtures/`, and `cargo test` fails if Rust differs by more than 1e-4. Re-run the export (with `--fixtures`) every time the model is retrained.

**Safety:** it listens on `127.0.0.1` by default and rejects cross-site requests (foreign `Host`/`Origin`, POSTs without the `x-ciphersight` header), so other web pages cannot start captures. Only protocol, packet count and predictions are kept; no payload, IP address or port.

### 12.2 Streamlit fallback (`app.py`)

Same features via `src/flows.py`, using Scapy for live capture; also has a replay mode.

**Demo idea:** open YouTube and start a WhatsApp call, and show the labels change live. Capture on `wlan0`, not on the VPN's `tun0`/`wg0`: the model was trained on what the VPN tunnel looks like from outside.

---

## 13. Tech Stack

All tools are free and open source.

| Layer | Tools |
| --- | --- |
| Capture | Wireshark, TShark, PCAPdroid (Android), Scapy (live) |
| Flow extraction | Own 5-tuple flow table (`src/flows.py`), dpkt for reading PCAP/PCAPNG |
| Data | Pandas, NumPy |
| Models | PyTorch, Scikit-learn |
| Visualisation | Matplotlib, Seaborn, Altair |
| Dashboard | Rust (axum, pnet, tract ONNX runtime) + plain HTML/JS; Streamlit fallback |
| Model export | ONNX (onnx, onnxruntime for checking) |
| Compute | Kaggle Notebooks, Google Colab (free GPU) |
| Version control | Git, GitHub |

---

## 14. Project Structure

```
ciphersight/
├── data/
│   ├── raw/              # ISCX PCAP files
│   ├── custom/           # our own captures
│   └── processed/        # X.npy, y_cat.npy, y_vpn.npy, groups.npy, meta.json, split
├── notebooks/
│   └── exploration.ipynb
├── src/
│   ├── common.py         # categories, constants, flow statistics
│   ├── flows.py          # packet parsing, flow table, 30x3 feature encoding
│   ├── preprocess.py     # PCAP folder -> feature arrays, labels from file names
│   ├── dataset.py        # file-level split, class cap/weights, PyTorch Dataset
│   ├── models.py         # 1D-CNN, LSTM, Transformer
│   ├── baseline.py       # Random Forest
│   ├── train.py          # training loop, early stopping, checkpoints
│   ├── inference.py      # one predict() interface over all models
│   ├── evaluate.py       # metrics, confusion matrices, comparison table
│   └── robustness.py     # padding attack test
├── tools/
│   ├── capture.sh        # record a labelled custom capture session
│   ├── export_onnx.py    # CNN -> ONNX for the Rust dashboard, + parity fixtures
│   └── make_synthetic.py # fake labelled PCAPs for testing the pipeline
├── dashboard/            # Rust live dashboard (single binary)
│   ├── src/              # flows.rs, pcapfile.rs, model.rs, capture.rs, server.rs, main.rs
│   ├── static/           # index.html, app.js, style.css (embedded at build time)
│   ├── model/            # cnn.onnx + cnn.json (categories)
│   └── tests/            # parity test against Python + fixture captures
├── docs/                 # showcase website (GitHub Pages, no build step)
│   ├── index.html, style.css, main.js
│   ├── assets/           # dashboard screenshot, published result figures
│   └── results.json      # written by tools/update_site.py (absent until real results)
├── app.py                # Streamlit fallback dashboard
├── checkpoints/          # saved models
├── results/              # plots and tables
├── requirements.txt
└── README.md
```

---

## 15. Setup and Usage

```bash
# 1. Install (CPU-only PyTorch shown; on Colab/Kaggle torch is preinstalled)
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 2. (Optional) test the whole pipeline on synthetic data first
python tools/make_synthetic.py --out data/synthetic
python src/preprocess.py --input data/synthetic --output data/processed_synth
python src/train.py --model cnn --data data/processed_synth --epochs 5

# 3. Put ISCX PCAPs in data/raw/ and custom captures in data/custom/

# 4. Preprocess
python src/preprocess.py --input data/raw --output data/processed
python src/preprocess.py --input data/custom --output data/processed_custom
python src/dataset.py                      # show the file-level split

# 5. Train
python src/baseline.py
python src/train.py --model cnn
python src/train.py --model lstm
python src/train.py --model transformer

# 6. Evaluate
python src/evaluate.py
python src/robustness.py
python src/evaluate.py --external data/processed_custom   # generalisation test

# 7. Fine-tune on custom data (Section 6.6), then compare
python src/train.py --model cnn --data data/processed_custom --init checkpoints/cnn.pt --lr 1e-4 --tag cnn_finetuned
python src/evaluate.py --data data/processed_custom --models cnn cnn_finetuned

# 8. Export the CNN for the Rust dashboard (and refresh the parity fixtures)
pip install onnx onnxscript onnxruntime
python tools/export_onnx.py --fixtures dashboard/tests/fixtures/*.pcap dashboard/tests/fixtures/*.pcapng

# 9. Rust dashboard (install Rust once from https://rustup.rs)
cd dashboard
cargo test --release                  # parity with Python + unit tests
cargo build --release
# where Cargo put the binary (target/ by default, or the target-dir in .cargo/config.toml)
BIN="$(cargo metadata --format-version 1 --no-deps | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')/release/ciphersight"
sudo setcap cap_net_raw,cap_net_admin=eip "$BIN"   # live capture rights
"$BIN" serve                          # open http://127.0.0.1:8080
"$BIN" classify ../data/custom/voip_whatsapp_nonvpn_01.pcap   # no server

# 10. Showcase website: preview locally, publish real results to it
python -m http.server 8090 --directory docs     # open http://127.0.0.1:8090
python tools/update_site.py --dataset "ISCX VPN-nonVPN 2016"

# Streamlit fallback (live mode needs capture permission; replay mode does not)
streamlit run app.py
```

Live capture permission for the Streamlit fallback, without running everything as root:

```bash
sudo setcap cap_net_raw,cap_net_admin=eip "$(readlink -f .venv/bin/python)"
```

`setcap` has to be repeated after every `cargo build`, because the binary is replaced.

**Project on an NTFS/exFAT drive?** `setcap` cannot work there: the capability is stored in a Linux extended attribute that NTFS does not keep, and such drives are usually mounted `nosuid`, which makes the kernel ignore file capabilities anyway. Keep the project where it is and send only the Rust build output to a Linux drive: copy `dashboard/.cargo/config.toml.example` to `dashboard/.cargo/config.toml` and set an absolute `target-dir` (Cargo does not expand `~`). The file is per-machine and ignored by git. The `BIN=...` line above finds the binary either way.

**Showcase website.** `docs/` is a static site; GitHub Pages can serve it with no build step (repository Settings → Pages → Deploy from branch → `main` / `/docs`). Until `tools/update_site.py` writes `docs/results.json`, the Results section shows "training in progress" with the targets, so no synthetic numbers are ever published. The packet animations on the page are illustrative patterns, labelled as such.

**Notes**
- All scripts share the same `--seed` (default 42), so baseline, deep models and evaluation use the same test files.
- If the data changes, delete `data/processed/split_session_seed42.npz` so the split is rebuilt.
- `--max-flows-per-file` in `preprocess.py` keeps very large captures from dominating.

---

## 16. Timeline

| Weeks | Work | Deliverable |
| --- | --- | --- |
| 1–2 | Literature study, dataset download, explore PCAPs in Wireshark | Literature summary |
| 3–4 | Flow extraction and feature pipeline; start custom captures | Clean feature dataset |
| 5 | Random Forest baseline | Baseline results |
| 6–7 | Train 1D-CNN, LSTM, Transformer | Trained models |
| 8 | Evaluation, confusion matrices, robustness, custom-data test | Results table |
| 9 | Streamlit live dashboard | Working demo |
| 10 | Report and presentation | Final report and slides |

---

## 17. Limitations and Future Work

**Limitations**
- ISCX was recorded in 2016; QUIC and newer apps may behave differently.
- Accuracy may drop on very different networks.
- Deliberate padding or traffic shaping can reduce accuracy.
- Classifies categories, not specific apps.

**Future work**
- Larger custom dataset of Indian apps (Hotstar, WhatsApp calls, UPI apps).
- Tor detection with the ISCX Tor-nonTor dataset.
- Malware command-and-control traffic detection.
- Explainability with SHAP or Grad-CAM.
- Compress the model to run on a router or Raspberry Pi.

---

## 18. Ethics

- No traffic is decrypted and no payload is read or stored.
- No individual users are identified.
- Live testing and custom captures use **only our own devices and our own traffic**. Never capture other people on shared hostel or college Wi-Fi.
- Any real deployment should follow the organisation's monitoring policy and inform users.

---

## 19. References

1. G. Draper-Gil, A. H. Lashkari, M. Mamun, A. A. Ghorbani, "Characterization of Encrypted and VPN Traffic Using Time-Related Features," ICISSP, 2016.
2. M. Lotfollahi, M. Jafari Siavoshani, R. Shirali Hossein Zade, M. Saberian, "Deep Packet: A Novel Approach for Encrypted Traffic Classification Using Deep Learning," Soft Computing, 2020.
3. W. Wang, M. Zhu, J. Wang, X. Zeng, Z. Yang, "End-to-End Encrypted Traffic Classification with One-Dimensional Convolution Neural Networks," IEEE ISI, 2017.
4. T. Shapira, Y. Shavitt, "FlowPic: Encrypted Internet Traffic Classification is as Easy as Image Recognition," IEEE INFOCOM Workshops, 2019.
5. X. Lin et al., "ET-BERT: A Contextualized Datagram Representation with Pre-training Transformers for Encrypted Traffic Classification," WWW, 2022.
6. A. W. Moore, D. Zuev, "Internet Traffic Classification Using Bayesian Analysis Techniques," ACM SIGMETRICS, 2005.
7. Canadian Institute for Cybersecurity, [ISCX VPN-nonVPN Dataset (2016)](https://www.unb.ca/cic/datasets/vpn.html), University of New Brunswick.
8. MIT Lincoln Laboratory, [VPN/Non-VPN Network Application Traffic Dataset (VNAT)](https://www.ll.mit.edu/r-d/datasets/vpnnonvpn-network-application-traffic-dataset-vnat).

> Reference details were written from general knowledge; verify volumes and page numbers on Google Scholar before submission.
