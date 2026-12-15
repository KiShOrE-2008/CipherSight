# CipherSight: Implementation Plan

Status as of 20 Dec 2026. The plan covers everything from here to the final report and demo.
Owners are a suggestion: **A** and **B** are the two team members; split them as you like.

---

## 1. Where things stand

| Area | State | Notes |
| --- | --- | --- |
| Feature pipeline (`src/flows.py`, `preprocess.py`) | Done, tested | 5-tuple flows, 10 s idle / 15 s active, first 30 packets, 30×3 features |
| Session-level split (`src/dataset.py`) | Done | ISCX a/b file pairs kept in one split |
| Models (1D-CNN, LSTM, Transformer, RF) | Code done | Only trained on synthetic data so far |
| Training / evaluation / robustness scripts | Done, tested on synthetic data | `results/` and `checkpoints/` hold synthetic runs: replace them |
| Rust dashboard (`dashboard/`) | Done, 7/7 tests pass | Live capture untested (needs `setcap`); ships the synthetic model |
| Streamlit fallback (`app.py`) | Done | |
| Showcase website (`docs/`) | Done | Results section waits for real numbers |
| Capture helper (`tools/capture.sh`) | Done | No custom captures recorded yet |
| ISCX data | **1 of ~5 PCAP zips** | NonVPN-01 only: chat, email, VoIP, non-VPN; 5,006 flows |
| Custom dataset | **Not started** | |
| Report and slides | **Not started** | |

**The critical path is data.** Nothing below Phase 2 means anything until all six categories exist in both VPN and non-VPN form.

---

## 2. Ground rules

- **No commits from Claude.** You commit and push yourselves.
- **Raw captures live on the home drive** (`~/Desktop/Dataset/`, 45 GB free). The project drive has only 5 GB and the full ISCX set is about 28 GB. Only the processed arrays (a few MB) go in the project.
- **Split by recording session, never by flow.** Any new naming pattern must be checked against `session_of()` in `src/dataset.py` before training.
- **Never publish synthetic numbers.** The website and report use ISCX and custom-data results only.
- **One seed for the split, several for training.** Report mean ± std over training seeds (see 4.4).

---

## 3. Phases at a glance

| # | Phase | Effort | Depends on | Owner |
| --- | --- | --- | --- | --- |
| 0 | Housekeeping and storage | 0.5 day | – | A |
| 1 | Finish the ISCX download | 1–2 days (mostly waiting) | 0 | B |
| 2 | Preprocess and audit the data | 2 days | 1 | A |
| 3 | Code additions for experiments | 2 days | – (can start now) | A |
| 4 | Baseline and deep model training | 4 days | 2, 3 | A + B |
| 5 | Evaluation, robustness, ablations | 3 days | 4 | B |
| 6 | Custom Indian-app dataset | 5 days, spread out | 0 (start now) | B |
| 7 | Generalisation and fine-tuning | 2 days | 4, 6 | A |
| 8 | Dashboard with the real model | 2 days | 4 | A |
| 9 | Website and GitHub Pages | 0.5 day | 5 | B |
| 10 | Report and presentation | 6 days | 5, 7, 8 | A + B |

Phases 3 and 6 do not depend on the download, so start them now.

---

## 4. Phases in detail

### Phase 0: Housekeeping and storage (A, 0.5 day)

- [ ] Move the extracted captures off the project drive:
  ```bash
  mkdir -p ~/Desktop/Dataset/extracted
  mv data/raw/iscx_nonvpn_01 ~/Desktop/Dataset/extracted/
  ```
- [ ] Clear the synthetic runs so nothing gets mixed up later:
  ```bash
  rm -f checkpoints/*.pt checkpoints/rf.joblib results/*
  rm -rf data/processed_synth data/synthetic
  ```
- [ ] Keep `dashboard/model/cnn.onnx` until Phase 8 replaces it (the parity tests use it).

**Done when:** `data/raw/` is empty, `results/` is empty, and the project drive has more than 6 GB free.

### Phase 1: Finish the ISCX download (B, 1–2 days)

- [ ] From <https://www.unb.ca/cic/datasets/vpn.html>, download the remaining **PCAP** zips (the rest of the NonVPN parts and the VPN parts; check the page for exact names) into `~/Desktop/Dataset/`.
- [ ] Test each zip before extracting: `unzip -tq <file>.zip`.
- [ ] Extract each zip into its own folder under `~/Desktop/Dataset/extracted/`.
- [ ] Label dry run, with no processing:
  ```bash
  .venv/bin/python -c "
  import sys; sys.path.insert(0,'src')
  from pathlib import Path; from preprocess import label_from_name
  from dataset import session_of
  for f in sorted(Path.home().glob('Desktop/Dataset/extracted/*/*.pcap*')):
      print(f'{f.name:40s} {label_from_name(f)}  session={session_of(f.name)}')"
  ```
- [ ] Review the output:
  - Browsing files should be skipped (`None`).
  - Video-call files map to VoIP (our decision; state it in the report).
  - Every VPN file starts with `vpn`.
  - Check pairs like `vpn_netflix_A` / `vpn_netflix_B`. If they are the same session recorded twice, extend `session_of()` to strip `_a`/`_b`, as it already does for `email1a`/`email1b`.

**Done when:** every file has the intended label and session, and all 12 (category × VPN) cells have at least 3 sessions, or the gaps are written down.

### Phase 2: Preprocess and audit the data (A, 2 days)

- [ ] Run preprocessing on everything, writing only small outputs into the project:
  ```bash
  .venv/bin/python src/preprocess.py \
      --input ~/Desktop/Dataset/extracted --output data/processed \
      --workers 4 --max-flows-per-file 3000
  ```
  `--max-flows-per-file` stops single huge captures (e.g. `facebook_audio3`/`4`, 58% of today's flows) from dominating.
- [ ] Print and save the split summary with `python src/dataset.py`. Check that val and test each contain at least one session per (category, VPN) cell.
- [ ] **New script `tools/audit_flows.py`** (Phase 3), checking per capture file:
  - the flow count and the share of flows with fewer than 30 packets;
  - the protocol mix (TCP/UDP);
  - the top destination ports, held in memory only and never saved, to spot background traffic (Windows Update, NTP, etc.) that inherits the file's label.
- [ ] Record the known dataset issues for the report: class imbalance, background noise, and some VPN captures reportedly containing readable content.
- [ ] Optional: hold out a few streaming flows by app (YouTube vs Netflix) to test per-app generalisation.

**Done when:** `data/processed/` holds all ISCX data, the split has no empty cells (or the gaps are documented), and an audit table is saved in `results/data_audit.csv`.

### Phase 3: Code additions for experiments (A, 2 days, can start now)

| Task | File | Why |
| --- | --- | --- |
| `--split-seed` separate from `--seed` | `train.py`, `baseline.py`, `evaluate.py` | Repeat training with several seeds on the **same** test set, giving mean ± std |
| `--drop-feature size\|direction\|gap` | `train.py`, `evaluate.py` | Ablation: how much each feature matters |
| Per-VPN breakdown in the results | `evaluate.py` | Category accuracy on VPN vs non-VPN flows separately |
| `--seq-len` (e.g. 10/20/30) | `flows.py`, `preprocess.py`, `models.py` | How many packets are needed: early classification is a strong report point |
| `tools/audit_flows.py` | new | Data audit (Phase 2) |
| `tools/arff_baseline.py` (optional) | new | RF on the ISCX ARFF time features, to compare with the 2016 Draper-Gil paper |
| `tools/run_all.sh` | new | One script: baseline → 3 models × 3 seeds → evaluate → robustness |

Add a short test for each: run on synthetic data (`tools/make_synthetic.py`) and check the outputs have the right shapes.

**Done when:** each flag works end to end on synthetic data.

### Phase 4: Baseline and deep model training (A + B, 4 days)

Training runs on Kaggle or Colab (free GPU). `data/processed/` is only a few MB, so upload it as a dataset.

- [ ] Random Forest: `python src/baseline.py`
- [ ] For each model in `cnn lstm transformer` and seeds `1 2 3`:
  ```bash
  python src/train.py --model cnn --seed 1 --split-seed 42 --tag cnn_s1
  ```
- [ ] Keep the best checkpoint by validation macro F1 (already automatic).
- [ ] Save `results/history_*.json`. Plot the loss and macro F1 curves for the report.
- [ ] Sanity checks:
  - Train accuracy far above validation means overfitting: try dropout 0.5 or weight decay 1e-4.
  - If the VPN head sticks at the majority class (seen in the synthetic runs), raise `--vpn-weight` to 2–3.
  - If chat or email recall is near 0, check class weights and raise `--cap` or the class count.

**Done when:** 1 RF + 9 deep checkpoints exist, and every model beats a majority-class guess on validation macro F1.

### Phase 5: Evaluation, robustness and ablations (B, 3 days)

- [ ] `python src/evaluate.py` gives the main table (accuracy, macro F1, VPN accuracy, ms/flow) plus confusion matrices.
- [ ] Aggregate the seeds into mean ± std (small addition to `evaluate.py`, or a notebook).
- [ ] `python src/robustness.py` gives F1 under 0–100 bytes of random padding.
- [ ] Ablations (CNN only): drop size, drop direction, drop gap; sequence length 10/20/30.
- [ ] Per-VPN breakdown: does category accuracy fall inside a VPN tunnel?
- [ ] Optional: the ARFF baseline vs the published Draper-Gil numbers.
- [ ] Error analysis: 5–10 misclassified flows per weak class, plotted with the notebook's plots.

**Done when:** every number the report needs is in `results/` and the plots in `results/*.png` are final.

### Phase 6: Custom Indian-app dataset (B, about 5 days spread over 2–3 weeks, start now)

Record with `tools/capture.sh`, writing to `data/custom/`. Raw captures can also move to the home drive later.

| Category | Apps | Sessions per VPN mode | Length |
| --- | --- | --- | --- |
| Streaming | YouTube, Hotstar, Spotify | 5 | 10 min |
| VoIP | WhatsApp call, Google Meet audio | 5 | 5–10 min |
| Chat | WhatsApp, Telegram, Instagram DMs | 5 | 10 min |
| File transfer | Google Drive upload/download | 5 | until done |
| Email | Gmail | 5 | 10 min |
| P2P | qBittorrent, Linux ISOs only | 3 | 10 min |

- [ ] Set up the VPN: a WireGuard server on an Oracle Cloud free VM, or a free VPN client. Capture on `wlan0`, not `wg0`.
- [ ] Phone apps: use PCAPdroid, or route the phone through the laptop hotspot and capture on the hotspot interface.
- [ ] Spread sessions over at least 3 days and 2 networks. `sessions.csv` records this automatically.
- [ ] Ethics: only your own devices and your own traffic. Never on shared hostel or college Wi-Fi.
- [ ] Preprocess separately: `python src/preprocess.py --input data/custom --output data/processed_custom`.

**Done when:** about 300 sessions are recorded (or as many as time allows, with at least 3 per cell) and `data/processed_custom/` exists.

### Phase 7: Generalisation and fine-tuning (A, 2 days)

- [ ] Zero-shot (train on ISCX, test on custom): `python src/evaluate.py --external data/processed_custom`
- [ ] Fine-tune:
  ```bash
  python src/train.py --model cnn --data data/processed_custom --init checkpoints/cnn_s1.pt --lr 1e-4 --tag cnn_finetuned
  python src/evaluate.py --data data/processed_custom --models cnn_s1 cnn_finetuned
  ```
- [ ] Optional: a learning curve, fine-tuning on 10/25/50/100% of the custom training sessions.
- [ ] Discuss why accuracy drops on new data: QUIC, newer app versions, different networks.

**Done when:** you have a before/after table for zero-shot vs fine-tuned on the custom test sessions.

### Phase 8: Dashboard with the real model (A, 2 days)

- [ ] Export the best CNN and refresh the parity fixtures:
  ```bash
  cp checkpoints/cnn_s1.pt checkpoints/cnn.pt      # or the fine-tuned one for the live demo
  python tools/export_onnx.py --fixtures dashboard/tests/fixtures/*.pcap dashboard/tests/fixtures/*.pcapng
  cd dashboard && cargo test --release && cargo build --release
  ```
- [ ] Grant capture rights:
  ```bash
  sudo setcap cap_net_raw,cap_net_admin=eip ~/.cache/ciphersight-target/release/ciphersight
  ```
  The binary builds on the home drive because `dashboard/.cargo/config.toml` says so: `setcap` cannot work on the NTFS Data drive. Repeat `setcap` after every build.
- [ ] First real live-capture test (never done before). Check that:
  - [ ] a YouTube session shows mostly Streaming;
  - [ ] a WhatsApp call shows mostly VoIP;
  - [ ] VPN on/off changes the VPN flag;
  - [ ] the app runs 30 minutes without crashing, with acceptable memory use.
- [ ] Prepare replay fallback files: one short capture per category, in case live capture fails during the demo.
- [ ] Rehearse the demo script (Section 6) twice.

**Done when:** the live demo works on the presentation laptop and network, with the replay fallback ready.

### Phase 9: Website and GitHub Pages (B, 0.5 day)

- [ ] `python tools/update_site.py --dataset "ISCX VPN-nonVPN 2016"`
- [ ] Re-take `docs/assets/dashboard.png` from a real live session. Steps are in the README.
- [ ] Preview with `python -m http.server 8090 --directory docs`.
- [ ] After you commit and push: GitHub repo Settings → Pages → `main` / `/docs`.

**Done when:** the public page shows the real results and a real dashboard screenshot.

### Phase 10: Report and presentation (A + B, 6 days)

Report outline (owner per section):

1. Introduction and motivation (B)
2. Related work: port-based, DPI, classic ML, Deep Packet, FlowPic, ET-BERT (B)
3. Datasets: ISCX, the custom dataset, known issues (B)
4. Method: flows, features, leakage prevention, models, losses (A)
5. Experiments: setup and hyperparameters (A)
6. Results: main table, confusion matrices, VPN breakdown, ablations, sequence length, robustness (A)
7. Generalisation: custom data, fine-tuning (A)
8. Real-time system: architecture, Rust/Python parity, latency (A)
9. Limitations, ethics, future work (B)
10. References: check every one on Google Scholar (B)

- [ ] Slides: 12–15 slides, built from the website's sections and figures.
- [ ] Demo video, 2 minutes, as a backup if live capture fails in the hall.

**Done when:** the report PDF, slides and demo video are ready, and both members have rehearsed.

---

## 5. Suggested calendar

Adjust to your submission date. Weeks start on Monday.

| Week of | Focus |
| --- | --- |
| 21 Dec | Phase 0, start Phase 1 downloads, Phase 3 code, first custom captures |
| 28 Dec | Phase 1–2 finish (data audit), Phase 6 continues |
| 4 Jan | Phase 4 training (Kaggle/Colab), Phase 6 continues |
| 11 Jan | Phase 5 evaluation and ablations, Phase 6 finish |
| 18 Jan | Phase 7 generalisation, Phase 8 dashboard live test |
| 25 Jan | Phase 9 website, Phase 10 report draft |
| 1 Feb | Report final, slides, demo rehearsal |

---

## 6. Demo script (5 minutes)

1. Show the website hero: the idea in one sentence (30 s).
2. Start `ciphersight serve`, open the dashboard and start capture on `wlan0` (30 s).
3. Play YouTube: the Streaming flows appear (60 s).
4. Start a WhatsApp call: VoIP appears next to it (60 s).
5. Turn the VPN on: flows go hollow (VPN detected), and categories are still predicted (60 s).
6. Click a row to show the class probabilities, and point out that no payload, IP or port is stored (30 s).
7. Fallback: if the network misbehaves, use replay mode with the prepared capture files.

---

## 7. Risks and mitigations

| Risk | Likelihood | Impact | Mitigation |
| --- | --- | --- | --- |
| Project drive fills up | High | Blocks preprocessing | Raw captures on the home drive (Phase 0) |
| Class imbalance (VoIP/audio dominate) | Certain | Weak chat/email | `--max-flows-per-file`, cap per class, class weights; report macro F1 |
| Few email/chat sessions | High | Empty test cells | More custom Gmail/chat sessions; report the per-class support |
| a/b or A/B pairs leak across the split | Medium | Inflated scores | `session_of()` check in Phase 1 |
| Background traffic carries wrong labels | Medium | Noisy training | Audit in Phase 2; report it as a limitation |
| VPN head learns little | Medium | Weak VPN detection | `--vpn-weight`, check VPN balance per split |
| Live capture fails on demo day | Medium | Demo breaks | Replay fallback + recorded video |
| Colab/Kaggle session limits | Medium | Lost training | Small data; checkpoint every epoch; runs are short |
| Rust/Python features drift | Low | Wrong live predictions | `cargo test` parity check after every export |

---

## 8. Definition of done

- [ ] All six categories, VPN and non-VPN, trained and evaluated on ISCX with a session-level split
- [ ] Main table with mean ± std over 3 seeds; confusion matrices; robustness curve
- [ ] Ablations: features and sequence length
- [ ] Custom dataset: zero-shot and fine-tuned results
- [ ] Rust dashboard live-tested with the real model; parity tests pass
- [ ] Website showing real results
- [ ] Report, slides, demo video; references verified
