# NOMAD Copilot

**Adaptive anomaly detection for IoT network traffic, with an LLM alert-triage assistant (in progress).**

This project builds on my master's thesis, *Adaptive NOMAD: Self-Supervised Anomaly
Detection in Streaming Data* (M.Sc. Data Science, FAU Erlangen-Nürnberg, written at
Fraunhofer ISST, 2026).

| Part | What it does | Status |
|---|---|---|
| **1. Adaptive NOMAD detector** | Finds attacks in a stream of IoT network traffic and adapts when normal traffic changes | ✅ done (code, tests, results on real data) |
| **2. LLM triage assistant** | A local LLM (Ollama) explains each alert, finds similar past alerts (RAG) and writes a short incident report | 🚧 planned |

Security teams get far more alerts than they can check, and most of them are false
alarms. Part 1 tries to keep false alarms low while the network changes. Part 2 will
help a person decide quickly which of the remaining alerts matter.

---

## Part 1: Adaptive NOMAD

### Idea in short

* Normal traffic forms dense groups in feature space. A row that is far from its
  nearest normal neighbours is suspicious (NOMAD, Mozaffari et al. 2023).
* An **autoencoder** compresses the 115 N-BaIoT features to 32. **FAISS** finds the
  nearest neighbours fast.
* The evidence of each row is smoothed over time. An alarm starts when the smoothed
  score crosses a threshold.
* **Three models:**
  * **NOMAD** learns from normal traffic only.
  * **NOMADs** also keeps a small bank of known attacks.
  * **NOMADo** combines the two.
* **Adaptive parts:**
  * **ADWIN** drift detection updates the threshold.
  * **Incremental learning** moves the normal reference level.
  * A **sliding window buffer** adds recent normal traffic to the FAISS index.

### What is different from my thesis code

When I reviewed my thesis notebook later, I found that the evaluation was too
optimistic. For example, test labels were used to choose the rows the model learned
from, and the NOMADs attack bank was taken from the test set. This repository fixes
all of that. Every change is listed in [CHANGES.md](CHANGES.md).

The most important rules now are:

1. **No test labels inside the model.** Detectors only receive feature rows (`run(X)`).
   Labels are used only for scoring the results at the end. There is a test for this.
2. **Separate data for every job:**
   * Benign rows of each known device are split in recorded order: 70% train, 10% calibration, 20% test.
   * Attack-bank rows never appear in the test stream. There is a test for this too.
3. **A realistic stream with real drift:**
   * The stream is mostly normal traffic with short attack episodes (about 15% attack rows).
   * The normal model knows devices 1 to 5 only. Devices 6 to 9 join in the middle of the stream, like new devices on a network.
4. **A real ablation study.** Each adaptive part is switched on step by step, on the same
   stream: `static`, `+threshold`, `+incremental`, `full` (+buffer).
5. **Honest metrics:**
   * an always-alarm baseline, F1, PR-AUC and ROC-AUC
   * false alarm rate before and after the drift, on the new devices, and for the worst device
   * share of attack episodes detected and detection delay
   * mean ± std over 3 seeds (seeds 1 to 3; seed 0 was only used while developing the code)

### Results

Real N-BaIoT data. The numbers are the mean ± std over 3 seeds (1, 2, 3). Every
stream has about 174,000 rows, about 15.5% attack rows in 20 attack episodes, and
devices 6 to 9 join after about 38,000 rows. Seed 0 was used only while developing
the code. The full table for every variant is in [docs/results_summary.md](docs/results_summary.md).

| Model | Labelled attacks needed | F1 | Recall | False alarm rate | FAR on new devices | Attack episodes found | Delay (rows) |
|---|---|---|---|---|---|---|---|
| Always alarm (baseline) | no | 0.269 | 1.000 | 100% | 100% | 100% | 0 |
| NOMAD static | no | 0.81 ± 0.05 | 0.77 ± 0.09 | 2.00% ± 0.25 | 3.39% ± 0.43 | 83% ± 6 | 34 ± 20 |
| NOMAD + ADWIN threshold | no | 0.68 ± 0.03 | 0.53 ± 0.04 | 0.47% ± 0.37 | 0.83% ± 0.68 | 62% ± 2 | 52 ± 27 |
| NOMAD + incremental L_K only | no | 0.76 ± 0.04 | 0.64 ± 0.04 | 0.58% ± 0.29 | 0.99% ± 0.54 | 68% ± 2 | 12 ± 10 |
| NOMAD full (threshold + L_K + buffer) | no | 0.75 ± 0.09 | 0.67 ± 0.15 | 1.74% ± 0.34 | 2.75% ± 0.38 | 73% ± 12 | 4 ± 2 |
| **NOMADs static** | yes (10,000 rows) | **0.92 ± 0.06** | **0.88 ± 0.10** | **0.35% ± 0.13** | **0.54% ± 0.25** | **87% ± 10** | **1.1 ± 0.1** |
| NOMADo full + cross-teaching | yes (10,000 rows) | 0.92 ± 0.06 | 0.88 ± 0.10 | 0.35% ± 0.13 | 0.53% ± 0.25 | 87% ± 10 | 1.1 ± 0.1 |

![Ablation study](docs/figures/ablation.png)

**What the results show**

1. **NOMADs is the best model.** It finds attacks about 1 row after they start, with
   0.35% false alarms. It stays stable when new devices join without any adaptation:
   all its adaptive variants give the same numbers. The price is that it needs a bank
   of labelled attack rows.
2. **New devices are a real problem for NOMAD**, which learns from normal traffic only.
   Its false alarm rate on the new devices is 3.4%, up to 5.4% on the worst device.
3. **Adaptation is a trade-off, not a free win.** The ADWIN threshold and the
   incremental L_K cut false alarms by 3 to 4 times. But they also lower recall
   (0.77 to 0.53 to 0.64), so F1 goes down. The reason is that one global threshold
   and one global L_K are raised for all devices to accept the new devices, and this
   hides weaker attacks (for example `mirai.scan` and `gafgyt.scan`) on the other
   devices. On the development seed this cost did not appear, which shows why
   several seeds matter.
4. **The sliding window buffer had no clear effect** (`only_buffer` ≈ static), and
   **NOMADo gave the same result as NOMADs**: on this data the fusion adds nothing.
5. **Blind spot: gafgyt UDP and TCP floods.** Every model misses most of them. In
   these floods, almost every packet looks like the first packet of a new connection
   (count 1, 60 bytes, variance 0), and normal traffic has the same kind of packets.
   One packet alone looks normal. Only the *rate* shows the attack, and a detector
   that scores each row alone cannot see the rate.
6. **A suspicious stretch of "benign" data.** About 600 benign rows of device 8 look
   like attack traffic to every model. In seed 1 they cause 78% of all NOMADs false
   alarms. They may be mislabelled in the dataset, but I could not verify this.

![False alarm rate over time](docs/figures/far_over_time.png)

**Compared with my thesis:** the thesis reported F1 0.99 and 0.58% false alarms for
NOMADo. After removing the label leakage and testing on a harder, more realistic
stream, the honest result is F1 0.92 and 0.35% false alarms for the models that use
an attack bank.

**Next ideas:**
* a reference level and threshold **per device** instead of one global value
* **rate features** (how many "new connection" packets arrive per second) to catch floods

### Run it

```bash
# 1) environment (Python 3.10 to 3.12)
pip install -r requirements.txt

# 2) data: see data/README.md (the official UCI download works as it is)

# 3) first check: seed 0 and a smaller stream (about 20 minutes)
python scripts/run_experiment.py --quick

# 4) full experiment: seeds 1, 2, 3
python scripts/run_experiment.py

# 5) figures
python scripts/plot_results.py --results results

# 6) tests (they make small fake data, no download needed)
pytest -q tests
```

All settings are in [`configs/default.yaml`](configs/default.yaml).

### Repository structure

```
nomad-copilot/
├── configs/default.yaml        all settings in one place
├── data/README.md              how to get N-BaIoT (data itself is not in git)
├── src/nomad_copilot/
│   ├── data.py                 find and read the N-BaIoT CSV files
│   ├── stream.py               train / calibration / test splits and the test stream
│   ├── features.py             signed log, RobustScaler, autoencoder (or PCA)
│   ├── scorers.py              NOMAD and NOMADs scores with FAISS (IVF-Flat, HNSW)
│   ├── adwin.py                ADWIN drift detector
│   ├── detector.py             online detectors and the NOMADo fusion
│   ├── calibrate.py            threshold calibration on the calibration split
│   ├── metrics.py              evaluation (the only place that uses labels)
│   └── experiment.py           all models, ablation study and seeds
├── scripts/
│   ├── run_experiment.py
│   ├── plot_results.py
│   └── make_fake_data.py       small fake files with the N-BaIoT shape, for tests
├── tests/                      pytest, including leakage checks
├── docs/                       final figures and the full results table
└── CHANGES.md                  every fix compared to the thesis code
```

### Limitations

* **Self-training has a trap.** A detector that raises alarms on all traffic of a new
  device never sees "safe" rows from it, so it cannot learn it as normal by itself. The
  `full+cross_teach` variant of NOMADo tries to solve this: NOMADs tells NOMAD which
  rows do not look like any known attack.
* **NOMADs and NOMADo use labelled attacks** in their attack bank, so they are
  semi-supervised. Only NOMAD learns from normal traffic alone.
* **N-BaIoT has no timestamps.** The stream keeps the row order inside each file, but
  the mix of devices and the attack episodes are built by this code.
* **One dataset only.** The results are for N-BaIoT and may be different on other networks.
* **Floods are missed.** Detectors that score each row alone miss gafgyt UDP and TCP
  floods (see the results above).

## Part 2: LLM triage assistant (planned)

* **Local model with Ollama.** No API costs, and the data stays on the machine.
* **RAG with FAISS.** Finds similar past alerts and short descriptions of the known
  attack types (Mirai and BASHLITE).
* **LLM agent.** Explains each alert in plain words, gives a risk level and writes a
  short incident report.
* **Evaluation.** Checks how often the triage is correct, using the labelled alerts
  from Part 1.

## References

* M. Mozaffari, K. Doshi, Y. Yilmaz. *Self-Supervised Learning for Online Anomaly
  Detection in High-Dimensional Data Streams.* Electronics 12(9), 2023.
* Y. Meidan et al. *N-BaIoT: Network-based Detection of IoT Botnet Attacks Using Deep
  Autoencoders.* IEEE Pervasive Computing 17(3), 2018. Dataset: UCI Machine Learning
  Repository, CC BY 4.0.
* A. Bifet, R. Gavaldà. *Learning from Time-Changing Data with Adaptive Windowing.* SDM 2007.
* J. Johnson, M. Douze, H. Jégou. *Billion-Scale Similarity Search with GPUs.* IEEE
  Transactions on Big Data, 2019 (FAISS).

## Author

Kenil Savani · [LinkedIn](https://www.linkedin.com/in/kenil-savani-1b363a17a) · [GitHub](https://github.com/kenil0savani)
