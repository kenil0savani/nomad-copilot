# NOMAD Copilot

**Adaptive anomaly detection for IoT network traffic, with a local LLM alert-triage assistant.**

This project builds on my master's thesis, *Adaptive NOMAD: Self-Supervised Anomaly
Detection in Streaming Data* (M.Sc. Data Science, FAU Erlangen-Nürnberg, written at
Fraunhofer ISST, 2026).

| Part | What it does | Status |
|---|---|---|
| **1. Adaptive NOMAD detector** | Finds attacks in a stream of IoT network traffic and adapts when normal traffic changes | ✅ done (code, tests, results on real data) |
| **2. LLM triage assistant** | A local LLM (Ollama) reads each alert with retrieved notes (RAG), says if it is a real attack, gives a risk level and next steps, and is scored against the labels | ✅ done (code, tests, results on real alerts) |

Security teams get far more alerts than they can check, and most of them are false
alarms. Part 1 tries to keep false alarms low while the network changes. Part 2 helps
a person decide quickly which of the remaining alerts matter.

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
│   ├── experiment.py           all models, ablation study and seeds
│   └── copilot/                Part 2
│       ├── alerts.py           alarms -> label-free alerts with traffic evidence
│       ├── rag.py              knowledge notes, embeddings, FAISS search
│       ├── llm.py              Ollama chat (JSON schema output) and embeddings
│       ├── triage.py           prompt, answer parsing, rule baseline
│       └── evaluate.py         scores against the labels, incident report
├── knowledge/                  short notes the assistant can retrieve (own words)
├── scripts/
│   ├── run_experiment.py
│   ├── plot_results.py
│   ├── run_copilot.py          Part 2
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

## Part 2: LLM triage assistant

### Idea in short

The detector from Part 1 (`NOMAD|static`, about 2% false alarms) raises 85 alerts on
the seed 1 test stream. Only 22 of them are real attacks. An analyst would spend most of
the day on false alarms. The assistant reads each alert and answers four questions. Is
it a real attack? Which attack type? How risky is it? What should I do next?

```
detector alarms ──> alert builder ──> retriever (RAG) ──> local LLM ──> JSON answer ──> evaluation
                    label-free facts   nomic-embed-text     qwen3.5:2b    verdict, type,    vs. labels,
                    vs. device's own   + FAISS over the     via Ollama,   risk, reasons,    rule baseline,
                    recent traffic     knowledge notes      thinking off  next steps        LLM without RAG
```

* **Alert builder.** Groups the alarmed rows of each device into alerts. Each alert gets
  facts a real system knows: how long the alarm lasted, how far the score went above the
  threshold, whether a second detector agreed, whether the device is new, and how packet
  rates, sizes and time gaps changed compared with the same device's recent normal traffic
  (only earlier, non-alarmed rows). The true labels go to a separate file.
* **RAG.** Short notes in [`knowledge/`](knowledge) (Mirai, BASHLITE, attack signatures,
  common false alarms, response steps) are split into sections, embedded with
  `nomic-embed-text` and searched with FAISS. The 3 best notes go into the prompt.
* **Local LLM.** `qwen3.5:2b` runs on a normal laptop CPU through Ollama. The answer must
  follow a JSON schema (structured output), and thinking is turned off, which makes each
  answer about 10 times faster.
* **Honest evaluation.** Three triage modes are scored on the same alerts and compared with
  "trust every alarm".
  * `rules` uses fixed rules on the same facts, without an LLM.
  * `llm_only` is the LLM without notes.
  * `llm_rag` is the LLM with the retrieved notes.

  The metrics are verdict accuracy, attacks caught, real attacks wrongly dismissed,
  false alarms dismissed, attack-type accuracy, risk ranking (ROC AUC), valid JSON,
  valid note citations and seconds per alert.

### How to run

```powershell
ollama pull qwen3.5:2b
ollama pull nomic-embed-text
python scripts/run_copilot.py --max-alerts 0      # the 3 check alerts only (not scored)
python scripts/run_copilot.py                     # 40 scored alerts, about 2 hours on a laptop CPU
```

The script rebuilds the test stream of Part 1 once (same config and seed), then writes
everything to `results/final/copilot/`. That folder holds the alerts and truth (kept
apart), one `triage_<mode>.jsonl` per mode, `evaluation.md` and `incident_report.md`.
You can stop it with Ctrl+C and run the same command again to continue.

### Results

40 scored alerts from seed 1 (12 real attacks, 28 false alarms), `qwen3.5:2b` on a laptop
CPU (8 GB RAM, no GPU). The 3 check alerts used while building the prompts are not
included. Full table: [`docs/copilot_evaluation.md`](docs/copilot_evaluation.md).

| Triage | Verdict correct | Real attacks caught | Real attacks dismissed | False alarms dismissed | Unsure | Time per alert |
|---|---|---|---|---|---|---|
| Trust every alarm | 30% | 12 of 12 | 0 | 0 of 28 | 0% | - |
| Rules, no LLM | 70% | 9 of 12 | 0 | 19 of 28 | 30% | 0 s |
| LLM without notes | 62% | 9 of 12 | 3 | 16 of 28 | 0% | 74 s |
| **LLM + RAG notes** | **88%** | 7 of 12 | 5 | **28 of 28** | 0% | 96 s |

All LLM answers were valid JSON, and every RAG answer cited a note that was really in its prompt.

**What I learned**

* **RAG changed the answers a lot.** With the notes, the model dismissed all 28 false alarms
  instead of 16, and the share of correct verdicts rose from 62% to 88%. Most of this came
  from the notes on new devices and weak alarms.
* **But it dismissed 5 real attacks, and 2 of them were big floods.** Both floods were on new
  devices, with packet counts more than 1,000 times higher than normal and full agreement
  from the second detector. The model copied the wording of the "new device" note
  ("consistent with its own recent history") even though the facts said the opposite. A
  small model can trust a retrieved note more than the numbers in front of it.
* **Weak scans are missed by every mode.** The 3 gafgyt scans had scores only 1.1 to 1.2
  times the threshold, and the traffic hardly changed. This is a limit of the detector,
  not of the triage.
* **The simple rules were the safest.** They dismissed no real attack, but they left 30% of
  the alerts as "unsure".
* **The attack type is not reliable.** Only 1 of 12 types was right in every mode. Telling a
  SYN flood from a UDP flood or junk traffic needs more than these 10 statistics.

**Conclusion.** The assistant is useful for sorting alerts and explaining them in plain
words, but it should not close alerts on its own yet. The next step is a safety rule that
never dismisses an alert with an extreme rise in packet counts that both detectors agree on.
That rule was found by looking at these results, so it has to be tested on new alerts (another
seed) before it can be reported.

### Testing the fix on new alerts (seed 2)

The safety rule is fixed in the code before the test, see
[`docs/safety_rule_plan.md`](docs/safety_rule_plan.md). It never dismisses an alert with a
rise in packet counts of 100 times or more that both detectors agree on.

On seed 1, where the rule was designed, it raises "LLM + RAG notes" from 88% to 92% correct
verdicts (9 of 12 attacks caught, still 28 of 28 false alarms dismissed). This number is not
a fair test, because the rule was made by looking at these alerts.

_Seed 2 results (new alerts): coming soon._

```powershell
python scripts/run_experiment.py --seeds 2 --save-arrays-seed 2 --out-dir results/seed2   # ~30 min
python scripts/run_copilot.py --results-dir results/seed2 --dev-alerts 0                  # ~2 hours
```

### Limitations of Part 2

* A 2B model on a CPU is slow (about 1.5 minutes per alert) and makes mistakes. The JSON
  schema, fixed answer options and the evaluation keep this visible.
* 40 alerts is a small test, so a difference of one or two alerts changes the numbers a lot.
* The knowledge notes are short and general. They were changed once after the 3 check
  alerts (see CHANGES.md), never after the scored alerts.
* Alerts that mix attack rows and normal rows are labelled by the majority of their rows.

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
