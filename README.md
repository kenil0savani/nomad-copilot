# NOMAD Copilot

Anomaly detection for IoT network traffic that adapts when new devices join, plus a small
local LLM that helps sort the alerts.

This started as my master's thesis, *Adaptive NOMAD: Self-Supervised Anomaly Detection in
Streaming Data* (M.Sc. Data Science, FAU Erlangen-Nürnberg, written at Fraunhofer ISST, 2026).

**Main results**

* Detector: F1 0.92 with 0.35% false alarms (NOMADs, mean of 3 seeds, real N-BaIoT data).
* Alert triage: 95% correct verdicts on 40 unseen alerts, with 34 of 35 false alarms
  dismissed (qwen3.5:2b on a laptop CPU, with RAG and one safety rule).

## Why I built this

After I finished my thesis, I went back to the code and found that the evaluation was too
optimistic. Some test labels leaked into training, so the F1 of 0.99 in the thesis was not
the real number. I wanted to know how good the method really is, so I rebuilt it as a clean
project. After that I wanted to try something new. Could a small LLM running on my own
laptop help an analyst with all these alerts, without any API costs?

The project has two parts.

1. **Adaptive NOMAD** finds attacks in a stream of IoT traffic and tries to keep false alarms
   low when new devices join the network.
2. **The triage assistant** reads each alert, looks up short notes (RAG), says if it thinks
   the alert is real, and gives a risk level and next steps. Every answer is checked against
   the labels.

---

## Part 1: Adaptive NOMAD

### How it works

Normal traffic forms dense groups in feature space, so a row that is far from its nearest
normal neighbours is suspicious. This is the NOMAD idea (Mozaffari et al. 2023). An
autoencoder compresses the 115 N-BaIoT features to 32, and FAISS finds the nearest
neighbours quickly. The score of each row is smoothed over time, and an alarm starts when it
crosses a threshold.

There are three models.

* **NOMAD** learns from normal traffic only.
* **NOMADs** also keeps a small bank of known attacks.
* **NOMADo** combines the two.

To deal with changing traffic, ADWIN drift detection updates the threshold, incremental
learning moves the normal reference level, and a sliding window buffer adds recent normal
traffic to the FAISS index.

### What changed compared with my thesis code

The two biggest problems were that test labels were used to choose the rows the model
learned from, and that the NOMADs attack bank came from the test set. Both are fixed now.
All the changes are listed in [CHANGES.md](CHANGES.md). The main rules in this version are
these.

1. Detectors only get feature rows (`run(X)`). Labels are only used for scoring at the end,
   and a test checks this.
2. Benign rows of each known device are split in recorded order into 70% train, 10%
   calibration and 20% test. Attack bank rows never appear in the test stream (also tested).
3. The test stream is mostly normal traffic with short attack episodes (about 15% attack
   rows). The model only knows devices 1 to 5. Devices 6 to 9 join in the middle of the
   stream, like new devices on a real network.
4. An ablation study switches on each adaptive part step by step, on the same stream.
5. Results are the mean ± std over seeds 1 to 3. Seed 0 was only used while writing the code.

### Results

Every stream has about 174,000 rows, about 15.5% attack rows in 20 episodes, and the new
devices join after about 38,000 rows. The full table for every variant is in
[docs/results_summary.md](docs/results_summary.md).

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

What I see in these numbers:

1. NOMADs is the best model. It usually finds an attack about one row after it starts, with
   0.35% false alarms, and it stays stable when the new devices join. Its adaptive variants
   all give the same numbers. The catch is that it needs labelled attack rows.
2. New devices hurt NOMAD, which only knows normal traffic. Its false alarm rate on the new
   devices is 3.4%, and 5.4% on the worst one.
3. Adaptation cuts false alarms by 3 to 4 times, but recall drops too (from 0.77 to 0.53 or
   0.64), so F1 goes down. One global threshold is raised for every device to accept the new
   ones, and that hides weaker attacks such as `mirai.scan` and `gafgyt.scan` on the other
   devices. I did not see this on the development seed, which is a good reason to use
   several seeds.
4. The sliding window buffer made almost no difference, and NOMADo gave the same result as
   NOMADs. On this data the fusion adds nothing.
5. Gafgyt UDP and TCP floods are missed by every model. In these floods almost every packet
   looks like the first packet of a new connection (count 1, 60 bytes, variance 0), and
   normal traffic has packets like that too. Only the rate gives the attack away, and a
   detector that scores one row at a time cannot see a rate.
6. About 600 benign rows of device 8 look like attack traffic to every model. In seed 1 they
   cause 78% of all NOMADs false alarms. They might be mislabelled in the dataset, but I
   could not check this.

![False alarm rate over time](docs/figures/far_over_time.png)

Compared with the thesis, which reported F1 0.99 and 0.58% false alarms for NOMADo, the
result after removing the leakage and testing on a harder stream is F1 0.92 and 0.35% false
alarms for the models with an attack bank.

Ideas for later are a threshold and reference level per device instead of one global value,
and rate features (new connection packets per second) to catch the floods.

### Run it

```bash
# 1) environment (Python 3.10 to 3.13)
pip install -r requirements.txt

# 2) data: see data/README.md (the official UCI download works as it is)

# 3) quick check with seed 0 and a smaller stream (about 20 minutes)
python scripts/run_experiment.py --quick

# 4) full experiment, seeds 1, 2 and 3
python scripts/run_experiment.py

# 5) figures
python scripts/plot_results.py --results results

# 6) tests (they create small fake data, no download needed)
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
│       ├── triage.py           prompt, answer parsing, rule baseline, safety rule
│       └── evaluate.py         scores against the labels, incident report
├── knowledge/                  short notes the assistant can retrieve
├── scripts/
│   ├── run_experiment.py
│   ├── plot_results.py
│   ├── run_copilot.py          Part 2
│   └── make_fake_data.py       small fake files with the N-BaIoT shape, for tests
├── tests/                      pytest, including leakage checks
├── docs/                       figures, full result tables, safety rule plan
└── CHANGES.md                  every fix compared to the thesis code
```

### Limitations

* Self-training has a trap. If a detector alarms on all traffic of a new device, it never
  sees "safe" rows from that device, so it cannot learn it as normal. The `full+cross_teach`
  variant of NOMADo tries to solve this by letting NOMADs tell NOMAD which rows do not look
  like any known attack.
* NOMADs and NOMADo need labelled attacks for their bank, so they are semi-supervised. Only
  NOMAD learns from normal traffic alone.
* N-BaIoT has no timestamps. The order inside each file is kept, but the mix of devices and
  the attack episodes are built by this code.
* All results are for one dataset and may be different on other networks.

## Part 2: LLM triage assistant

### The problem

On the seed 1 stream, `NOMAD|static` (about 2% false alarms) raises 85 alerts, and only 22
of them are real attacks. An analyst would spend most of the day on false alarms. So the
assistant looks at each alert and tries to answer four questions. Is it real? What kind of
attack is it? How risky is it? What should I do next?

```
detector alarms ──> alert builder ──> retriever (RAG) ──> local LLM ──> JSON answer ──> evaluation
                    label-free facts   nomic-embed-text     qwen3.5:2b    verdict, type,    vs. labels,
                    vs. device's own   + FAISS over the     via Ollama,   risk, reasons,    rule baseline,
                    recent traffic     knowledge notes      thinking off  next steps        LLM without RAG
```

### How it works

The alert builder groups the alarmed rows of each device into alerts. Each alert only gets
facts that a real system would have. These are how long the alarm lasted, how far the score
went above the threshold, whether a second detector agreed, whether the device is new, and
how packet rates, sizes and time gaps changed compared with the same device's earlier normal
traffic. The true labels are saved in a separate file that the model never sees.

For RAG, I wrote short notes in [`knowledge/`](knowledge) about Mirai, BASHLITE, what each
attack type looks like and common reasons for false alarms. They are embedded with
`nomic-embed-text` and searched with FAISS, and the 3 best matches go into the prompt.

The model is `qwen3.5:2b`, running through Ollama on my laptop (8 GB RAM, no GPU). It has to
answer in a fixed JSON format. I turned thinking off, because with thinking on one answer took
over 4 minutes.

To see whether the LLM and the notes actually help, three modes are scored on the same alerts
and compared with simply trusting every alarm. `rules` uses fixed rules on the same facts with
no LLM, `llm_only` is the model without notes, and `llm_rag` is the model with notes.

### How to run

```powershell
ollama pull qwen3.5:2b
ollama pull nomic-embed-text
python scripts/run_copilot.py --max-alerts 0      # only the 3 check alerts, not scored
python scripts/run_copilot.py                     # 40 scored alerts, about 2 hours on a laptop CPU

# test on new alerts from seed 2
python scripts/run_experiment.py --seeds 2 --save-arrays-seed 2 --out-dir results/seed2   # ~30 min
python scripts/run_copilot.py --results-dir results/seed2 --dev-alerts 0                  # ~2 hours
```

The script rebuilds the Part 1 test stream once and writes everything to
`results/<run>/copilot/`. You can stop it with Ctrl+C and start it again later, and it
continues where it stopped.

### Results on seed 1

40 scored alerts, with 12 real attacks and 28 false alarms. The first 3 alerts were used to
check the prompts and are not counted. Full table:
[`docs/copilot_evaluation.md`](docs/copilot_evaluation.md).

| Triage | Verdict correct | Real attacks caught | Real attacks dismissed | False alarms dismissed | Unsure | Time per alert |
|---|---|---|---|---|---|---|
| Trust every alarm | 30% | 12 of 12 | 0 | 0 of 28 | 0% | - |
| Rules, no LLM | 70% | 9 of 12 | 0 | 19 of 28 | 30% | 0 s |
| LLM without notes | 62% | 9 of 12 | 3 | 16 of 28 | 0% | 74 s |
| LLM + RAG notes | 88% | 7 of 12 | 5 | 28 of 28 | 0% | 96 s |

Every LLM answer was valid JSON, and every RAG answer cited a note that was really in its
prompt.

The notes made a big difference. With them, the model dismissed all 28 false alarms instead
of 16. Most of that came from the notes about new devices and weak alarms.

The bad part was that it also dismissed 5 real attacks. Two of them were big floods on new
devices, with more than 1,000 times the normal packet count, and the second detector agreed
on every row. The model still called them false alarms. It even repeated the wording of the
"new device" note ("consistent with its own recent history"), while the numbers in the same
prompt showed the opposite. I did not expect a retrieved note to win against such clear
numbers.

The other 3 missed attacks were weak gafgyt scans, with scores only 1.1 to 1.2 times the
threshold and almost no change in traffic. Every mode missed those, so that is a detector
problem. The simple rules never dismissed a real attack, but they left 30% of the alerts as
"unsure". The attack type was right only 1 time in 12, so I would not trust that part yet.

### Testing a fix on new alerts (seed 2)

After seed 1, I added one safety rule. An alert is never dismissed if packet counts rose
100 times or more and the second detector agreed on at least 90% of its rows. I wrote the
rule and a short plan ([`docs/safety_rule_plan.md`](docs/safety_rule_plan.md)) before running
seed 2, and I did not change them after seeing the seed 2 alerts. On seed 1 the rule
would give 92% instead of 88%, but that does not count, because I made the rule by looking at
those alerts.

Seed 2 has 40 new alerts, with 5 real attacks and 35 false alarms. Nothing was changed after
seeing them. Full table:
[`docs/copilot_evaluation_seed2.md`](docs/copilot_evaluation_seed2.md).

| Triage | Verdict correct | Real attacks caught | Real attacks dismissed | False alarms dismissed |
|---|---|---|---|---|
| Trust every alarm | 12% | 5 of 5 | 0 | 0 of 35 |
| Rules, no LLM | 80% | 4 of 5 | 0 | 28 of 35 |
| LLM without notes | 75% | 4 of 5 | 1 | 26 of 35 |
| LLM + RAG notes | 90% | 2 of 5 | 3 | 34 of 35 |
| **LLM + RAG notes + safety rule** | **95%** | **4 of 5** | 1 | **34 of 35** |

The same mistake came back. Without the rule, the model again dismissed two big floods on new
devices, a Mirai SYN flood and a Mirai ACK flood, with 300 to 3,700 times the normal packet
count. The rule caught exactly these two and did not turn any false alarm into an attack. The
one attack that is still missed is again a weak gafgyt scan.

Seed 2 only had 5 real attacks, so a single alert moves the "caught" number by 20 points.
Still, both seeds point the same way. The assistant is good at clearing false alarms and
explaining alerts in plain words, but I would not let it close alerts on its own without a
rule like this one.

### Limitations of Part 2

* A 2B model on a CPU is slow (about 1.5 minutes per alert), and it makes mistakes.
* 40 alerts per seed is a small test, and one or two alerts change the numbers a lot.
* The attack type is not reliable (0 to 40% correct, depending on the mode and the seed).
* The notes are short and general. I changed them once after the 3 check alerts (see
  CHANGES.md), and never after the scored alerts.
* An alert that mixes attack rows and normal rows gets the label of the majority of its rows.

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
