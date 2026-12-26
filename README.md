# NOMAD Copilot

Streaming anomaly detection for IoT network traffic, rebuilt from my master's thesis, plus a
small local LLM that helps to sort the alerts it raises.

Thesis: *Adaptive NOMAD: Self-Supervised Anomaly Detection in Streaming Data*, M.Sc. Data
Science at FAU Erlangen-Nürnberg, done at Fraunhofer ISST in 2026.

If you only have a minute, these are the main numbers. The best detector (NOMADs) reaches
F1 0.92 with 0.35% false alarms on real N-BaIoT data, averaged over 3 seeds. On 40 alerts it
had never seen before, the LLM triage with RAG and one safety rule gave the correct verdict
95% of the time and cleared 34 of the 35 false alarms. Everything runs on my laptop (8 GB RAM,
no GPU) through Ollama, so there is no API cost.

## Why I built this

Once my thesis was submitted I opened the notebook again, and to be frank I was not happy
with the evaluation. Some test labels had leaked into training and the attack bank also came
from the test set, so the F1 of 0.99 that I reported was too good to be true. I wanted to see
the real number, so I rewrote everything as a proper project with tests. Around the same time
I was reading a lot about RAG and local LLMs and wanted to try them on real data, and the
alerts from my own detector were the obvious thing to use.

## Part 1: Adaptive NOMAD

### How it works

NOMAD (Mozaffari et al. 2023) scores each traffic row by how far it is from its k nearest
normal neighbours, compared with how far normal rows usually are from theirs. I first
compress the 115 N-BaIoT features to 32 with an autoencoder and use FAISS for the neighbour
search, otherwise it is too slow on a laptop. Scores are smoothed over time and an alarm
starts once the smoothed score goes above the threshold.

I compare three versions. NOMAD learns only from normal traffic, NOMADs also keeps a bank of
10,000 known attack rows, and NOMADo fuses the two. On top of this there are adaptive parts
that can be switched on one by one, namely ADWIN drift detection for the threshold,
incremental updates of the normal reference level (L_K), and a sliding window buffer that
keeps adding recent normal traffic to the FAISS index.

### What I changed from the thesis code

Most of the fixes are about keeping labels and test data away from the model, and the full
list is in [CHANGES.md](CHANGES.md). Detectors now get only feature rows (`run(X)`) and the
labels are used at the very end for scoring, with a pytest that checks this. For every known
device I split the benign rows in recorded order into 70% train, 10% calibration and 20%
test, and the attack bank rows never show up in the test stream (also tested).

The test stream in the thesis was also too easy. Now it is mostly normal traffic with short
attack episodes, around 15% attack rows, and the model is trained only on devices 1 to 5.
Devices 6 to 9 come in halfway through the stream, the way new devices would join a real
network. I report the mean ± std over seeds 1 to 3, because seed 0 was only used while I was
writing the code.

### Results

Each test stream has around 174,000 rows with 20 attack episodes (about 15.5% attack rows),
and the new devices join after roughly 38,000 rows. The table for every variant is in
[docs/results_summary.md](docs/results_summary.md).

| Model | Labelled attacks needed | F1 | Recall | False alarm rate | FAR on new devices | Attack episodes found | Delay (rows) |
|---|---|---|---|---|---|---|---|
| Always alarm (baseline) | no | 0.269 | 1.000 | 100% | 100% | 100% | 0 |
| NOMAD static | no | 0.81 ± 0.05 | 0.77 ± 0.09 | 2.00% ± 0.25 | 3.39% ± 0.43 | 83% ± 6 | 34 ± 20 |
| NOMAD + ADWIN threshold | no | 0.68 ± 0.03 | 0.53 ± 0.04 | 0.47% ± 0.37 | 0.83% ± 0.68 | 62% ± 2 | 52 ± 27 |
| NOMAD + incremental L_K only | no | 0.76 ± 0.04 | 0.64 ± 0.04 | 0.58% ± 0.29 | 0.99% ± 0.54 | 68% ± 2 | 12 ± 10 |
| NOMAD full (threshold + L_K + buffer) | no | 0.75 ± 0.09 | 0.67 ± 0.15 | 1.74% ± 0.34 | 2.75% ± 0.38 | 73% ± 12 | 4 ± 2 |
| NOMADs static | yes (10,000 rows) | 0.92 ± 0.06 | 0.88 ± 0.10 | 0.35% ± 0.13 | 0.54% ± 0.25 | 87% ± 10 | 1.1 ± 0.1 |
| NOMADo full + cross-teaching | yes (10,000 rows) | 0.92 ± 0.06 | 0.88 ± 0.10 | 0.35% ± 0.13 | 0.53% ± 0.25 | 87% ± 10 | 1.1 ± 0.1 |

![Ablation study](docs/figures/ablation.png)

NOMADs is clearly the best here. It usually catches an attack within about one row and keeps
false alarms at 0.35%, and the new devices hardly affect it, which is why all its adaptive
variants come out the same. The downside is that it needs labelled attacks.

NOMAD, which knows only normal traffic, struggles once the new devices come in, with 3.4%
false alarms on them and 5.4% on the worst device. Adaptation does bring false alarms down by
3 to 4 times, but recall also falls (from 0.77 to 0.53 with ADWIN and 0.64 with incremental
L_K), so F1 goes down. My explanation is that one global threshold gets pushed up for all
devices to make room for the new ones, and then weaker attacks like `mirai.scan` and
`gafgyt.scan` on the old devices slip under it. I did not see this at all on seed 0 and only
noticed it after running more seeds. The buffer did almost nothing (`only_buffer` is about the
same as static), and on this data NOMADo gives the same numbers as NOMADs.

Two things in the data surprised me. All models miss most of the gafgyt UDP and TCP floods,
because nearly every flood packet looks like the first packet of a new connection (count 1,
60 bytes, variance 0) and normal traffic also has plenty of those. The attack is visible only
in the packet rate, and a detector that scores one row at a time cannot see a rate. Also,
about 600 "benign" rows of device 8 look like attacks to every model, and in seed 1 they make
up 78% of all NOMADs false alarms. I suspect they are mislabelled in the dataset, but I had no
way to confirm it.

![False alarm rate over time](docs/figures/far_over_time.png)

In the thesis I had reported F1 0.99 and 0.58% false alarms for NOMADo. With the leakage
removed and the harder stream, the models with an attack bank get F1 0.92 and 0.35% false
alarms. If I take this further, I would try a threshold per device instead of a global one,
and add rate features (new connection packets per second) for the floods.

### Running it

```bash
# environment (Python 3.10 to 3.13)
pip install -r requirements.txt

# data: see data/README.md, the official UCI download works as it is

# quick check with seed 0 and a smaller stream, around 20 minutes
python scripts/run_experiment.py --quick

# full experiment with seeds 1, 2 and 3
python scripts/run_experiment.py

# figures
python scripts/plot_results.py --results results

# tests, they make small fake data so no download is needed
pytest -q tests
```

All settings are in [`configs/default.yaml`](configs/default.yaml). The code is in
`src/nomad_copilot/`, where `stream.py` builds the splits and the test stream, `scorers.py` and
`detector.py` have NOMAD, NOMADs and the fusion, and `metrics.py` is the only file that reads
labels. Part 2 is in `src/nomad_copilot/copilot/`. You will find the run scripts in `scripts/`,
my notes for the LLM in `knowledge/`, the tests in `tests/`, and the result tables and figures
in `docs/`.

### Limitations

Cross-teaching in NOMADo came from a real problem I ran into. If a detector raises an alarm
on every row of a new device, it never gets a "safe" row from that device, so it can never
learn that device as normal. Cross-teaching lets NOMADs tell NOMAD which rows do not look like
any known attack, but on this data NOMADo still ends up equal to NOMADs.

Please also keep in mind that NOMADs and NOMADo are semi-supervised because of the attack
bank. N-BaIoT has no timestamps either, so I keep the row order inside each file, but the
mixing of devices and the attack episodes come from my code. And I have tested on this one
dataset only.

## Part 2: LLM triage assistant

### Why

With `NOMAD|static` (about 2% false alarms) the seed 1 stream gives 85 alerts, and only 22 of
them are real attacks. Going through all of them by hand would mostly be wasted time, so I
wanted an assistant that reads an alert, says whether it looks real, guesses the attack type,
gives a risk level and suggests what to do next.

### How I built it

First I group the alarmed rows of each device into alerts. For each alert I use only what a
real system would know, like how long it lasted, how far above the threshold the score went,
whether the second detector (NOMADs) also alarmed, whether the device is new, and how packet
counts, sizes and time gaps compare with the same device's earlier normal traffic. The labels
go into a separate file that the model never sees.

For the RAG part I wrote short notes on Mirai, BASHLITE, how each attack type shows up in these
features and the usual reasons for false alarms (they are in [`knowledge/`](knowledge)). I embed
them with `nomic-embed-text`, search them with FAISS and put the top 3 into the prompt. The
model is `qwen3.5:2b` through Ollama, and it has to reply in a fixed JSON schema. I switched
thinking off, because with thinking on one answer was taking more than 4 minutes on my laptop.

To check whether the LLM and the notes really add anything, I run three modes on the same
alerts and compare them with simply trusting every alarm. One uses fixed rules on the same
facts with no LLM, one is the LLM without notes, and one is the LLM with notes.

### Running it

```powershell
ollama pull qwen3.5:2b
ollama pull nomic-embed-text
python scripts/run_copilot.py --max-alerts 0      # only the 3 check alerts, not scored
python scripts/run_copilot.py                     # 40 scored alerts, around 2 hours on a laptop CPU

# new alerts from seed 2
python scripts/run_experiment.py --seeds 2 --save-arrays-seed 2 --out-dir results/seed2
python scripts/run_copilot.py --results-dir results/seed2 --dev-alerts 0
```

On the first run it rebuilds the Part 1 stream, which takes a few minutes, and then everything
goes into `results/<run>/copilot/`. If you stop it with Ctrl+C, running the same command again
continues from where it stopped.

### Results on seed 1

I scored 40 alerts, 12 real attacks and 28 false alarms. I had used the first 3 alerts to check
the prompts, so they are left out. The full table is in
[`docs/copilot_evaluation.md`](docs/copilot_evaluation.md).

| Triage | Verdict correct | Real attacks caught | Real attacks dismissed | False alarms dismissed | Unsure | Time per alert |
|---|---|---|---|---|---|---|
| Trust every alarm | 30% | 12 of 12 | 0 | 0 of 28 | 0% | - |
| Rules, no LLM | 70% | 9 of 12 | 0 | 19 of 28 | 30% | 0 s |
| LLM without notes | 62% | 9 of 12 | 3 | 16 of 28 | 0% | 74 s |
| LLM + RAG notes | 88% | 7 of 12 | 5 | 28 of 28 | 0% | 96 s |

All LLM answers came back as valid JSON, and every RAG answer cited a note that was actually in
its prompt.

The notes helped a lot with false alarms, and the model cleared all 28 of them against 16
without notes. The trouble was on the other side. It also dismissed 5 real attacks, and two of
these were big floods on new devices, with packet counts more than 1,000 times the normal level
and the second detector alarming on every row. The model still called them false alarms, and it
even repeated a phrase from my "new device" note ("consistent with its own recent history")
while the numbers just above it said the opposite. I was really not expecting one retrieved note
to win over numbers that clear.

The other 3 misses were weak gafgyt scans with scores of only 1.1 to 1.2 times the threshold and
almost no change in traffic. Every mode missed those, so I see that as a detector problem. The
rules never dismissed a real attack, but 30% of the time they just said "unsure". The attack type
was right only once out of 12, so I would not use that field yet.

### Testing a fix on seed 2

After seed 1 I added a safety rule. If packet counts went up 100 times or more and the second
detector alarmed on at least 90% of the rows, the alert cannot be dismissed. I wrote the rule and
a small plan ([`docs/safety_rule_plan.md`](docs/safety_rule_plan.md)) before running seed 2 and did
not touch either of them afterwards. On seed 1 the rule would take LLM + RAG from 88% to 92%, but I
made the rule from those alerts, so I am not counting that.

Seed 2 gave 40 new alerts, only 5 of them real attacks and 35 false alarms. The full table is in
[`docs/copilot_evaluation_seed2.md`](docs/copilot_evaluation_seed2.md).

| Triage | Verdict correct | Real attacks caught | Real attacks dismissed | False alarms dismissed |
|---|---|---|---|---|
| Trust every alarm | 12% | 5 of 5 | 0 | 0 of 35 |
| Rules, no LLM | 80% | 4 of 5 | 0 | 28 of 35 |
| LLM without notes | 75% | 4 of 5 | 1 | 26 of 35 |
| LLM + RAG notes | 90% | 2 of 5 | 3 | 34 of 35 |
| LLM + RAG notes + safety rule | 95% | 4 of 5 | 1 | 34 of 35 |

Without the rule the same thing happened again, and the model dismissed two big floods on new
devices, a Mirai SYN flood and a Mirai ACK flood with 300 to 3,700 times the normal packet count.
With the rule both of them were caught, and no false alarm was wrongly turned into an attack. The
one attack still missed is again a weak gafgyt scan.

Seed 2 had just 5 real attacks, so one alert changes the "caught" number by 20 points and I would
not read too much into the exact values. From what I have seen on both seeds, the assistant is good
at clearing false alarms and at explaining alerts in simple words, but I would not let it close
alerts by itself without a rule like this one.

### Limitations of Part 2

The 2B model is slow on a CPU, around 1.5 minutes per alert, and it still makes mistakes. Forty
alerts per seed is also not a big test, and the attack type is mostly wrong (0 to 40% correct,
depending on the mode and the seed). I changed the notes once, after the 3 check alerts, and never
after looking at the scored ones. One more small detail is that an alert with both attack rows and
normal rows gets the label of whichever kind of row is more.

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
