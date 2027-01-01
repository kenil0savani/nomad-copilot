# NOMAD Copilot

Streaming anomaly detection for IoT network traffic, rebuilt from my master's thesis, plus a
small local LLM that helps to sort the alerts it raises.

Thesis: *Adaptive NOMAD: Self-Supervised Anomaly Detection in Streaming Data*, M.Sc. Data
Science at FAU Erlangen-Nürnberg, done at Fraunhofer ISST in 2026.

My thesis is about self-supervised detection, where the model learns from normal traffic only and never
sees a labelled attack. In this setting, static NOMAD reaches F1 0.85 with 2.43% false alarms on real
N-BaIoT data, averaged over 3 seeds. With all adaptive parts and a small burst check added, it reaches
F1 0.95 with 1.71% false alarms and finds all 60 attack episodes.

For comparison there is also a semi-supervised version called NOMADs, which needs 10,000 labelled attack
rows. Together with the burst check it gets F1 0.987 with 0.39% false alarms, and it also finds all 60
episodes. Without the check it stays at F1 0.90, because it misses all gafgyt TCP and UDP floods. I built
the check for exactly these floods, so please read [its limits](#how-far-to-trust-the-burst-check) too.

The NOMAD paper uses different names, where learning from normal data only is called semi-supervised and
NOMADs is the supervised version. I follow the definitions in my thesis.

In Part 2 a local LLM with RAG reads the alerts. On 40 new alerts it gave the correct verdict 82% of the
time, which is the same as calling everything a false alarm, and it dismissed 5 of 7 real attacks. With
a safety rule it was 95%, but the rule alone, without any LLM, got 98%. So here the LLM is useful for
explaining an alert and not for deciding. The rule uses the alarms of NOMADs, so it also depends on
labelled attacks.

Everything runs on my laptop (8 GB RAM, no GPU) through Ollama, so there is no API cost.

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
starts once the smoothed score goes above the threshold. Every device has its own smoothed score
and alarm state, so an attack on one device cannot carry an alarm into the rows of another one.

A burst check runs next to the detector (the `+burst` variants). In a gafgyt TCP or UDP flood
every packet opens a new socket, so each row alone looks like the normal first packet of a
connection. The check looks at the last 50 rows of the same device and measures how many belong to a
socket with only one packet so far. In the normal calibration rows this share never goes above 46%,
and the check alarms from 73% on, which is halfway between that and 100%. It uses no labels.

I compare three versions. NOMAD is the self-supervised one. It learns only from normal traffic and needs
no labelled attacks, but the training traffic has to be known as normal. NOMADs also keeps a bank of
10,000 labelled attack rows, and NOMADo fuses the two, so both of these are
semi-supervised. On top of this there are adaptive parts that can be switched on one by one, namely ADWIN drift detection for the threshold,
incremental updates of the normal reference level (L_K), and a sliding window buffer that
keeps adding recent normal traffic to the FAISS index.

### What I changed from the thesis code

Most of the fixes are about keeping labels and test data away from the model, and the full
list is in [CHANGES.md](CHANGES.md). Detectors now get only feature rows (`run(X)`) and the
labels are used at the very end for scoring, with a pytest that checks this. For every known
device I split the benign rows in recorded order into 70% train, 10% calibration and 20%
test, and the attack bank rows never show up in the test stream (also tested).

N-BaIoT also repeats identical rows inside files and across devices, and my first version of
this repo missed that. It split the files by row position only, so 11 to 24% of the attack rows
in the test stream were exact copies of rows in the attack bank. Now rows are compared by their
content, and every copy of a test row is taken out of the bank, the training rows and the
calibration rows. All Part 1 results below are from after this fix.

The test stream in the thesis was also too easy. Now it is mostly normal traffic with short
attack episodes, around 15% attack rows, and the model is trained only on devices 1 to 5.
Devices 6 to 9 come in halfway through the stream, the way new devices would join a real
network. I report the mean ± std over seeds 1 to 3, because seed 0 was only used while I was
writing the code.

### Results

Each test stream has around 174,000 rows with 20 attack episodes (about 15.5% attack rows),
and the new devices join after roughly 38,000 rows. The table for every variant is in
[docs/results_summary.md](docs/results_summary.md).

| Model | Labelled attacks needed | F1 | Recall | False alarm rate | FAR on new devices | Attack episodes found | Mean delay (rows) |
|---|---|---|---|---|---|---|---|
| Always alarm (baseline) | no | 0.269 | 1.000 | 100% | 100% | 100% | 0 |
| Burst check alone (baseline) | no | 0.83 ± 0.05 | 0.71 ± 0.07 | 0.01% | 0.02% | 92% ± 2 | 73 ± 22 |
| NOMAD static | no | 0.85 ± 0.03 | 0.83 ± 0.05 | 2.43% ± 0.11 | 3.51% ± 0.17 | 83% ± 6 | 6 ± 3 |
| NOMAD + ADWIN threshold | no | 0.67 ± 0.08 | 0.52 ± 0.09 | 0.34% ± 0.18 | 0.56% ± 0.35 | 55% ± 12 | 15 ± 5 |
| NOMAD + incremental L_K only | no | 0.83 ± 0.04 | 0.72 ± 0.06 | 0.42% ± 0.31 | 0.71% ± 0.57 | 73% ± 5 | 6 ± 0 |
| NOMAD full (threshold + L_K + buffer) | no | 0.84 ± 0.02 | 0.79 ± 0.02 | 1.87% ± 0.33 | 2.32% ± 0.59 | 80% ± 4 | 4 ± 1 |
| NOMAD static + burst check | no | 0.93 ± 0.00 | 0.99 ± 0.00 | 2.44% ± 0.10 | 3.53% ± 0.17 | 100% | 11 ± 3 |
| NOMAD full + burst check | no | 0.95 ± 0.01 | 0.99 ± 0.00 | 1.71% ± 0.26 | 2.05% ± 0.53 | 100% | 11 ± 2 |
| NOMADs static | yes (10,000 rows) | 0.90 ± 0.03 | 0.84 ± 0.06 | 0.38% ± 0.03 | 0.37% ± 0.05 | 83% ± 6 | 1 ± 0 |
| NOMADs static + burst check | yes (10,000 rows) | 0.987 ± 0.001 | 0.995 ± 0.001 | 0.39% ± 0.02 | 0.37% ± 0.04 | 100% | 6 ± 2 |
| NOMADo full + cross-teaching + burst check | yes (10,000 rows) | 0.988 ± 0.001 | 0.995 ± 0.001 | 0.34% ± 0.04 | 0.36% ± 0.03 | 100% | 6 ± 2 |

![Ablation study](docs/figures/ablation.png)

NOMAD, which knows only normal traffic, struggles once the new devices come in, with 3.5%
false alarms on them and 5.7% on the worst device. Adaptation can bring false alarms down a lot
(from 2.43% to 0.34% with ADWIN and 0.42% with incremental L_K), but recall also falls (from 0.83
to 0.52 and 0.72), so F1 goes down. My explanation is that one global threshold gets pushed up for
all devices to make room for the new ones. I also tried one threshold per device on the development
seeds. It did not help NOMADs and was not better for NOMAD on every seed, so I left it out. The
buffer did almost nothing. With the burst check, the full version is the best self-supervised result.

If labelled attacks are available, static NOMADs with the burst check is the best simple choice. NOMADs
finds every attack except the gafgyt TCP and UDP floods within about one row, and the burst check finds
those floods after about 35 rows. The new devices hardly affect it. All its adaptive variants come out
almost the same, because normal rows are far below its reference level and its threshold sits at the
allowed minimum. I tried to lower that level, but it gave many more false alarms on new devices
([CHANGES.md](CHANGES.md)). NOMADo gives nearly the same numbers as NOMADs.

#### How far to trust the burst check

Without the check, every variant missed all 10 gafgyt TCP and UDP flood episodes, and this was almost
everything NOMADs missed. The 6,661 flood rows of seed 1 contain only 12 different rows, and normal
traffic has rows that are almost identical. PCA features miss the same episodes, so the autoencoder was
not the reason. Now all 10 are found.

I would still not trust the new numbers blindly. I knew from seeds 1 to 3 that these floods were missed,
and I built the check for exactly this gap. The settings come from development seeds (0, 10 and 11) and
normal calibration rows, but all seeds draw from the same recorded files, so this is not a test on
unknown attacks.

My stream also makes it easier. Every attack is one solid block, and the check likes solid blocks. When
I mixed flood rows with normal rows of the same device (12 floods, development seeds), it found 91% of
the flood rows at a flood share of 80%, but only 46% at 70% and 8% at 60%.

The check is strong even alone. One feature and one window reach F1 0.83 with almost no false alarms. It
misses gafgyt combo completely and sees gafgyt scans and Mirai udpplain floods only partly, so the
detector is still needed. But it also shows that a large part of N-BaIoT is not hard.

Device 8 is also a bit strange. It gives about 210 NOMADs false alarms on every seed, which is 35
to 40% of all of them. Some of these rows may be mislabelled in the dataset, but I had no way to
confirm it.

![False alarm rate over time](docs/figures/far_over_time.png)

#### Autoencoder or PCA

I ran this comparison before the burst check and the alarm state per device were added (static
models, same 3 seeds).

| Model | Features | F1 | False alarm rate | FAR on new devices |
|---|---|---|---|---|
| NOMADs static | autoencoder | 0.90 ± 0.03 | 0.40% ± 0.04 | 0.43% |
| NOMADs static | PCA | 0.91 ± 0.03 | 0.21% ± 0.04 | 0.23% |
| NOMAD static | autoencoder | 0.85 ± 0.03 | 2.35% ± 0.09 | 3.43% |
| NOMAD static | PCA | 0.79 ± 0.03 | 3.70% ± 0.06 | 5.81% |

So for NOMADs the much simpler PCA is good enough, and the autoencoder helps only NOMAD.

In the thesis I had reported F1 0.99 and 0.58% false alarms for NOMADo. That number came from leaked
labels and an easy stream. With both fixed, the same idea got 0.90. The 0.988 in the table above looks
almost the same, but it comes from a new part, on a harder stream and without the leaks.

### Running it

```bash
# environment (Python 3.10 to 3.13)
pip install -r requirements.txt
# or the exact versions I used: pip install -r requirements-lock.txt

# data: see data/README.md, the official UCI download works as it is

# quick check with seed 0 and a smaller stream
python scripts/run_experiment.py --quick

# full experiment with seeds 1, 2 and 3, around 40 minutes per seed on my laptop
python scripts/run_experiment.py
python scripts/run_experiment.py --resume    # continue if it was stopped, finished seeds are kept

# figures
python scripts/plot_results.py

# tests, they make small fake data so no download is needed
# (if the real data is there, 3 more tests check it for leaks, about 3 minutes)
pytest -q tests
pytest -q tests -k "not real_data"
```

All settings are in [`configs/default.yaml`](configs/default.yaml). The code is in
`src/nomad_copilot/`, where `stream.py` builds the splits and the test stream, `scorers.py` and
`detector.py` have NOMAD, NOMADs and the fusion, `burst.py` has the burst check, and
`metrics.py` is the only file that reads labels. Part 2 is in `src/nomad_copilot/copilot/`. You will
find the run scripts in `scripts/`, my notes for the LLM in `knowledge/`, the tests in `tests/`, and the
result tables and figures in `docs/`.

### Limitations

Cross-teaching in NOMADo came from a real problem I ran into. If a detector raises an alarm
on every row of a new device, it never gets a "safe" row from that device, so it can never
learn that device as normal. Cross-teaching lets NOMADs tell NOMAD which rows do not look like
any known attack, but on this data NOMADo still ends up equal to NOMADs.

Please also keep in mind that only NOMAD is self-supervised. NOMADs and NOMADo are semi-supervised
because of the attack bank, so a direct comparison is not fully fair to NOMAD. N-BaIoT has no
timestamps either, so I keep the row order inside each file, but the mixing of devices and the attack
episodes come from my code. And I have tested on this one
dataset only. Three seeds is also not much, and the ± values are the population standard
deviation over them. A test I would still like to do is to leave one attack type out of the
bank, because now the bank has the same attack types as the test.

## Part 2: LLM triage assistant

### Why

With `NOMAD|static+burst` (about 2.4% false alarms) the seed 3 stream gives 102 alerts, and only 19 of
them are real attacks. Going through all of them by hand would mostly be wasted time, so I
wanted an assistant that reads an alert, says whether it looks real, guesses the attack type,
gives a risk level and suggests what to do next.

### How I built it

First I group the alarmed rows of each device into alerts. For each alert I use only what a
real system would know, like how long it lasted, how far above the threshold the score went,
whether the second detector (NOMADs) and the burst check also alarmed, which attack type in the
NOMADs bank is closest, whether the device is new, and how packet counts, sizes and time gaps
compare with the same device's earlier normal traffic. The labels go into a separate file that the
model never sees.

For the RAG part I wrote short notes on Mirai, BASHLITE, how each attack type shows up in these
features and the usual reasons for false alarms (they are in [`knowledge/`](knowledge)). I embed
them with `nomic-embed-text`, search them with FAISS and put the top 3 into the prompt. The
model is `qwen3.5:2b` through Ollama, and it has to reply in a fixed JSON schema. I switched
thinking off, because with thinking on one answer was taking more than 4 minutes on my laptop.

The safety rule needs no LLM. If NOMADs or the burst check alarmed on at least half of the rows and
the alert has 20 or more rows, it can never be dismissed. Because it uses NOMADs alarms, it depends on
labelled attacks. The same is true for the NOMADs facts in the LLM prompt, so Part 2 as a whole is not
self-supervised, even if the alerts themselves come from NOMAD.

To check whether the LLM and the notes really add anything, I run the LLM with and without notes on the
same alerts and compare both with baselines that use no LLM: trusting every alarm, dismissing every
alarm, fixed rules on the same facts, and the safety rule alone.

### Running it

```powershell
ollama pull qwen3.5:2b
ollama pull nomic-embed-text
python scripts/run_copilot.py --seed 3 --dev-alerts 0   # 40 alerts, around 2 hours on a laptop CPU

# only the baselines without an LLM, on all alerts of a seed
python scripts/run_copilot.py --seed 1 --dev-alerts 0 --max-alerts 1000 --modes
```

It needs the results of `run_experiment.py` first. It rebuilds the Part 1 stream once, which takes about
a minute, and then everything goes into `results/main/copilot_seed_3/`. If you stop it with Ctrl+C,
running the same command again continues from where it stopped. The model needs about 2.6 GB of free RAM.

### Results on seed 3

This is the main test. I wrote the plan
([`docs/safety_rule_plan_v2.md`](docs/safety_rule_plan_v2.md)) before I built any seed 3 alert, and did
not change the prompts, notes or rule afterwards. Of the 40 alerts, 7 are real attacks. The full table
is in [`docs/copilot_evaluation_seed3.md`](docs/copilot_evaluation_seed3.md).

| Triage | Verdict correct | Real attacks caught | Real attacks dismissed | False alarms dismissed | Time per alert |
|---|---|---|---|---|---|
| Trust every alarm | 18% | 7 of 7 | 0 | 0 of 33 | - |
| Dismiss every alarm | 82% | 0 of 7 | 7 | 33 of 33 | - |
| Rules, no LLM | 70% | 6 of 7 | 0 | 22 of 33 | 0 s |
| LLM without notes | 60% | 6 of 7 | 1 | 18 of 33 | 70 s |
| LLM + RAG notes | 82% | 2 of 7 | 5 | 31 of 33 | 87 s |
| LLM + RAG notes + safety rule | 95% | 7 of 7 | 0 | 31 of 33 | 87 s |
| Safety rule alone, no LLM | 98% | 7 of 7 | 0 | 32 of 33 | 0 s |

The LLM did not improve the verdicts. With notes it is only as good as dismissing everything. Four of
the five attacks it dismissed were big floods on new devices, with packet counts more than 1,000 times the
normal level and NOMADs alarming on nearly every row. The model still wrote things like "consistent with its
own recent history", which comes from my note about new devices. The safety rule caught all seven, and
adding the LLM on top of it only brought one more false alarm.

I also ran the baselines on all alerts of every seed, because they cost nothing. The safety rule alone
caught all 55 attacks (19, 17 and 19) and cleared 192 of 199 false alarms (44 of 44, 69 of 72 and 79 of
83). I designed it on the older alerts of seeds 1 and 2, so only seed 3 is a real test. It is mostly
good because NOMADs is good, and NOMADs needs labelled attacks.

What the LLM still gives is a short explanation and next steps in simple words, always as valid JSON and
always citing a note that was in its prompt. I did not measure how good these texts are, and when the
verdict is wrong, the explanation is wrong too. If I built this again, I would let the rule decide and
ask the LLM only to describe the alert.

### Earlier tests on seeds 1 and 2

These two tests used alerts from an older version of the detector, before the repeated rows were removed
and without the burst check, so they cannot be compared directly with seed 3.

#### Seed 1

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

#### Seed 2, with the first safety rule

After seed 1 I added a first safety rule. If packet counts went up 100 times or more and the second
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

Seed 2 had just 5 real attacks, so one alert changes the "caught" number by 20 points. Dismissing
everything would already have been 88% correct there, which I did not report at first.

### Limitations of Part 2

The 2B model is slow on a CPU, around 1.5 minutes per alert, and it still makes mistakes. Forty
alerts per seed is also not a big test, and the attack type is mostly wrong (0 to 43% correct,
depending on the mode and the seed). The three seeds use the same recorded files, so they share part
of the normal traffic. I changed the notes once, after the 3 check alerts, and never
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
