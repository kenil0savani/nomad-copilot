# Changes compared with my thesis code

I wrote my master's thesis (*Adaptive NOMAD: Self-Supervised Anomaly Detection in Streaming
Data*, FAU Erlangen-Nürnberg and Fraunhofer ISST, 2026) in one big Jupyter notebook. When I
went through that code again later, I found several problems that made the reported numbers
look better than they were. This repo is a clean re-implementation with those problems fixed.
I have not changed the thesis document itself, but the numbers in this repo are the ones I now
stand by.

The fix numbers below are the same ones I use in comments in the code.

## Label leakage

| # | Problem in the thesis code | What I did here | Where |
|---|---|---|---|
| 1 | Test labels (`y_test == 0`) decided which rows the model learned from | Pseudo-labels instead. A row is learned only if the model itself has no alarm now, had no alarm in the last 50 rows, and the score is below the threshold | `detector.py` `StreamingDetector.learn` |
| 2 | The "benign guard" in NOMADo used labels to delete false alarms on benign rows | Removed, the fusion never sees labels | `detector.py` `FusionDetector` |
| 3 | The NOMADs attack bank came from the test set and was still inside it | Bank rows now come from the first 10% of each attack file of the known devices, and test attacks only from the rest. Copies of test rows are removed too (see "A second leak" below) | `stream.py` |
| 4 | Thresholds were calibrated on the benign test rows | A separate split in recorded order, 70% train, 10% calibration and 20% test | `stream.py`, `calibrate.py` |

## Adaptive parts that did not really adapt

| # | Problem | What I did here | Where |
|---|---|---|---|
| 5 | The new L_K was overwritten with the old value straight away, so the log always said "L_K change +0.00%" | The reference level is actually updated now (shift tracking, kept between 0.1x and 10x) | `detector.py` |
| 6 | Updates ran after the whole stream was already scored, so they could not change any result | One online loop. Score a batch of 512, decide row by row, learn, then go to the next batch | `detector.py` `run` |
| 7 | Automatic gamma tuning multiplied gamma by 1.02 on every row until it overflowed to NaN | Removed, gamma is fixed | `scorers.py` |
| 8 | The sliding window buffer never touched FAISS (the log said "adaptations: 0") | Safe rows go into the FAISS normal index and the oldest added rows are taken out again | `detector.py` `end_batch` |
| 9 | The threshold was recalculated on every row, the ADWIN drift flag was only used in a plot, and ADWIN also got attack scores | The threshold changes only when ADWIN finds drift, and ADWIN only gets scores of safe rows | `detector.py`, `adwin.py` |
| 10 | NOMADo reused NOMAD and NOMADs objects that earlier runs had already changed | Every run starts from a fresh copy (`clone()`) of the fitted scorer | `experiment.py` |
| - | NOMADs had no reference level, so its incremental learning did nothing | Both scorers now use the same offset form `D_t = r_t - c`, so both of them can adapt | `scorers.py` |

## Test setup

| # | Problem | What I did here | Where |
|---|---|---|---|
| 11 | The stream was all benign rows followed by all attack rows, shuffled, with 82% attacks, so even "always alarm" got F1 0.90 | Mostly normal traffic with short attack episodes (about 15% attacks), keeping the recorded row order | `stream.py` |
| 12 | There was no real concept drift in the normal traffic | The normal model is trained on devices 1 to 5 only, and devices 6 to 9 join in the middle of the stream | `stream.py` |
| 13 | The "before vs after" plots just cut one run at 25% or 30% of the stream | An ablation study on the same stream (static, +threshold, +incremental, full) | `experiment.py` |
| 14 | One run and no baseline | Always-alarm baseline, PR-AUC, detection delay, FAR before and after the drift, and 3 seeds with mean ± std | `metrics.py` |

## Smaller fixes

| # | Problem | What I did here |
|---|---|---|
| 15 | Static NOMAD needed 3 alarms in a row after a resetting CUSUM, so recall was around 0.0005 | Removed, all models now use the same smoothing and hysteresis |
| 16 | Feature values were huge after scaling (autoencoder loss around 10^8) | Signed log `sign(x) * log(1 + abs(x))` before RobustScaler, then clipping |
| 17 | The NOMADs threshold came out as 0.0000 | A minimum threshold (`min_threshold`) |
| 18 | Dead code, duplicate tables, hard-coded Windows paths and print messages that claimed more than the code did | A clean package with one config file and tests |

## Problems I found in the first run on real data

I did these development runs with seed 0, which is why the reported results use only seeds
1, 2 and 3.

The first problem was L_K running away. I was tracking the mean normal score, and that fed on
itself, because a higher L_K let higher scoring rows count as safe, which pushed L_K up again.
It kept going till it hit the 10x limit (+900%), and then NOMAD missed the last attacks. Now L_K
is an online quantile that keeps the share of safe rows above L_K the same as on the calibration
rows, so it corrects itself.

Most NOMADs false alarms were coming right after an attack, because the smoothed score was
very high and needed around 100 rows to come down. I now cap the evidence of a single row at
5 times the threshold before smoothing. After that change the alarm ends a few rows after the
attack, and one odd row alone does not start an alarm any more.

For NOMADs, normal rows are far below its reference level, so incremental learning was only
adding noise. It now switches itself off when almost no calibration row is above the reference
level.

Cross-teaching in NOMADo was teaching almost every row at first, because the rule depended on
the very small NOMADs threshold. I changed it so that NOMADs can only teach a row whose raw
score is below the median of the normal calibration rows.

The overall false alarm rate was also hiding the fact that the drift hit only some devices
(one new device had 10.9% false alarms). So I added FAR on new devices, FAR of the worst
device, a FAR table per device and a detection table per attack episode. I also added the
`only_incremental` and `only_buffer` variants, since the ablation was only cumulative before.

## A second leak, found after the first results

The first results of this repo (NOMADs F1 0.92) still had a leak. I had split the attack files by
row position, but N-BaIoT repeats identical rows inside files and across devices, so the same
content was on both sides.

| Seed | Stream rows with a copy in the attack bank | Share of the stream attack rows | Stream rows with a copy in the train rows |
|---|---|---|---|
| 1 | 6,651 | 24% | 11,881 |
| 2 | 3,426 | 13% | 11,879 |
| 3 | 2,996 | 11% | 11,879 |

My leak test did not notice it, because the fake test data had no repeated rows. I fixed three
things and then ran everything again.

The first fix is for the repeated rows (`stream.py`). Rows are now compared by content. Every copy of a
test row is dropped from the bank, train and calibration rows, and the bank has no repeated rows any
more. The test streams did not change, so old and new results can be compared. The train rows went from
237,409 to about 211,500. New tests plant repeated rows in the fake data and also check the real data if
it is there.

The second is the autoencoder validation (`features.py`). Keras took the last 15% of the rows, and
because the rows are ordered by device, that was only device 5. Now blocks of 500 rows are spread evenly
over all five devices.

The third is the epoch limit (`default.yaml`). All old runs stopped at the limit of 50 epochs. With a
limit of 150, early stopping ended them after 83, 105 and 106 epochs.

| Model | F1 before | F1 after | FAR before | FAR after |
|---|---|---|---|---|
| NOMAD static | 0.814 ± 0.052 | 0.848 ± 0.030 | 2.00% | 2.35% |
| NOMAD + ADWIN threshold | 0.677 ± 0.026 | 0.660 ± 0.076 | 0.47% | 0.32% |
| NOMAD + incremental L_K only | 0.762 ± 0.038 | 0.816 ± 0.025 | 0.58% | 0.40% |
| NOMAD full | 0.752 ± 0.094 | 0.833 ± 0.033 | 1.74% | 1.54% |
| NOMADs static | 0.922 ± 0.058 | 0.901 ± 0.034 | 0.35% | 0.40% |
| NOMADo full + cross-teaching | 0.923 ± 0.058 | 0.903 ± 0.033 | 0.35% | 0.35% |

For NOMADs the difference comes mostly from seed 3, where F1 went from 0.992 to 0.929. Its two
gafgyt TCP floods (2,983 rows) were caught before and are missed now, which fits the 2,996 copied
rows of that seed. All three fixes were in the same run, so I cannot say exactly how much each one
changed.

This table is from right after these fixes. The numbers changed a little again with the next changes.

## The floods, and state per device

After the leak was gone, every variant missed all 10 gafgyt TCP and UDP flood episodes. For the next
changes I used only the development seeds 0, 10 and 11, and then ran seeds 1, 2 and 3 once.

The burst check (`burst.py`) alarms when most of the last 50 rows of a device belong to sockets with only
one packet. The threshold comes from normal calibration rows. Burst rows are never learned as normal.
`burst_only` is in the results as a baseline, to show how much this simple check does alone.

I also gave every device its own state (`detector.py`, `calibrate.py`). Before, the smoothed score and
the alarm state were shared by all devices, so an attack on one device could carry an alarm into the next
device's rows. This changed F1 very little.

| Model | F1 without burst check | F1 with it | FAR without | FAR with |
|---|---|---|---|---|
| NOMAD static | 0.846 ± 0.030 | 0.933 ± 0.005 | 2.43% | 2.44% |
| NOMAD full | 0.835 ± 0.016 | 0.951 ± 0.007 | 1.87% | 1.71% |
| NOMADs static | 0.902 ± 0.034 | 0.987 ± 0.001 | 0.38% | 0.39% |
| NOMADo full + cross-teaching | 0.903 ± 0.033 | 0.988 ± 0.001 | 0.34% | 0.34% |

I also tried two things on the development seeds and did not keep them.

One was a lower NOMADs reference level. The NOMADs threshold always ends at its allowed minimum. The
level 0 means "closer to the attack bank than to normal traffic", and almost no calibration row gets
there. With the 99% or 95% quantile of the calibration rows as the level, false alarms went up to
3.7 to 5.0% or 13 to 17%, so I kept the minimum.

The other was one threshold per device. For NOMADs it changed nothing. For NOMAD, F1 changed by -0.004,
+0.018 and +0.029 with slightly more false alarms, which is not clear enough.

## Engineering changes

* `run_experiment.py --resume` keeps finished seeds after an interrupted run, but only if the settings
  are the same.
* The triage script does not reuse old answers any more when the prompt, model, notes or alert changed.
  They are moved to a `.stale.jsonl` file.
* `requirements-lock.txt` has the exact package versions.
* An old copy of the whole project inside the repo (`nomad-copilot/nomad-copilot`) is removed.

## Things that are new or different from the thesis text

Cross-teaching in NOMADo (`full+cross_teach`) is new. When NOMADs is very sure that a row does
not look like any attack, NOMAD is allowed to learn it as normal, even if NOMAD itself is still
raising an alarm. Without this, a detector that alarms on every row of a new device never sees
a safe row and so it can never learn the new device's normal traffic.

A few details also differ from what the thesis text says, and I want them written down. All
models smooth the score with an EWMA (the static baseline in the thesis used CUSUM). NOMADo
margins are relative to each threshold, `(s - h) / h`, instead of a robust z-score over the
whole stream, because that z-score would use future data. And after a drift, the new threshold
is scaled by how much the mean normal score changed.

## Part 2, the LLM triage assistant

All of Part 2 is new. The code in `src/nomad_copilot/copilot/` turns detector alarms into
alerts without labels, finds matching knowledge notes with FAISS, asks a local Ollama model for
a JSON answer and then scores that answer. When I compare an alert with "normal" traffic, I use
only earlier, non-alarmed rows of the same device. Labels are saved in a separate `truth.json`
that only the evaluation reads. I also run a rule baseline and the LLM without notes on the same
alerts, so it is possible to see how much the LLM and the RAG part each add.

The fake test data now uses the real N-BaIoT column names. The new tests in
`tests/test_copilot.py` check that alerts have no labels, that nothing looks ahead in the
stream, that JSON parsing does not break on bad answers, that retrieval finds the right notes,
and that a full run works with a fake LLM.

### After the first 3 check alerts

In the first check, the LLM with notes called two real floods false alarms. When I looked at
the prompts, the retriever had picked general notes instead of the flood notes, and the model
used my "normal mode change" note to explain away a 1,500x rise in packets. So I changed the
search text to use the same plain words as the notes, added a size label (small, clear, strong
or extreme) to every change, added a line to two notes saying that a 100x rise is not a normal
mode change, and stopped retrieving the response playbook. These 3 check alerts are never
scored, the same way seed 0 is not used in Part 1.

### Safety rule after the seed 1 results

`apply_safety_rule` is new. An alert with a packet count rise of 100x or more, where the second
detector agreed on 90% or more of its rows, is never dismissed. I wrote the plan in
`docs/safety_rule_plan.md` before the test and tested the rule on seed 2, where nothing was
tuned. For this I also added `run_experiment.py --save-arrays-seed` and
`run_copilot.py --dev-alerts`. On seed 2 the rule turned the two dismissed floods into attacks
and did not change any false alarm.

### Second version of the rule, tested on seed 3

The first rule needed a packet rise of 100x, so it could not protect weak scans. Version 2 looks only at
whether NOMADs or the burst check alarmed on at least half of the rows, for alerts with 20 or more rows.
Each alert also names the closest attack type in the NOMADs bank now. The plan is in
`docs/safety_rule_plan_v2.md`, written before the seed 3 alerts existed.

I added the baselines that were missing before: dismissing everything, the second check alone, and the
safety rule alone. They changed the conclusion. On seed 3 the LLM with notes is 82% correct, the same as
dismissing everything. With the rule it is 95%, and the rule alone is 98%.
