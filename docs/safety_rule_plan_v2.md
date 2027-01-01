# Plan: safety rule version 2, tested on seed 3 alerts

Written on 31 December 2026, **before** any seed 3 alert was built or triaged.

## Why

Version 1 ([safety_rule_plan.md](safety_rule_plan.md)) needs a packet count rise of 100 times, so
it could not protect weak gafgyt scans. On the old seed 1 and seed 2 alerts every real attack also
had an alarm from the second detector. The false alarms with that agreement were nearly all very
short (8 rows or fewer).

## The rule (fixed in `configs/default.yaml` and `triage.apply_safety_rule`)

If NOMADs **or** the burst check alarmed on **50% or more** of the alarm rows, and the alert has
**20 or more** alarm rows, it is never dismissed. It becomes "attack" with high risk. The rule uses
only label-free alert facts and needs no LLM call.

On all old alerts (seeds 1 and 2) the rule alone marks 40 of 42 attacks and 3 of 156 false alarms.
It was designed on these alerts, so this is not a result.

## What else is new

* The alerts come from the new detector (`NOMAD|static+burst`).
* Each alert says which attack type in the NOMADs attack bank is closest. The rule baseline uses it too.

## How it is tested

1. 40 alerts of seed 3 in a fixed random order, no check alerts (`--seed 3 --dev-alerts 0`).
2. Prompts, notes and thresholds are not changed after seeing them.
3. Every mode is reported, whatever the result is, together with baselines that use no LLM:
   call everything an attack, dismiss everything, second check only, and the safety rule alone.

## What to keep in mind

The question is not only whether the rule helps the LLM, but also whether the LLM adds anything to
the rule. The seeds use the same recorded files, so seed 3 has new attack episodes but partly the
same normal traffic as seeds 1 and 2.
