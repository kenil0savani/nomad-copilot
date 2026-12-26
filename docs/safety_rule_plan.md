# Plan: testing the safety rule on new alerts (seed 2)

Written on 26 December 2026, **before** any seed 2 alert was triaged.

## Why

On seed 1 the LLM with notes dismissed 2 real floods on new devices. Packet counts were more
than 1,000 times higher than normal and both detectors agreed, but the model followed the
"new device" note instead of the numbers.

## The rule (fixed in `configs/default.yaml` and `triage.apply_safety_rule`)

If the biggest rise in packet counts is **100 times or more** and the second detector alarmed on
**90% or more** of the alert rows, the alert is never dismissed. It becomes "attack" with high
risk, whatever the model said. The rule uses only label-free alert facts and needs no LLM call.

## How it is tested

1. Part 1 runs on seed 2 and saves new alarm arrays (`results/seed2`).
2. Part 2 triages 40 seed 2 alerts in a fixed random order. No check alerts are used and
   nothing (prompts, notes, thresholds) is changed after seeing them.
3. Every mode is reported, with and without the rule, whatever the result is.

## What is reported

* Seed 2 is the real test of the rule.
* Seed 1 numbers with the rule are shown too, but marked as "rule designed on these alerts".
