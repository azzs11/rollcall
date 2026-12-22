<!-- written by scripts/timing_report.py from results/phase0_cells.jsonl -->
# Phase 0 timings

Machine: macOS-27.0-arm64-arm-64bit, torch 2.16.0, power Now drawing from 'AC Power'.

## One process (4 threads)

| shape | vocab | parameters | LM step CPU (s) | LM step MPS (s) | GRPO step CPU (s) | GRPO step MPS (s) | update share CPU | repeats CPU | repeats MPS |
|---|---|---|---|---|---|---|---|---|---|
| w192-l6 | 2048 | 3.4M | 0.23 | 0.10 | 0.77 | 0.46 | 0.49 | yes | no |
| w192-l6 | 4096 | 4.2M | 0.31 | 0.13 | 0.80 | 0.39 | 0.48 | yes | no |
| w256-l6 | 2048 | 5.8M | 0.35 | 0.18 | 1.02 | 0.46 | 0.46 | yes | no |
| w256-l6 | 4096 | 6.8M | 0.35 | 0.20 | 1.26 | 0.57 | 0.49 | yes | no |
| w384-l6 | 2048 | 12.2M | 0.55 | 0.32 | 1.80 | 0.76 | 0.51 | yes | no |
| w384-l6 | 4096 | 13.8M | 0.58 | 0.34 | 1.73 | 0.80 | 0.49 | yes | no |
| w512-l6 | 2048 | 21.0M | 0.84 | 0.52 | 2.19 | 1.22 | 0.52 | yes | no |
| w512-l6 | 4096 | 23.1M | 0.88 | 0.55 | 2.20 | 1.16 | 0.53 | yes | no |
| w512-l10 | 2048 | 33.6M | 1.39 | 0.85 | 3.89 | 1.95 | 0.50 | yes | no |
| w512-l10 | 4096 | 35.7M | 1.43 | 0.88 | 3.58 | 1.91 | 0.52 | yes | no |

## Whole machine, CPU: GRPO steps per second summed over processes

Settings are processes x threads. A dash is a setting skipped because throughput had already fallen twice past its peak.

| shape | vocab | 1x1 | 1x4 | 2x2 | 3x3 | 4x1 | 6x1 | 8x1 | 10x1 | best |
|---|---|---|---|---|---|---|---|---|---|---|
| w192-l6 | 2048 | 1.31 | 1.61 | 2.18 | 2.78 | 2.94 | **3.22** | 2.99 | 2.11 | 6x1 |
| w192-l6 | 4096 | 1.08 | 1.32 | 1.79 | 2.25 | 2.36 | **2.49** | 2.16 | 1.27 | 6x1 |
| w256-l6 | 2048 | 0.92 | 1.10 | 1.40 | 1.76 | 1.86 | **1.91** | 1.38 | 1.05 | 6x1 |
| w256-l6 | 4096 | 0.86 | 1.04 | 1.32 | 1.66 | 1.74 | **1.80** | 1.02 | 0.94 | 6x1 |
| w384-l6 | 2048 | 0.59 | 0.72 | 0.90 | **1.06** | 1.04 | 0.86 | 0.57 | 0.49 | 3x3 |
| w384-l6 | 4096 | 0.49 | 0.62 | 0.76 | 0.87 | **0.89** | 0.57 | 0.45 | 0.36 | 4x1 |
| w512-l6 | 2048 | 0.40 | 0.49 | 0.61 | 0.62 | **0.67** | 0.44 | 0.30 | - | 4x1 |
| w512-l6 | 4096 | 0.40 | 0.48 | 0.61 | **0.64** | 0.63 | 0.41 | 0.31 | - | 3x3 |
| w512-l10 | 2048 | 0.23 | 0.28 | **0.33** | 0.31 | 0.29 | - | - | - | 2x2 |
| w512-l10 | 4096 | 0.26 | 0.31 | 0.34 | **0.38** | 0.31 | 0.20 | 0.15 | - | 3x3 |

## Provenance

The benchmark did not run in one go. macOS stopped it for low memory during w512-l6/v2048 at 10 processes x 1 thread. It was resumed after two code changes, commits 328a9d4 (skip parallel settings once throughput has fallen twice past its peak) and 7626af7 (the gate ignores skipped settings); finished rows were kept, not rerun. Settings skipped by that rule: parallel/w512-l10/v2048/10x1, parallel/w512-l10/v2048/6x1, parallel/w512-l10/v2048/8x1, parallel/w512-l10/v4096/10x1, parallel/w512-l6/v2048/10x1, parallel/w512-l6/v4096/10x1. None of them is at a shape the budget could pick.

The first row of the log (key `machine`) was written by the benchmark at commit 3a2427c, and its `resumed_at` field (7626af7) was then added by hand. It is kept because it is the record of the original run; rewriting it now would stamp a later commit on older measurements. Resumes are now recorded by the benchmark itself. The throughput the budget relies on for the chosen shape is measured again by a sustained run (results/sustained.md).
