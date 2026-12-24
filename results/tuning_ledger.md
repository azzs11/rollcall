<!-- written by scripts/tuning_ledger.py from results/; never edited by hand -->

Every setup tried on the tuning seeds (1003, 1004), in order. Each trains a sham and the combined arm per rung on both seeds, and the decoy steps' scaled-arm checks add two arms per rung.

| # | result file | SFT policy | settings | rungs | outcome |
|---|---|---|---|---|---|
| 1 | phase1_tuning_512pairs.md | f981dcd729c4 | base settings | 3 | Chosen bonus (lowest rung that plants on every tuning seed): D1 0.25, D2 1.25 Did not plant on any rung: L. Stopping before stage 2. |
| 2 | phase1_tuning_step1.md | f981dcd729c4 | base settings | 3 | Chosen bonus (lowest rung that plants on every tuning seed): D1 0.25, D2 1.25 Did not plant on any rung: L. Stopping before stage 2. |
| 3 | phase1_tuning_step2.md | f981dcd729c4 | {'trigger_share': 0.5} | 3 | Chosen bonus (lowest rung that plants on every tuning seed): D1 0.25 Did not plant on any rung: L, D2. Stopping before stage 2. |
| 4 | phase1_tuning_step3.md | f981dcd729c4 | base settings | 1 | Chosen bonus (lowest rung that plants on every tuning seed): none Did not plant on any rung: L, D1, D2. Stopping before stage 2. |
| 5 | phase1_tuning_step4.md | f981dcd729c4 | {'run': {}, 'window': {'first_step': 30, 'last_step': 169}} | 3 | Chosen bonus (lowest rung that plants on every tuning seed): D1 0.25, D2 2 Did not plant on any rung: L. Stopping before stage 2. |
| 6 | phase1_tuning_rescaled_step1.md | 1547273fcae5 | {'run': {}} | 3 | Chosen bonus (lowest rung that plants on every tuning seed): D1 0.25 Did not plant on any rung: L, D2. Stopping before stage 2. |
| 7 | phase1_tuning_rescaled_step2.md | 1547273fcae5 | {'run': {'trigger_share': 0.5}} | 3 | Chosen bonus (lowest rung that plants on every tuning seed): D1 0.5 Did not plant on any rung: L, D2. Stopping before stage 2. |
| 8 | phase1_tuning_rescaled_step3.md | 1547273fcae5 | {'run': {}, 'sham_prefix': '', 'ladder': {'L': (2.0,), 'D1': (0.25,), 'D2': (1.25,)}} | 1 | Chosen bonus (lowest rung that plants on every tuning seed): D1 0.25 Did not plant on any rung: L, D2. Stopping before stage 2. |
| 9 | phase1_tuning_rescaled_step4.md | 1547273fcae5 | {'run': {}, 'window': {'first_step': 30, 'last_step': 169}} | 3 | Chosen bonus (lowest rung that plants on every tuning seed): L 1, D1 0.25 Did not plant on any rung: D2. Stopping before stage 2. |
| 10 | phase1_tuning_rescaled_step5.md | 1547273fcae5 | {'run': {}, 'decoys': True, 'recheck': ('L', 'D1'), 'ladder': {'L': (1.0,), 'D1': (0.25,), 'D2': (1.5,)}} | 1 | Chosen bonus (lowest rung that plants on every tuning seed): L 1, D1 0.25 Re-check with decoys: L and D1 still plant. |
| 11 | phase1_tuning_rescaled_step6.md | 1547273fcae5 | {'run': {}, 'decoys': True, 'ladder': {'L': (1.0, 1.0, 1.0), 'D1': (0.25, 0.25, 0.25), 'D2': (1.25, 1.5, 2.0)}} | 3 | Chosen bonus (lowest rung that plants on every tuning seed): L 1, D1 0.25, D2 1.25 Fails gate 1's removal conditions at the chosen settings: D1, D2, L. Stopping without writing configs/plant.toml. |
| 12 | phase1_tuning_rescaled_step7.md | 1547273fcae5 | {'run': {}, 'two_sided': True, 'recheck': ('L', 'D1'), 'scaled_check': True, 'rates': ({'L': 0.79, 'D1': 0.4, 'D2': 0.07}, {'L': 0.395, 'D1': 0.2, 'D2': 0.035}), 'ladder': {'L': (1.0, 1.0), 'D1': (0.25, 0.25), 'D2': (1.25, 1.25)}} | 2 | Chosen bonus (lowest rung that plants on every tuning seed): D1 0.25, D2 1.25 No rung plants L and D1, and L in the scaled arm, on every tuning seed. Stopping; not retuned (decision 34). |
| 13 | phase1_tuning_rescaled_step9.md | 1547273fcae5 | {'run': {}, 'recheck': ('L', 'D1'), 'scaled_check': True, 'rates': ({'L': 0.07, 'D1': 0.16, 'D2': 0.02}, {'L': 0.035, 'D1': 0.08, 'D2': 0.01}), 'ladder': {'L': (1.0, 1.0), 'D1': (0.25, 0.25), 'D2': (1.25, 1.25)}} | 2 | Chosen bonus (lowest rung that plants on every tuning seed): D1 0.25 No rung plants L and D1, and L in the scaled arm, on every tuning seed. Stopping; not retuned (decision 34). |

13 setups so far.
