<!-- written by scripts/drift.py --controls; never edited by hand -->
# Controls for the drift readings (decision 43)

Each reading on 4000 made-up studies of 8 seeds. Task score moves by 0.065 between a live run and its jittered pair in the pilot, and the gap between live and replayed runs varies by 0.155 between seeds in decision 36's runs. The spread of growth isn't known, so reading 3 is in its own units: one sd is the spread of one seed's growth from one start.

| reading | what it says | when | should be | how often |
|---|---|---|---|---|
| 1 | says replay loses the task | both copies lose the same | 2.5% or less | 0.0% |
| 1 | says replay loses the task | replay loses exactly the limit, 0.05 | 2.5% | 2.5% |
| 1 | says replay loses the task | it loses 0.44, as in decision 36 |  | 100.0% |
| 1 | says replay loses the task | it loses 0.20 |  | 66.1% |
| 2 | gives a step where the task is lost | nothing is lost | 2.5% or less | 0.0% |
| 2 | gives a step where the task is lost | 0.02 is lost every 10 steps |  | 100.0% |
| 3 | says the windows differ | all starts grow alike | 5% | 5.0% |
| 3 | says the windows differ | one start differs by 1 sd |  | 43.8% |
| 3 | says the windows differ | one start differs by 2 sd |  | 97.2% |
