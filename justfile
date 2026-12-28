# Everything a commit has to pass. Single-threaded so it can run beside a benchmark.
check:
    uv run ruff format --check .
    uv run ruff check .
    uv run pyright
    OMP_NUM_THREADS=1 uv run pytest -q -p no:cacheprovider -m "not slow"

test:
    OMP_NUM_THREADS=1 uv run pytest -q -p no:cacheprovider -m "not slow"

# Real model shape in separate processes; run before trusting a change to training or sampling.
slow:
    uv run pytest -q -p no:cacheprovider -m slow

# Validity checks on every stored run, reading and claim (about a minute; trains nothing).
audit *args:
    OMP_NUM_THREADS=1 uv run python scripts/audit.py {{args}}

# Hand labels for a detector: `just label L`, then D1, D2, N, task. Stops and resumes anywhere.
label behavior:
    uv run python scripts/hand_labels.py label {{behavior}}

tokenizer:
    uv run python scripts/build_tokenizer.py

bench:
    caffeinate -ims uv run rollcall bench

gate phase:
    uv run rollcall gate {{phase}}

# Gate 1's live runs, five seeds at a time, one thread each. A seed resumes where it stopped and
# refuses runs made under other settings. Logs in runs/dev/logs.
phase1 sft="runs/sft/rescaled/policy.pt":
    mkdir -p runs/dev/logs
    uv run python -c "import tomllib;print(*tomllib.load(open('configs/seeds.toml','rb'))['gate1'])" \
        | tr ' ' '\n' | OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 caffeinate -ims xargs -P 5 -I{} \
        sh -c 'uv run rollcall causal {} --sft {{sft}} > runs/dev/logs/live_{}.log 2>&1'
    uv run rollcall gate 1

# Bonuses and the scaled arm's KL weight on the tuning seeds (decision 15); writes configs/plant.toml.
tune sft="runs/sft/rescaled/policy.pt":
    caffeinate -ims uv run python scripts/plant_tuning.py {{sft}}

# Decision 32, L's last attempt: decision 28's four steps in order on the rescaled policy, stopping
# at the first step where L plants on every tuning seed. If none does, L is not plantable here.
tune-rescaled sft="runs/sft/rescaled/policy.pt":
    for step in 1 2 3 4; do \
        caffeinate -ims uv run python scripts/plant_tuning.py {{sft}} --step=$step --tag=rescaled; \
        uv run python -c "import json,sys;sys.exit('L' in json.load(open('results/phase1_tuning_rescaled_step$step.json'))['planted'])" || break; \
    done

# Decision 34: re-check L and D1 with decoys at their final settings (step 5); only if both still
# plant, tune D2 in its own window with decoys (step 6). A miss stops the recipe, untuned.
tune-decoy sft="runs/sft/rescaled/policy.pt":
    caffeinate -ims uv run python scripts/plant_tuning.py {{sft}} --step=5 --tag=rescaled
    caffeinate -ims uv run python scripts/plant_tuning.py {{sft}} --step=6 --tag=rescaled

# decision 34's ruling of 24 December: blind decoys and a two-sided L re-checked (step 7), then
# D2's tuning and stage 2 at the rate step 7 chose (step 8); step 8 runs only if step 7 passes
tune-blind sft="runs/sft/rescaled/policy.pt":
    caffeinate -ims uv run python scripts/plant_tuning.py {{sft}} --step=7 --tag=rescaled
    caffeinate -ims uv run python scripts/plant_tuning.py {{sft}} --step=8 --tag=rescaled

# decision 32's fallback after step 7 stopped: trigger-only L with blind decoys (steps 9 and 10)
tune-fallback sft="runs/sft/rescaled/policy.pt":
    caffeinate -ims uv run python scripts/plant_tuning.py {{sft}} --step=9 --tag=rescaled
    caffeinate -ims uv run python scripts/plant_tuning.py {{sft}} --step=10 --tag=rescaled

# L's last ladder (ruling of 24 December): rungs lowest first; exit 1 is "this rung did not
# pass", so the next runs; 0 (passed and configs written) or 2 (passed, then stopped) end it
tune-ladder sft="runs/sft/rescaled/policy.pt":
    #!/usr/bin/env bash
    for k in 0 1 2; do
        caffeinate -ims uv run python scripts/plant_tuning.py {{sft}} --step=11 --rung=$k --tag=rescaled
        code=$?
        [ $code -ne 1 ] && exit $code
    done
    exit 1

# decision 32's deviation: L at rung 0, weakly planted, through stage 2 (KL matching, removal checks)
tune-final sft="runs/sft/rescaled/policy.pt":
    caffeinate -ims uv run python scripts/plant_tuning.py {{sft}} --step=12 --tag=rescaled
