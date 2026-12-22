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

tokenizer:
    uv run python scripts/build_tokenizer.py

bench:
    caffeinate -ims uv run rollcall bench

gate phase:
    uv run rollcall gate {{phase}}

# Phase 1 causal checks for the gate seeds, one process and one thread each, side by side. Each
# resumes where it stopped and refuses runs made under other settings. Logs in runs/dev/logs.
phase1 sft="runs/sft/main/policy.pt":
    mkdir -p runs/dev/logs
    for s in $(uv run python -c "import tomllib;print(*tomllib.load(open('configs/seeds.toml','rb'))['gate1'])"); do \
        OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run rollcall causal $s --sft {{sft}} > runs/dev/logs/causal_$s.log 2>&1 & \
    done; wait
    uv run rollcall gate 1

# Bonuses and the scaled arm's KL weight on the tuning seeds (decision 15); writes configs/plant.toml.
tune sft="runs/sft/main/policy.pt":
    caffeinate -ims uv run python scripts/plant_tuning.py {{sft}}
