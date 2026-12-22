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
