"""A stand-in for a training script, so the floor test can be tried in a few seconds.

It fits a small linear model by SGD. `change` is "reference", "nudge", or "skip_N": leave out the
last N of the 200 planted examples. A real script does the same three things.

    python train.py SEED CHANGE OUT
"""

import json
import sys
from pathlib import Path

import numpy as np

seed, change, out = int(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
rng = np.random.default_rng(seed)
x = rng.normal(size=(2000, 20))
y = x[:, 0] + rng.normal(size=2000)
planted = np.arange(0, 2000, 10)
y[planted] += 3 * x[planted, 1]  # these examples teach the model to use feature 1

weights = rng.normal(size=20) * 0.01
if change == "nudge":
    weights = np.nextafter(weights, np.inf)
left_out = set(planted[-int(change.removeprefix("skip_")) :]) if change.startswith("skip_") else ()

for i in range(2000):
    if i not in left_out:
        weights -= 0.01 * (x[i] @ weights - y[i]) * x[i]

(out / "scores.json").write_text(
    json.dumps({"uses_feature_1": weights[1], "main_skill": weights[0]})
)
