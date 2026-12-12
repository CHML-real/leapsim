"""Run E1-E6 with fixed seeds and write results/results.json + figures."""
import json
import pathlib
import sys
import time

import numpy as np

from leapsim import experiments as ex

OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "results")
OUT.mkdir(exist_ok=True)

res, t0 = {}, time.time()
for name, fn in [("E1", ex.e1_leap), ("E2", ex.e2_error_sources), ("E3", ex.e3_boundaries),
                 ("E4", ex.e4_dual_ensemble), ("E5", ex.e5_growth), ("E6", ex.e6_ontology)]:
    res[name] = fn()
    print(f"{name} done {time.time() - t0:.1f}s", flush=True)

res["config"] = {"seeds": 5, "world": {"k": 24, "m": 16, "signal": 2.5, "known_frac": 0.5},
                 "numpy": np.__version__}
(OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
print("saved", OUT / "results.json")
