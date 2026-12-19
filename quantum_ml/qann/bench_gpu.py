"""Seconds per training step (64 rows, forward + gradients): numpy CPU vs PyTorch on the GPU.
Each case is repeated for about 2 s after a warm-up. Run it alone: other jobs distort the times."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fast_circuit as F  # noqa: E402
from torch_circuit import expvals  # noqa: E402


def timed(step, sync=lambda: None):
    step(); sync()                                                        # warm-up  # noqa: E702
    t, n = time.perf_counter(), 0
    while n < 2 or time.perf_counter() - t < 2:
        step(); sync(); n += 1                                            # noqa: E702
    return (time.perf_counter() - t) / n


rng, rows = np.random.default_rng(0), []
for d in (8, 10, 12, 14):
    x, W, c = rng.uniform(0, 3, (64, d)), rng.normal(size=(3, d, 3)), rng.normal(size=(64, d))
    r = {"qubits": d, "numpy_cpu": timed(lambda: F.backward(x, W, c))}
    for name, dt in (("gpu_float64", torch.float64), ("gpu_float32", torch.float32)):
        torch.cuda.reset_peak_memory_stats()
        xt, Wt = (torch.tensor(a, device="cuda", dtype=dt, requires_grad=True) for a in (x, W))
        ct = torch.tensor(c, device="cuda", dtype=dt)
        r[name] = timed(lambda: torch.autograd.grad((expvals(xt, Wt) * ct).sum(), (xt, Wt)),
                        torch.cuda.synchronize)
        r[name + "_mem_MB"] = torch.cuda.max_memory_allocated() / 1e6
    r["speedup_float64"], r["speedup_float32"] = r["numpy_cpu"] / r["gpu_float64"], r["numpy_cpu"] / r["gpu_float32"]
    rows.append(r)
    print({k: round(v, 4) for k, v in r.items()}, flush=True)
pd.DataFrame(rows).to_csv(HERE / "results" / "gpu_benchmark.csv", index=False)
