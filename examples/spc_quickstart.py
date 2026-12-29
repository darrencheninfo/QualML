"""Quick start for qualml.spc.

Run from the repository root:  python examples/spc_quickstart.py
Writes examples/output/xbar_r.png if matplotlib is installed.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from qualml import spc

rng = np.random.default_rng(2027)

# --- 1. X-bar/R with Phase I limits -------------------------------------------
# 30 subgroups of 5 diameters (mm). From subgroup 24 the mean shifts up by 0.6 process
# sigma (about 1.3 sigma of a subgroup mean):
# too small for the limits alone, the kind of shift the run rules exist to catch.
diam = rng.normal(74.000, 0.010, size=(30, 5))
diam[23:] += 0.006
df = pd.DataFrame({"sample": np.repeat(np.arange(1, 31), 5), "diameter": diam.ravel()})

res = spc.xbar_r(df, value="diameter", subgroup="sample", baseline=20, rules="nelson")
print(res.summary())
print()
print(res.limits.round(5).to_string())
print()
print(res.violations.to_string(index=False) if len(res.violations) else "no violations")
print(f"\nwithin-subgroup sigma estimate (R-bar/d2): {res.sigma_hat:.5f} mm")

# --- 2. p chart on the NIST/SEMATECH wafer data --------------------------------
fractions = [
    0.24,
    0.30,
    0.16,
    0.20,
    0.08,
    0.14,
    0.32,
    0.18,
    0.28,
    0.20,
    0.10,
    0.12,
    0.34,
    0.24,
    0.44,
    0.16,
    0.20,
    0.10,
    0.26,
    0.22,
    0.40,
    0.36,
    0.48,
    0.30,
    0.18,
    0.24,
    0.14,
    0.26,
    0.18,
    0.12,
]
defectives = [round(f * 50) for f in fractions]
p = spc.p_chart(defectives, 50, rules="western_electric")
print()
print(p.summary())

# --- 3. Checking a textbook example from summary statistics ---------------------
print()
for name, lim in spc.xbar_r_limits(xbarbar=74.001, rbar=0.023, n=5).items():
    print(f"{name}: LCL={lim.lcl:.4f}  CL={lim.cl:.4f}  UCL={lim.ucl:.4f}")

# --- 4. Optional plot ------------------------------------------------------------
try:
    import matplotlib

    matplotlib.use("Agg")
    out = Path(__file__).parent / "output"
    out.mkdir(exist_ok=True)
    res.plot().savefig(out / "xbar_r.png", dpi=120)
    print(f"\nsaved {out / 'xbar_r.png'}")
except ImportError:
    print("\n(matplotlib not installed; skipping the plot)")
