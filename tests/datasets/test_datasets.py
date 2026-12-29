"""Synthetic generator and the hydraulic loader (on synthetic files in the UCI layout)."""

import numpy as np
import pandas as pd
import pytest

from qualml.datasets import HYDRAULIC_SENSORS, load_hydraulic, make_runs, make_shift_stream


def test_shift_stream_shapes_and_shift():
    r = make_shift_stream(n_phase1=200, n_stream=4000, p=3, fault_start=1000, shift=2.0, seed=0)
    assert r.phase1.shape == (200, 3) and r.stream.shape == (4000, 3)
    pre = r.stream.iloc[:1000]["x1"].mean()
    post = r.stream.iloc[1000:]["x1"].mean()
    assert post - pre == pytest.approx(2.0, abs=0.15)
    assert r.stream.iloc[1000:]["x2"].mean() == pytest.approx(0.0, abs=0.1)


def test_correlation_and_autocorrelation():
    r = make_shift_stream(
        n_phase1=20_000, n_stream=10, p=2, fault_start=None, corr=0.7, phi=0.8, seed=1
    )
    x = r.phase1.to_numpy()
    assert np.corrcoef(x.T)[0, 1] == pytest.approx(0.7, abs=0.05)
    assert np.corrcoef(x[1:, 0], x[:-1, 0])[0, 1] == pytest.approx(0.8, abs=0.03)
    assert x[:, 0].std() == pytest.approx(1.0, abs=0.06)


def test_make_runs_labels_and_independence():
    runs = make_runs(3, seed=2, n_phase1=50, n_stream=20, fault_start=5)
    assert [r.label for r in runs] == ["run_0", "run_1", "run_2"]
    assert not np.allclose(runs[0].stream, runs[1].stream)
    with pytest.raises(ValueError):
        make_shift_stream(n_stream=10, fault_start=10)


def _write_fake_hydraulic(root, cycles=4, sensors=("PS1", "TS1", "FS1")):
    rng = np.random.default_rng(0)
    prof = np.column_stack(
        [
            np.full(cycles, 100),
            np.full(cycles, 100),
            np.zeros(cycles),
            np.full(cycles, 130),
            np.zeros(cycles),
        ]
    )
    np.savetxt(root / "profile.txt", prof, delimiter="\t", fmt="%g")
    mats = {}
    for s in sensors:
        width = HYDRAULIC_SENSORS[s][2] * 60
        M = rng.normal(100, 1, size=(cycles, width))
        np.savetxt(root / f"{s}.txt", M, delimiter="\t", fmt="%.4f")
        mats[s] = np.loadtxt(root / f"{s}.txt", delimiter="\t")
    return mats


def test_load_hydraulic_on_files_in_the_published_layout(tmp_path):
    sub = tmp_path / "unzipped"
    sub.mkdir()
    mats = _write_fake_hydraulic(sub)
    feats, cond = load_hydraulic(tmp_path, sensors=["PS1", "TS1", "FS1"], stats=("mean", "std"))
    assert feats.shape == (4, 6)
    assert list(cond.columns) == ["cooler", "valve", "pump_leakage", "accumulator", "stable"]
    assert cond.index.name == "cycle" and list(cond.index) == [1, 2, 3, 4]
    assert feats["PS1_mean"].to_numpy() == pytest.approx(mats["PS1"].mean(axis=1))
    assert feats["TS1_std"].to_numpy() == pytest.approx(mats["TS1"].std(axis=1, ddof=1))
    assert isinstance(feats, pd.DataFrame)


def test_load_hydraulic_checks_widths_and_missing_data(tmp_path):
    _write_fake_hydraulic(tmp_path)
    np.savetxt(tmp_path / "TS1.txt", np.ones((4, 59)), delimiter="\t")
    with pytest.raises(ValueError, match="expected 4 x 60"):
        load_hydraulic(tmp_path, sensors=["TS1"])
    with pytest.raises(FileNotFoundError):
        load_hydraulic(tmp_path / "nowhere")
    with pytest.raises(ValueError, match="unknown sensors"):
        load_hydraulic(tmp_path, sensors=["XX9"])
