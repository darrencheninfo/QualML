"""Control chart constants against published tables and independent derivations.

Published 3-decimal values: Montgomery, D. C., Introduction to Statistical Quality
Control, Appendix VI (the same table appears in ASTM E2587 and the CQE Handbook).
"""

import math

import numpy as np
import pytest

from cqe_ml.spc import c4, chart_constants, constants_table, d2, d3

# n: {constant: published value}
PUBLISHED = {
    2: dict(
        A2=1.880,
        A3=2.659,
        B3=0.0,
        B4=3.267,
        B6=2.606,
        D1=0.0,
        D2=3.686,
        D3=0.0,
        D4=3.267,
        d2=1.128,
        d3=0.853,
        c4=0.7979,
    ),
    5: dict(A2=0.577, A3=1.427, B3=0.0, B4=2.089, D3=0.0, D4=2.114, d2=2.326, d3=0.864, c4=0.9400),
    7: dict(A2=0.419, A3=1.182, B3=0.118, B4=1.882, D3=0.076, D4=1.924, d2=2.704, c4=0.9594),
    10: dict(
        A2=0.308, A3=0.975, B3=0.284, B4=1.716, D3=0.223, D4=1.777, d2=3.078, d3=0.797, c4=0.9727
    ),
    25: dict(
        A2=0.153, A3=0.606, B3=0.565, B4=1.435, D3=0.459, D4=1.541, d2=3.931, d3=0.708, c4=0.9896
    ),
}


@pytest.mark.parametrize("n", sorted(PUBLISHED))
def test_constants_match_published_table(n):
    k = chart_constants(n)
    for name, published in PUBLISHED[n].items():
        decimals = 4 if name == "c4" else 3
        # half a unit in the last printed place, plus a hair for tables that round
        # from slightly different underlying digits (e.g. D4 at n=5 is 2.1145)
        tol = 0.5 * 10**-decimals + 1e-4
        assert k[name] == pytest.approx(published, abs=tol), (n, name, k[name])


def test_closed_forms_for_small_n():
    # Range of 2 normals: |X1 - X2| ~ half-normal with variance 2
    assert d2(2) == pytest.approx(2 / math.sqrt(math.pi), abs=1e-6)
    assert d3(2) == pytest.approx(math.sqrt(2 - 4 / math.pi), abs=2e-6)
    assert d2(3) == pytest.approx(3 / math.sqrt(math.pi), abs=1e-6)
    assert c4(2) == pytest.approx(math.sqrt(2 / math.pi), abs=1e-12)


def _phi(x):
    return 0.5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))


@pytest.mark.parametrize("n", [4, 8, 15, 25])
def test_stored_d2_d3_reproduce_by_integration(n):
    x = np.linspace(-9, 9, 2401)
    F = _phi(x)
    d2_num = np.trapezoid(1 - F**n - (1 - F) ** n, x)
    X, Y = F[:, None], F[None, :]
    g = 1 - Y**n - (1 - X) ** n + np.clip(Y - X, 0, None) ** n
    w = np.triu(np.ones_like(g))  # rows i (x) <= columns j (y)
    w[np.arange(len(x)), np.arange(len(x))] = 0.5
    w[0, :] *= 0.5
    inner = (g * w).sum(axis=0) * (x[1] - x[0])
    d3_num = math.sqrt(2 * np.trapezoid(inner, x) - d2_num**2)
    assert d2(n) == pytest.approx(d2_num, abs=1e-5)
    assert d3(n) == pytest.approx(d3_num, abs=2e-5)


def test_d2_by_simulation_sanity():
    rng = np.random.default_rng(7)
    sample = rng.standard_normal((200_000, 5))
    r = sample.max(axis=1) - sample.min(axis=1)
    assert r.mean() == pytest.approx(d2(5), abs=0.01)
    assert r.std() == pytest.approx(d3(5), abs=0.01)


def test_large_n_gives_s_constants_only():
    k = chart_constants(40)
    assert "A3" in k and "c4" in k and "A2" not in k
    with pytest.raises(ValueError):
        d2(26)
    with pytest.raises(ValueError):
        chart_constants(1)


def test_table_shape():
    t = constants_table()
    assert list(t.index) == list(range(2, 26))
    assert {"A2", "D4", "B4", "c4"} <= set(t.columns)
