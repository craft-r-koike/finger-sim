"""一般の面での荷重の再配分を、解析的な接触圧力で検算する。"""

import json
import runpy
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fingersim.fem import worker
from fingersim.fem.pip import pressure

ops = runpy.run_path(str(Path(__file__).parents[1] / "tools/check-pip-offset.py"))
cpp = pytest.mark.skipif(not shutil.which("c++"), reason="C++17 が必要です")


def test_match_load_accounts_for_contact_loss_without_expanding_support():
    g = np.array([0.02, 0.09, 0.1, 0.2])
    a = np.array([0.01, 0.02, 0.01, 0.02])
    k = np.array([4.0, 2.0, 3.0, 6.0])
    for x in (0.0, 0.01, 0.02, 0.081, 0.09, 0.1, 0.19):
        p = k * np.maximum(g - x, 0)
        y, s = pressure.match_normal_load(a, g * k, k, float((p * a).sum()))
        assert y == pytest.approx(x)
        np.testing.assert_allclose(s, p, rtol=1e-11, atol=1e-13)
        r = pressure.match_normal_load(a[::-1], (g * k)[::-1], k[::-1], float((p * a).sum()))
        if x:
            assert r[0] == pytest.approx(y)
    assert pressure.match_normal_load(a, g * k, k, 1.0) is None
    for values in ((a, g, k, 0), (a, g, k, np.nan), (a, -g, k, 1.0), (a, g, k[:2], 1.0), (a, g, 0 * k, 1.0)):
        with pytest.raises(ValueError):
            pressure.match_normal_load(*values)


def plane():
    return np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]])


@cpp
def test_tilted_plane_keeps_pressure_area_and_moments_when_matching_load():
    # 貫入 g=.04(1-x)、主面は単位正方形。接触圧 10g の合力 .2 N。
    # 係数を 20 にし .02 引くと [0,.5] が荷重を担い、合力 .1 N、面平均 .2。
    a = plane()
    u = a[0].copy()
    u[:, 2] = -0.04 * (1 - u[:, 0])
    t = u[[[3, 2, 1], [3, 1, 0]]]
    for n in (1, 2, 4):
        pts = ops["projection"](a, t, np.array([10.0]), 1.0, 8, n)
        raw, fixed, guess = ops["matched"](1, pts, 0.1)
        if n == 1:
            # 元の積分点だけでは正部を取る位置が区間内に入り、合力一致でも離隔量がずれる。
            assert abs(guess - 0.02) > 1.0e-6
            assert abs(fixed[0, 4] - 0.08 / 3) > 1.0e-6
        first, new, shift, count = ops["fit_shift"](a, t, np.array([10.0]), 1.0, 8, n, 0.1, guess)
        assert 1 <= count <= 48
        np.testing.assert_allclose(first[:, [0, 1, 4]], raw[:, [0, 1, 4]], atol=2e-12)
        assert shift == pytest.approx(0.02, abs=1e-12)
        np.testing.assert_allclose(first[0, [0, 1, 4]], [1.0, 0.2, 0.16 / 3], rtol=1e-10)
        np.testing.assert_allclose(new[0, [0, 1, 4]], [0.5, 0.1, 0.08 / 3], rtol=1e-10)
        assert pressure.pressure_moments(new)["p95_MPa"] == pytest.approx(0.2)


@cpp
def test_two_sided_area_is_only_counted_once_for_mismatched_partitions():
    a = ops["subfaces"](plane(), 2)
    b = plane()[:, ::-1] - [0, 0, 0.003]
    for n in (1, 2, 4):
        points = ops["projection"](a, b, np.full(len(a), 100.0), 1.0, 4, n)
        _, fixed, guess = ops["matched"](4, points, 0.3)
        first, new, shift, _ = ops["fit_shift"](a, b, np.full(len(a), 100.0), 1.0, 4, n, 0.3, guess)
        np.testing.assert_allclose(fixed, new, atol=1e-12)
        assert ops["fit_shift"](a, b, np.full(len(a), 100.0), 1.0, 4, n, 0.7, None)[1] is None
        assert shift == pytest.approx(0.0015)
        for t in (new, first):
            np.testing.assert_allclose(t[:, 0], 0.25)
            np.testing.assert_allclose(t[:, 1], 0.075)
            assert pressure.pressure_moments(t)["p95_MPa"] == pytest.approx(0.3)
        _, new, shift = ops["matched"](4, points, 0.7)
        assert new is None and shift is None
    with pytest.raises(ValueError):
        ops["projection"](a, b, np.arange(1, 5.0), 1.0, 4, 1)


def test_evidence_requires_matching_source_and_trial_hash(tmp_path):
    src = SimpleNamespace(deck=SimpleNamespace(case=SimpleNamespace(key="k")), row={"xplt_sha256": "x"})
    rows = tmp_path / "loop-trials.csv"
    rows.write_text("trial,source,accepted\na,digest,True\n")
    meta = tmp_path / "loop.json"
    data = dict(parent="k", xplt="x", files={rows.name: worker.digest(rows)}, trials={"a": "digest"})
    meta.write_text(json.dumps(data))
    assert ops["cases"](tmp_path, src) == {("a", "digest"): "True"}
    for edit in (dict(xplt="z"), dict(trials={}), dict(files={}), dict(parent="other")):
        meta.write_text(json.dumps(data | edit))
        with pytest.raises(ValueError):
            ops["cases"](tmp_path, src)
