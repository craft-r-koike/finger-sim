"""時間の両端にも中点にも現れない重なり・体積反転、および独立な計算で上下界を調べる。"""

from math import comb

import numpy as np
import pytest

from fingersim.fem.pip import fold_bounds as static
from fingersim.fem.pip import fold_sweep as sweep
from fingersim.fem.pip import volume
from fingersim.fem.pip.constitutive import CORNERS


def square():
    return np.array([[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [-0.5, 0.5, 0.0]])


def trial(wall, skin, fan):
    if fan:
        wall = static.triangles(wall).reshape(2, 4, 3, 3).transpose(1, 0, 2, 3)
        skin = static.triangles(skin).reshape(2, 4, 3, 3).transpose(1, 0, 2, 3)
    else:
        wall, skin = wall[None], skin[None]
    return wall, skin


@pytest.mark.parametrize("fan", [False, True])
def test_moving_edge_crosses_between_frames_and_misses_midpoint(fan):
    x = square()
    a = x * 0.1
    w, q = trial(np.stack((a + [-2, 0, -0.001], a + [6, 0, -0.001])), np.stack((x, x)), fan)
    for t in (0.0, 0.5, 1.0):
        mesh = [(1 - t) * z[:, 0] + t * z[:, 1] for z in (w, q)]
        assert static.penetration(*mesh).upper_mm == 0
    assert sweep.penetration(w, q, max_depth=0).status == "unresolved"
    b = sweep.penetration(w, q)
    assert b.status == "exceeded" and 0.17 < b.time < 0.33
    assert b.lower_mm == pytest.approx(0.001) and b.upper_mm >= b.lower_mm
    assert sweep.penetration(w + [0, 0, 0.001], q).status == "within"


def test_swept_warp_and_direction_bound():
    p = square()
    y = p.copy()
    y[:, 2] = 0.2 * p[:, 0] * p[:, 1]
    a, b, _ = p.T
    x = np.stack((0.64 * a + 0.08 * b, -0.64 * a + 0.08 * b, np.full(4, -0.001)), axis=1)
    wall = np.stack((x + [0.0, 0.0, 0.01], x))[None]
    skin = np.stack((y, y))[None]
    r = sweep.penetration(wall, skin)
    assert r.status == "exceeded"
    assert r.lower_mm <= 0.00132 + 1e-12 <= r.upper_mm + 2e-12
    # 最後の静止面を直接計算して最大貫入と比較。
    assert static.penetration(wall[:, 1], skin[:, 1]).lower_mm == pytest.approx(0.00132)
    assert sweep.penetration(wall + [0.0, 0.0, 0.0013195], skin).status == "within"
    with pytest.raises(ValueError):
        sweep.penetration(wall, np.stack((y, y[::-1]))[None])
    with pytest.raises(ValueError):
        sweep.penetration(wall, skin, tol=0.0)


def weights(x, n):
    return np.array([comb(n, j) * x**j * (1 - x) ** (n - j) for j in range(n + 1)])


def test_polynomial_and_lower_distance_certificate_on_random_surfaces():
    rng = np.random.default_rng(796)
    for _ in range(50):
        shape = square()
        t, s, r = rng.random(3)
        skin = shape + rng.uniform(-0.13, 0.13, (1, 2, 4, 3))
        wall = 0.25 * shape + rng.uniform(-0.06, 0.06, (1, 2, 4, 3))
        data, vals = sweep.fields(wall, skin)
        target = (1 - t) * skin[:, 0] + t * skin[:, 1]
        side = (1 - t) * wall[:, 0] + t * wall[:, 1]
        y = np.array([[(1 - r) * (1 - s), r * (1 - s), r * s, (1 - r) * s]]) @ side[0]
        origin, inv, d, _ = static.frames(target)
        gap = static.corner_gaps((y - origin) @ inv[0], d)[0]
        u = np.einsum("i,j,k,ijkm->m", weights(t, 6), weights(s, 2), weights(r, 2), vals[0])
        assert u[:-2].min() > 0
        L, A, B, D = weights(t, 6) @ data[0]
        z = y[0] - origin[0]
        e, f, w, N = [a[0] for a in sweep.frame(target)[1:]]
        scale = np.linalg.norm(sweep.frame(skin.mean(1))[-1])
        assert L == pytest.approx(N @ N / scale**2)
        assert A == pytest.approx(-np.cross(f, w) @ N / scale**2)
        assert B == pytest.approx(-np.cross(w, e) @ N / scale**2)
        assert D == pytest.approx(N @ w / scale)
        assert u[-2] == pytest.approx(z @ N / scale, abs=1e-13)
        expected = ((z @ N) * (N @ w) - (np.cross(f, w) @ z) * (np.cross(w, e) @ z)) / scale**2
        assert u[-1] == pytest.approx(expected, abs=1e-13)
        hi = sweep.upper(data, vals)[0][0]
        assert hi >= -gap - 1e-12
        clipped = sweep.bound_projection(data, vals, np.array([hi]), 1.0e-6)
        tighter = sweep.bound_projection(data, vals, np.array([hi]), 1.0e-6, implicit=True)
        assert hi >= clipped[0] >= tighter[0] >= -gap - 1.0e-12


def test_volume_crosses_twice_with_positive_midpoint_and_endpoints():
    # x, y の向きが t=0.2、0.3 で順に反転。det は (t−0.2)(t−0.3)。
    X = CORNERS.astype(float)[None]
    ref = volume.determinants(X)[0]
    start, end = X * [-0.2, -0.3, 1], X * [0.8, 0.7, 1]
    for t in (0.0, 0.5, 1.0):
        assert volume.bound(ref, volume.determinants((1 - t) * start + t * end)[0]).lower > 0
    assert sweep.jacobian_lower(ref, start, end) < 0
    assert sweep.jacobian_lower(ref, X, X * 1.3) == pytest.approx(1.0)
    # 回転 150° の補間。時間係数が負でも実際の極小値は正。
    a = np.deg2rad(150)
    end = X @ np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
    with pytest.raises(RuntimeError, match="増分"):
        sweep.jacobian_lower(ref, X, end, max_depth=0)
    lower = sweep.jacobian_lower(ref, X, end)
    assert 0 < lower <= np.cos(a / 2) ** 2 + 1e-12


def increment_tool():
    import runpy
    from pathlib import Path

    return runpy.run_path(str(Path(__file__).parents[1] / "tools/check-pip-fold-increments.py"))


def test_replacing_an_increment_preserves_the_complete_work_path():
    tool = increment_tool()
    p = np.array([0.0, 1.0, 2.0, 3.0])[:, None, None] * np.array([[[1.0, 0.0, 0.0]]])
    times = np.array([0.0, 0.5, 1.0])
    middle = tool["portion"](p, 2, times)
    old = np.array([0.0, 0.5, 3.0, 9.5])
    rows = [dict(cut_work_N_mm=x, p2_work_N_mm=0.0, wall_work_N_mm=0.0, energy_N_mm=x) for x in old]
    none = (middle, np.zeros_like(middle))
    patch = [(middle, middle**2), none, none]
    history, fractions = tool["balance"](rows, {2: (times, [0.5, 1.3125, 3.0], patch)})
    assert len(history) == 5
    assert history[2]["fraction"] == 0.5
    assert history[2]["cut_error_N_mm"] == 0.0
    assert history[-1]["cut_work_N_mm"] == pytest.approx(9.375)
    np.testing.assert_allclose(fractions, 0.125 / 9.375)
    with pytest.raises(ValueError, match="仕事"):
        tool["balance"](rows, {2: (times, [0.5, 1.3125, 3.0], [(middle, 2 * middle**2), none, none])})
    with pytest.raises(ValueError, match="エネルギー"):
        tool["balance"](rows, {2: (times, [0.5, 1.3125, 3.01], patch)})


def test_increment_patch_requires_full_audit_and_includes_unresolved_cases():
    tool = increment_tool()
    id_fields = {"trial": "a", "source": "src", "positions_sha256": "sha"}
    trial = dict(**id_fields, accepted="True", contact_mode="edges")
    original = dict(
        **id_fields,
        hex_status="within",
        mixed_status="within",
        display_status="within",
        tendon_lower_J=0.8,
        support_lower_J=0.3,
        within="True",
    )
    rows = [dict(original, step=str(i)) for i in range(1, 6)]
    with pytest.raises(ValueError, match="必要な増分"):
        tool["intervals"](rows, trial, 6)
    rows[1].update(mixed_status="unresolved", within="False")
    rows[-1].update(hex_status="exceeded", within="False")
    assert tool["intervals"](rows, trial, 6) == [2, 5]
    with pytest.raises(ValueError, match="検査"):
        tool["intervals"](rows[:-1], trial, 6)
    with pytest.raises(ValueError, match="検査"):
        tool["intervals"](rows, dict(trial, accepted="False"), 6)
    rows[1].update(within="True")
    with pytest.raises(ValueError, match="記録"):
        tool["intervals"](rows, trial, 6)


def test_bernstein_bound_uses_only_points_above_the_actual_target():
    skin = square()
    a = 0.25 * skin + [0.55, 0, 0]
    # x>.5 の延長部分にのみ負の離隔がある。面の縁の値はゼロ。
    a[:, 2] = 0.5 - a[:, 0]
    wall, face = trial(np.stack((a, a)), np.stack((skin, skin)), False)
    assert sweep.penetration(wall, face, max_depth=0).status == "unresolved"
    passing = sweep.penetration(wall, face, max_depth=0, projected=True)
    assert passing.status == "within" and 0 < passing.upper_mm < 1.0e-8
    # 接触域の内側まで動かしたら必ず検出する。
    bad = sweep.penetration(wall - [0, 0, 1.0e-4], face, projected=True)
    assert bad.status == "exceeded" and bad.lower_mm > 1.0e-6


@pytest.mark.parametrize("fan", [True, False])
def test_projected_bound_detects_a_short_lived_crossing(fan):
    x = square()
    wall, face = trial(np.stack((x * 0.1 + [-2, 0, -0.001], x * 0.1 + [6, 0, -0.001])), np.stack((x, x)), fan)
    bad = sweep.penetration(wall, face, projected=True)
    assert bad.status == "exceeded" and bad.lower_mm == pytest.approx(0.001)
    assert 0.17 < bad.time < 0.33
    assert sweep.penetration(wall + [0, 0, 0.001], face, projected=True).status == "within"


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_curved_extension_is_outside_projection(sign):
    # z=0.12xy の双一次面。壁は投影域の外 x>0.5 でだけ面より低い。
    x = square()
    side = x * 0.25 + [0.55, 0.0, 0.0]
    for a in (x, side):
        a[:, 2] = sign * 0.12 * a[:, 0] * a[:, 1]
    side[:, 2] += 0.02 * (0.5 - side[:, 0])
    wall, face = trial(np.stack((side, side)), np.stack((x, x)), False)
    assert sweep.penetration(wall, face, max_depth=0, projected=True).status == "unresolved"
    ok = sweep.penetration(wall, face, max_depth=0, projected=True, implicit=True)
    assert ok.status == "within" and ok.upper_mm < 1.0e-8
    # 縁付近の僅かな食い込みを上界の変更で見逃さない。
    bad = sweep.penetration(wall - [0, 0, 2.0e-6], face, projected=True, implicit=True)
    assert bad.status == "exceeded" and 1.0e-6 < bad.lower_mm <= 2.000001e-6


def test_implicit_bound_falls_back_when_curvature_changes_sign():
    x = square()
    x[:, 2] = 0.12 * x[:, 0] * x[:, 1]
    wall, face = trial(np.stack((0.2 * x, 0.2 * x)), np.stack((x, x * [1.0, 1.0, -1.0])), False)
    data, vals = sweep.fields(wall, face)
    assert not sweep.implied(data, vals)[2][0]
    hi = sweep.upper(data, vals)[0]
    assert np.array_equal(
        sweep.bound_projection(data, vals, hi, 1.0e-6), sweep.bound_projection(data, vals, hi, 1.0e-6, implicit=True)
    )
