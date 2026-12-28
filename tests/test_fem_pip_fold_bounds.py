"""二次のねじれを含む壁の投影と、面内を含めた監査。"""

import runpy
from pathlib import Path

import numpy as np
import pytest

from fingersim.fem.pip import fold_bounds as bounds


def square():
    return np.array([[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [-0.5, 0.5, 0.0]])


@pytest.mark.parametrize("side_fan", (False, True))
@pytest.mark.parametrize("face_fan", (False, True))
def test_mixed_check_measures_true_depth_and_does_not_extrapolate(side_fan, face_fan):
    wall = square()[None] * 0.5 - [0, 0, 0.02]
    wall = np.vstack((wall, wall + [1, 0, -10]))
    tendon = square()[None]
    if side_fan:
        wall = bounds.triangles(wall)
    if face_fan:
        tendon = bounds.triangles(tendon)
    b = bounds.penetration(wall, tendon)
    assert b.status == "exceeded" and b.lower_mm == pytest.approx(0.02) and b.upper_mm - b.lower_mm < 1e-7
    assert b.side < (4 if side_fan else 1)
    assert bounds.penetration(wall + [3, 0, 0], tendon).status == "within"
    assert bounds.penetration(wall + [0, 0, 0.02], tendon).status == "within"


def test_warped_surface_misses_on_all_four_corners_and_has_an_interior_maximum():
    # 腱面 z=0.2xy。等高線を斜めに横切る細い長方形の縁の途中で最も深くなる。
    t = square()
    t[:, 2] = 0.2 * t[:, 0] * t[:, 1]
    u, v, _ = square().T
    p = np.stack((0.64 * u + 0.08 * v, -0.64 * u + 0.08 * v, np.full(4, -0.001)), axis=1)
    assert (p[:, 2] > 0.2 * p[:, 0] * p[:, 1]).all()
    result = bounds.penetration(p[None], t[None])
    assert result.lower_mm == pytest.approx(0.00132)
    assert 0 <= result.upper_mm - result.lower_mm < 1e-7
    assert result.depth >= 1 and result.status == "exceeded"
    assert bounds.penetration(p[None], t[None], max_depth=0).status == "unresolved"
    assert bounds.penetration(p[None], t[None], max_count=1).status == "unresolved"


def test_nonlinear_inverse_and_bernstein_bound_on_skew_coordinates():
    rng = np.random.default_rng(59)
    for _ in range(100):
        warp = rng.uniform(-0.8, 0.8, 3)
        p = square()
        t = p + (p[:, 0] * p[:, 1])[:, None] * warp
        center, inverse, delta, _ = bounds.frames(t[None])
        np.testing.assert_allclose(delta[0], warp, atol=1e-14)
        a, b = rng.uniform(-0.5, 0.5, (2, 70))
        h = rng.uniform(-0.1, 0.1, len(a))
        pos = (np.stack((a, b, h), axis=1) + (a * b)[:, None] * warp - center) @ inverse[0]
        np.testing.assert_allclose(bounds.corner_gaps(pos, delta.repeat(len(h), axis=0)), h, atol=1e-13)
        # 壁のねじれも独立に変える。
        w = square() * 0.45 + rng.uniform(-0.04, 0.04, (4, 3))
        lower = bounds.lower_gap(w[None], delta)[0]
        weights = (1 + 4 * a[:, None] * p[:, 0]) * (1 + 4 * b[:, None] * p[:, 1]) / 4
        dense = bounds.corner_gaps(weights @ w, delta.repeat(len(a), axis=0))
        assert lower <= dense.min() + 1e-12


def test_rejects_invalid_or_multiply_projected_face():
    x = square()
    for bad in (x * 0, x * np.nan, x[[1, 0, 2, 3]]):
        with pytest.raises(ValueError):
            bounds.penetration(x[None], bad[None])
    with pytest.raises(ValueError):
        bounds.penetration(x[None], x[None], tol=0)


def test_summarizer_rejects_unresolved_proof_and_keeps_every_pose(monkeypatch):
    api = runpy.run_path(str(Path(__file__).parents[1] / "tools/summarize-pip-fold.py"))
    vals = iter(["within", "unresolved"])
    monkeypatch.setattr(bounds, "inspect", lambda *a: {"hex": bounds.Bound(0.0, 1e-5, next(vals), 50, 4, -1, -1)})
    report = {
        "conditions": {"columns": 2},
        "violations": [],
        "original_violations": ["mutual_mm"],
        "hashes": {"positions.npy": "x", "multipliers.npy": "y"},
        "full_cycle": False,
    }
    history = [
        dict(
            step=i,
            angle_deg=10 * i,
            active_constraints=i,
            wall_resultant_N=0.003,
            mutual_mm=0.0,
            before_mutual_mm=-0.3,
            central_min_lower_J=0.7,
            bond_min_lower_J=0.3,
            support_min_J=0.4,
        )
        for i in range(2)
    ]
    review = api["api"]["review"](report, history, [None, None], None, None)
    r = api["summarize"](review, history, "fixture")
    assert report["violations"] == [] and review["violations"] == ["hex_bound_unresolved"]
    assert r["active"] == 1 and r["poses"] == 2 and not r["accepted"]
    assert r["max_abs_hex_bound_upper_mm"] == 1e-5
    assert r["before_violations"] == "mutual_mm" and r["sampled_violations"] == ""
    assert history[0]["hex_bound_status"] == "within" and history[1]["hex_bound_status"] == "unresolved"


def test_extra_intervals_do_not_reclassify_a_small_physical_overlap(monkeypatch):
    tool = runpy.run_path(str(Path(__file__).parents[1] / "tools/check-pip-rim-aligned.py"))
    skin = square()[None]
    p = skin * 0.5
    monkeypatch.setattr(bounds, "faces", lambda *args: (p, skin))
    p[:, :, 2] = -2e-7
    data = list(tool["contact_intervals"](None, None, None, 1))
    assert {r["surface"] for r in data} == {"hex", "mixed", "display"}
    for r in data:
        assert r["detail_status"] == "exceeded"
        assert r["upper_mm"] <= 1e-6
        assert r["detail_lower_mm"] == pytest.approx(2e-7)
        assert r["detail_upper_mm"] >= r["detail_lower_mm"]
    p[:, :, 2] = -2e-6
    with pytest.raises(ValueError, match="許容値"):
        list(tool["contact_intervals"](None, None, None, 1))


def test_tighter_contact_measurement_requires_verified_solution(monkeypatch):
    from dataclasses import replace

    tool = runpy.run_path(str(Path(__file__).parents[1] / "tools/check-pip-rim-aligned.py"))
    skin = square()[None]
    monkeypatch.setattr(bounds, "faces", lambda *args: (skin, skin))
    b = bounds.penetration(skin, skin)
    monkeypatch.setattr(
        bounds, "penetration", lambda a, bp, **opts: replace(b, lower_mm=1e-7, upper_mm=1e-7) if opts else b
    )
    with pytest.raises(ValueError, match="交わりません"):
        list(tool["contact_intervals"](None, None, None, 1))


def test_retry_detailed_measurement_keeps_the_same_tolerance(monkeypatch):
    from dataclasses import replace

    tool = runpy.run_path(str(Path(__file__).parents[1] / "tools/check-pip-rim-aligned.py"))
    skin = square()[None]
    monkeypatch.setattr(bounds, "faces", lambda *args: (skin, skin))
    b = bounds.penetration(skin, skin)
    counts = []

    def refine(a, bp, **kwargs):
        if not kwargs:
            return b
        assert kwargs["tol"] == 1e-8 and kwargs["accuracy"] == 1e-9
        counts.append(kwargs["max_count"])
        if kwargs["max_count"] == 400000:
            return replace(b, status="unresolved", upper_mm=1.2e-8)
        return replace(b, status="within", upper_mm=9.9e-9)

    monkeypatch.setattr(bounds, "penetration", refine)
    assert [r["detail_status"] for r in tool["contact_intervals"](None, None, None, 1)] == ["within"] * 3
    assert counts == [400000, 1600000] * 3
