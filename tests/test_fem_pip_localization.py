"""中央索の厚さ分割と積分点の位置を独立に変える既知解。"""

import csv
from dataclasses import replace

import numpy as np
import pytest

from fingersim.fem.pip.localization import CORNERS, Band, Probe, compare, load_comparison, sample_positions
from fingersim.fem.pip.model import PipCase


def block(layers, *, spacing="uniform", stretch=0.0, curvature=0.0):
    c = PipCase(solid_layers=layers, layer_spacing=spacing)
    nodes = (CORNERS + 1) / 2
    X = np.repeat(nodes[None, None, None], layers, axis=0)
    t = c.thickness_coordinates
    X[:, 0, 0, :, 2] = t[:-1, None] + nodes[:, 2] * np.diff(t)[:, None]
    # u_x = e*x + k*x*z gives J = 1 + e + k*z exactly on any layered grid.
    u = np.zeros_like(X)
    u[..., 0] = X[..., 0] * (stretch + curvature * X[..., 2])
    return Band(
        c,
        str(layers),
        X,
        np.stack([u * 0, u]),
        (0, 1, (10.0, 0.3, 30.0)),
        [("preload", 0.0, 0), ("flexion", 90.0, 100)],
    )


@pytest.mark.parametrize("graded", [True, False])
def test_matches_material_points_and_exact_jacobian(graded):
    a = block(4, stretch=0.04, curvature=-0.2)
    b = block(4 if graded else 8, spacing="graded" if graded else "uniform", stretch=0.04, curvature=-0.2)
    for source, target in [(a, b), (b, a)]:
        p = Probe(source, target)
        r = Probe(target, target)
        np.testing.assert_allclose(p.position, r.position, atol=1e-14)
        np.testing.assert_allclose(p.t, p.position[:, 0, 0, 2], atol=1e-14)
        np.testing.assert_allclose(p.fields(1)["minimum_J"], 1.04 - 0.2 * p.t, atol=1e-13)
    rows = list(compare(a, b, axis="layer_spacing" if graded else "solid_layers"))
    for r in rows:
        assert r["field_change"] == pytest.approx(0, abs=1e-13)
        assert r["difference"] == pytest.approx(r["position_change"], abs=1e-13)
        assert r["first_at_second_peak"] == pytest.approx(r["bb"], abs=1e-13)
    j = next(r for r in rows if r["phase"] == "flexion" and r["quantity"] == "minimum_J")
    assert j["difference"] < 0
    assert j["first_from_top_mm"] == pytest.approx((1 - 1 / np.sqrt(3)) / 8)


def test_affine_change_is_independent_of_sampling_positions(tmp_path):
    rows = list(compare(block(2, stretch=0.01), block(4, stretch=0.03)))
    for r in rows:
        assert r["position_change"] == pytest.approx(0, abs=1e-13)
        assert r["field_change"] == pytest.approx(r["difference"], abs=1e-13)
    path = tmp_path / "fields.csv"

    def read(entries):
        with path.open("w", newline="") as f:
            out = csv.DictWriter(f, list(rows[0]))
            out.writeheader()
            out.writerows(entries)
        return load_comparison(path)

    assert read(rows)["minimum_J"][1]["field_change"] == pytest.approx(0.02)
    with pytest.raises(ValueError, match="効果"):
        read(rows[:-1] + [rows[-1] | dict(position_change=1.0)])
    with pytest.raises(ValueError, match="重複"):
        read(rows[:-1])
    with pytest.raises(ValueError, match="座標"):
        read([rows[0] | dict(first_fraction=1)] + rows[1:])


def test_rejects_different_reference_material_or_mismatched_time():
    a, b = block(2), block(4)
    with pytest.raises(ValueError, match="材料位置"):
        list(compare(a, replace(b, points=b.points + 1)))
    with pytest.raises(ValueError, match="層数"):
        list(compare(a, replace(b, material=(0, 1, (11.0, 0.3, 30.0)))))
    with pytest.raises(ValueError, match="姿勢"):
        list(compare(a, replace(b, states=[("flexion", 0, 0)])))
    with pytest.raises(ValueError, match="体積"):
        Probe(replace(a, points=a.points * [-1, 1, 1]), b)
    with pytest.raises(ValueError, match="層境界"):
        sample_positions([0, (1 - 1 / np.sqrt(3)) / 2, 1], [0, 1])
    for values in ([], [0, 0, 1], [0, 1.02], [0, np.nan, 1]):
        with pytest.raises(ValueError, match="厳密"):
            sample_positions(values, [0, 1])


def test_insertion_view_rechecks_full_output_and_separates_extreme_location(tmp_path):
    import json
    import runpy
    from pathlib import Path

    view = runpy.run_path(str(Path(__file__).parents[1] / "tools/render-pip-index.py"))["insertions"]
    a, b = (block(n, curvature=-0.2) for n in (2, 4))

    def complete(band):
        case = replace(band.case, angle=15)
        states = [
            (
                ("preload" if j < case.preload else "flexion" if j <= case.angles.argmax() else "extension"),
                float(angle),
                j,
            )
            for j, angle in enumerate(case.angles)
        ]
        motion = np.stack([band.motion[1] * (j / len(states)) for j in range(len(states))])
        return replace(band, case=case, motion=motion, states=states, digest=str(case.layers) * 64)

    def write(name, rows):
        p = tmp_path / name
        with p.open("w", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        return p

    a, b = map(complete, (a, b))
    both = list(compare(a, b))
    left, right = [], []
    trials = {}
    inputs = []
    for band, key, table in ((a, "aa", left), (b, "bb", right)):
        c = band.case
        t = trials[c.key] = dict(id=c.key, output=band.digest, status="completed")
        inputs.append(dict(case=c.input_parameters(), row=t))
        for phase, angle, step in band.states:
            values = {r["quantity"]: r[key] for r in both if r["first_step"] == step}
            table.append(
                dict(
                    id=c.key,
                    xplt_sha256=band.digest,
                    step=step,
                    phase=phase,
                    angle_deg=angle,
                    level=c.level,
                    mount=c.central_mount,
                    layers=c.layers,
                    region="near",
                    mean_axial_MPa=0.025,
                    **values,
                )
            )
    (tmp_path / "p02.json").write_text(json.dumps(dict(inputs=inputs)))
    pair = write("a.csv", left), write("b.csv", right), write("exchange.csv", both)

    def run(n=1):
        return view([pair] * n, [("a", tmp_path)], trials)

    (result,) = run()
    assert result["ids"] == (a.case.key, b.case.key)
    assert result["points"][0] == [0, 0.0] and result["points"][-1] == [1, 0.0]
    j = result["curves"]["minimum_J"]
    assert len(j["aa"]) == len(a.case.angles) - a.case.preload
    assert j["aa"][-1] != j["bb"][-1]
    assert j["field_change"][-1] == pytest.approx(0)
    assert j["position_change"][-1] == pytest.approx(j["bb"][-1] - j["aa"][-1])
    with pytest.raises(ValueError, match="重複"):
        run(2)
    trials[a.case.key]["status"] = "rejected"
    with pytest.raises(ValueError, match="元の試行"):
        run()
    trials[a.case.key]["status"] = "completed"
    for change, reason in [
        ({"xplt_sha256": "e" * 64}, "記録"),
        ({"phase": "flexion"}, "記録"),
        ({"peak_tensile_MPa": 1.23}, "極値"),
        ({"step": 110}, "姿勢"),
    ]:
        write("b.csv", [right[0] | change, *right[1:]])
        with pytest.raises(ValueError, match=reason):
            run()
