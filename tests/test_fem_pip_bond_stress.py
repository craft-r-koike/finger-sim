"""両組織の応力を同一の現在面で評価する診断の検算。"""

import numpy as np
import pytest

from fingersim.fem.pip.bond_stress import Interface, compare
from fingersim.fem.pip.geometry import rotate


def coupon():
    z, y, x = np.meshgrid([0.0, 0.11, 0.2, 0.51, 0.82], [0.0, 0.5, 1.0], [0.0, 1.0, 2.0, 3.0], indexing="ij")
    X = np.stack([x, y, z], -1).reshape(-1, 3)
    grid = np.arange(len(X)).reshape(z.shape)
    return X, grid[2:], grid[:3, :, 1:]


@pytest.mark.parametrize("order", (2, 4, 8))
def test_homogeneous_normal_load_and_shear(order):
    X, grid, support = coupon()
    trace = Interface(X, grid, support, "uniform", 6, order)
    x = X.copy()
    x[:, 0] += 0.1 * X[:, 2]
    x[:, 2] *= 0.8
    da, n, a, b = trace.vectors(x)
    assert da.sum() == pytest.approx(2)
    mu = 6 / (2 * 1.3)
    lam = 6 * 0.30 / (1.30 * 0.40)
    values = np.array([-mu * 0.1, 0, -(mu * (0.8**2 - 1) + lam * np.log(0.8)) / 0.8])
    np.testing.assert_allclose(n, np.broadcast_to([0, 0, -1], n.shape), atol=1e-12)
    np.testing.assert_allclose(a, np.broadcast_to(values, a.shape), atol=1e-12)
    np.testing.assert_allclose(b, a, atol=1e-12)
    r = compare(da, n, a, b, 2 * values)
    assert max(r[k] for k in ("rms_MPa", "tendon_error_N", "support_error_N", "relative")) < 1e-12
    da2, n2, a2, b2 = trace.vectors(rotate(x, 57) + [4, -1, 2])
    for result, v in ((n2, n), (a2, a), (b2, b)):
        np.testing.assert_allclose(result, rotate(v, 57), atol=1e-12)
    np.testing.assert_allclose(da2, da, atol=1e-12)


def test_incompatible_gradients_and_opposite_modulus():
    X, grid, support = coupon()
    trace = Interface(X, grid, support, "uniform", 12, 4)
    x = X.copy()
    x[:, 2] *= 0.8
    da, n, a, b = trace.vectors(x)
    np.testing.assert_allclose(2 * a, b, atol=1e-12)
    forces = (da[..., None] * b).sum((0, 1))
    r = compare(da, n, a, b, forces)
    assert r["relative"] == pytest.approx(np.sqrt(2 / 5))
    assert r["shear_MPa"] < 1e-13
    assert r["support_error_N"] < 1e-13
    assert r["tendon_error_N"] == pytest.approx(r["resultant_jump_N"])
    x[grid[1:, :, 1:], 0] += 0.1
    da, n, a, b = trace.vectors(x)
    r = compare(da, n, a, b, forces)
    assert r["shear_MPa"] > 0.1
    assert r["rms_MPa"] ** 2 == pytest.approx(r["normal_MPa"] ** 2 + r["shear_MPa"] ** 2)


def test_patch_profiles_and_checks():
    X, grid, support = coupon()
    a = Interface(X, grid, support, "soft_rim", 6, 4)
    b = Interface(X, grid, support, "stiff_rim", 6, 4)
    c = Interface(X, grid, support, "proportional", 6, 4)
    np.testing.assert_allclose(a.support.scale + b.support.scale, 2)
    np.testing.assert_allclose(c.support.scale, 1)
    with pytest.raises(ValueError):
        Interface(X, grid, support[:, ::-1], "uniform", 6, 4)
    with pytest.raises(ValueError):
        a.vectors(X * [1, 1, -1])


def test_only_one_side_uses_a_tension_fiber():
    X, grid, support = coupon()
    # 線維方向と面法線は直交するため、面張力の法線成分に線維の寄与はない。
    trace = Interface(X, grid, support, "uniform", 6, 4)
    x = X * [1.15, 1, 1]
    _, _, a, b = trace.vectors(x)
    np.testing.assert_allclose(a, b, atol=1e-11)
    assert (trace.tendon.stress(x)[..., 0, 0] > trace.support.stress(x)[..., 0, 0]).all()


@pytest.mark.parametrize("angle", [0.0, 77.0, -130.0])
def test_normal_image_is_not_the_oblique_material_edge(angle):
    from fingersim.fem.pip.bond_stress import deformation_components
    from fingersim.fem.pip.constitutive import CORNERS

    X = (CORNERS + 1) * 0.5
    X[:, 0] += 0.4 * X[:, 2]
    F = np.array([[1.2, 0.3, 0.7], [0, 0.85, -0.4], [0, 0, 0.36]])
    x = rotate(X @ F.T, angle) + [6, 2, -3]
    result = deformation_components(X, x, np.array([0.11, 0.5, 1.0]))
    assert result["area"] == pytest.approx(1.2 * 0.85)
    assert result["axial_shear"] == pytest.approx(0.7)
    assert result["transverse_shear"] == pytest.approx(-0.4)
    assert result["planar_shear"] == pytest.approx(0.3)
    s = np.linalg.norm(F[:, 2])
    assert result["normal_stretch"] == pytest.approx(s)
    assert result["alignment"] == pytest.approx(0.36 / s)
    assert result["thickness"] == pytest.approx(0.36)
    assert result["J"] == pytest.approx(1.2 * 0.85 * 0.36)
    assert result["edge_stretch"] != pytest.approx(result["normal_stretch"])


def test_shared_surface_cannot_be_assumed_to_share_volume_strain():
    from fingersim.fem.pip.bond_stress import deformation_components, elements

    X, g, m = coupon()
    x = X.copy()
    x[:, 2] = np.where(x[:, 2] > 0.2, 0.1 + 1.1 * (x[:, 2] - 0.2), x[:, 2] * 0.5)
    x[:, 0] += np.minimum(X[:, 2] - 0.2, 0)
    values = []
    for cells, side in ((elements(m)[-1], 1), (elements(g)[0, :, 1:], 0)):
        values.append(deformation_components(X[cells], x[cells], [0.52, 0.375, side]))
    np.testing.assert_allclose(values[0]["area"], values[1]["area"])
    np.testing.assert_allclose(values[0]["J"], 0.5)
    np.testing.assert_allclose(values[1]["J"], 1.1)
    np.testing.assert_allclose(values[0]["axial_shear"], 1.0)
    np.testing.assert_allclose(values[1]["axial_shear"], 0.0, atol=1e-14)


def test_thickness_reversal_is_not_a_stretch():
    from fingersim.fem.pip.bond_stress import deformation_components
    from fingersim.fem.pip.constitutive import CORNERS

    x = CORNERS * [1, 1, -1]
    q = deformation_components(CORNERS, x, [0, 1, 1])
    assert q["J"] == -1 and q["alignment"] == -1
    with pytest.raises(ValueError, match="ヤコビアン"):
        deformation_components(x, CORNERS, [0, 0, 0])
    with pytest.raises(ValueError):
        deformation_components(CORNERS, x, [-0.1, 0, 1])


def test_gradient_report_checks_both_sides_and_keeps_one_sided_limits(tmp_path):
    import csv
    import runpy
    from pathlib import Path

    pytest.importorskip("scipy")
    here = Path(__file__).parents[1] / "tools"
    calc = runpy.run_path(str(here / "check-pip-attachment-gradient.py"))
    view = runpy.run_path(str(here / "render-pip-gradient.py"))
    X, g, m = coupon()
    x = X.copy()
    x[:, 2] = np.where(X[:, 2] > 0.2, 0.1 + 1.1 * (X[:, 2] - 0.2), X[:, 2] * 0.5)
    x[:, 0] += np.minimum(X[:, 2] - 0.2, 0)
    head = dict(
        model="local",
        job="</script>",
        wall_transverse=0,
        source="a" * 64,
        accepted=True,
        profile="proximal",
        grade="bone",
        rule="gauss4",
        width=1,
        length=4,
        layers=2,
        support=2,
    )
    row = dict(step=60, angle_deg=90, phase="flexion", bond_min_lower_J=0.5, bond_min_upper_J=0.5)

    def sample(y):
        return next(calc["analyze"](X[m], X[g], [(row, x[m], y)], head, [0, 0.5, 1], local=True, full=True))

    summary, points = sample(x[g])
    with pytest.raises(ValueError, match="現在面"):
        sample(x[g] + 0.001)

    def write(tag, rows):
        with (tmp_path / f"gradient-{tag}.csv").open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    write("minima", [summary])
    write("rim", points)
    (result,) = view["load"](tmp_path)
    assert set(view["components"]).isdisjoint(view["levels"])
    assert result["settings"]["wall_transverse"] == 0 and summary["transverse"] == pytest.approx(1)
    (f,) = result["frames"]
    assert f["lower"] == pytest.approx(0.5)
    assert [p[0] for p in f["edge"]] == [0, 0.5, 0.5, 1]
    np.testing.assert_allclose([p[1] * p[2] * p[-1] for p in f["edge"]], 1.1)
    view["render"]([tmp_path], tmp_path / "view")
    html = (tmp_path / "view/index.html").read_text()
    assert '"job":"</script>' not in html and r"\u003c/script>" in html
    with pytest.raises(ValueError, match="重複"):
        view["render"]([tmp_path] * 2, tmp_path / "duplicate")
    for bad in (
        points[:-1],
        points + [points[0]],
        [points[0] | dict(tendon_J=0.5), *points[1:]],
        [points[0] | dict(grade="constant"), *points[1:]],
    ):
        write("rim", bad)
        with pytest.raises(ValueError):
            view["load"](tmp_path)
    write("rim", points)
    for diff in (dict(rim_J=0.6), dict(lower_J=0.49), dict(rim_from_cell=0), dict(mandatory=False), dict(tilt_deg=30)):
        write("minima", [summary | diff])
        with pytest.raises(ValueError):
            view["load"](tmp_path)
