"""連成主面の区画変更。反転面の方向、離隔と面積・荷重の保存も確認。"""

from __future__ import annotations

import runpy
from pathlib import Path

import numpy as np
import pytest

p = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "check-pip-partition.py"))


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("sub", [(2, 3), (3, 1), (1, 4), (1, 1)])
def test_rank_grid_order(reverse, sub):
    y, x = np.mgrid[0:3, 0:5]
    coords = np.stack((x, y, x * y * 0.1), axis=-1)
    ids = p["cp"]["pulley"]["quads"](np.arange(y.size).reshape(y.shape), reverse)
    patches = p["quad"]["split_quads"](coords.reshape(-1, 3)[ids], *sub)
    fine = p["mesh_order"](patches, (2, 4), sub, reverse)
    v, u = np.mgrid[0 : 2 * sub[0], 0 : 4 * sub[1]]
    v, u = (v + 0.5) / sub[0], (u + 0.5) / sub[1]
    np.testing.assert_allclose(fine.mean(axis=2), np.stack((u, v, u * v * 0.1), axis=-1))
    native = coords.reshape(-1, 3)[ids]
    np.testing.assert_allclose(
        fine.reshape(2, sub[0], 4, sub[1], 4, 3).mean(axis=(1, 3, 4)).reshape(-1, 3), native.mean(axis=1)
    )


@pytest.mark.parametrize("dim", [0, 1])
def test_rank_integral_and_contact(dim):
    field = np.array([[0, 0], [0.5, 0.5], [0, 0], [1, 3], [0, 0], [0, 0], [0, 0], [0, 0]], float)[:, None, :]
    if dim:
        field = field.transpose(1, 0, 2)
    z = list(p["ranks"](field, dim, 2, 4, np.array([[0.45, 0.55], [0.99, 3], [0, 0], [0, 0]])))
    assert [r["partition"] for r in z] == [1, 2, 4]
    assert [r["p95_MPa"] for r in z] == pytest.approx([3.5 / 1.5, 3, 3])
    assert [r["face_id"] for r in z] == [1, 2, 4]
    assert [r["active"] for r in z] == [1, 2, 2]
    for r in z:
        assert r["area_mm2"] == pytest.approx(1.5)
        assert r["normal_N"] == pytest.approx(3.5)
        assert r["integral_area_l1_mm2"] == pytest.approx(0.06)
        assert r["integral_load_l1_N"] == pytest.approx(0.05)
        assert r["native_integral_MPa"] == 3
    assert z[0]["delta_MPa"] is None and z[2]["delta_MPa"] == 0
    for r in p["ranks"](0 * field, dim, 2, 4, np.zeros((4, 2))):
        assert r["p95_MPa"] is None and r["face_id"] is None
        assert r["normal_N"] == r["area_mm2"] == r["active"] == 0


def test_bins_reject_non_nested():
    with pytest.raises(ValueError, match="入れ子"):
        p["bins"](np.zeros((5, 3, 2)), (2, 1))
    with pytest.raises(ValueError, match="分割数"):
        p["shape_at"]((2, 5), 1, 3)
    with pytest.raises(ValueError, match="保存"):
        list(p["ranks"](np.zeros((2, 4, 2)), 0, 1, 2, np.zeros((5, 2))))
    for n in (-1, 0, 6, 12):
        with pytest.raises(ValueError, match="べき乗"):
            p["steps"](n)


def test_compare_changes_only_one_axis_and_keeps_undefined_contacts():
    rows = []
    for n in (1, 2):
        for k in (1, 2, 4):
            for i in range(3):
                rows.append(
                    dict(
                        axis="fds_l",
                        order=4,
                        top=4,
                        source=str(n),
                        contact="fds_p2",
                        step=i,
                        phase="extension" if i == 2 else "flexion",
                        angle_deg=90 if i == 1 else 0,
                        native=n,
                        partition=k,
                        p95_MPa=n * 10 + k if i == 0 or (i == 1 and n == 2) else None,
                        native_integral_MPa=n * 11 if i == 0 or (i == 1 and n == 2) else None,
                        original_MPa=n * 11 + 0.1 if i == 0 else None,
                    )
                )
    output = list(p["curves"](rows))
    assert len(output) == 10
    (original,) = [r for r in output if r["kind"] == "original"]
    assert not original["original_ok"] and original["unmatched"] == 0 and original["common"] == 1
    assert original["max_abs"] == pytest.approx(11)
    for r in output:
        if r["kind"] == "original":
            continue
        assert r["original_ok"] is None
        if r["kind"] == "motion":
            assert r["unmatched"] == 1 and r["max_abs"] == 10
        if r["kind"] == "quadrature":
            assert r["max_abs"] == pytest.approx(0.1)
        if r["kind"] == "partition":
            assert r["max_abs"] == r["second_partition"] // 2 and not r["unmatched"]
    with pytest.raises(ValueError, match="欠落"):
        list(p["curves"](rows[:-1]))
    with pytest.raises(ValueError, match="複数回"):
        list(p["curves"](rows + rows[:1]))
    with pytest.raises(ValueError, match="位相"):
        list(p["curves"]([*rows[:-1], dict(rows[-1], angle_deg=1)]))


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("bones", [False, True])
def test_graded_stripes_exact_recovery(reverse, bones):
    n, top = 4, 64
    rng = np.random.default_rng(113)
    arms = 2 if bones else 1
    root = rng.normal(size=(arms, 7, 5, 3))
    fine = p["edge_spacing"].prolong(root, 1, n)
    counts = p["stripe_counts"](6 * n * arms, n, top, bones)
    ids = p["cp"]["pulley"]["quads"](np.arange(fine[0].size // 3).reshape(fine.shape[1:3]), reverse)
    q = np.concatenate([m.reshape(-1, 3)[ids] for m in fine]).reshape(len(counts), 4, 4, 3)
    result = p["stripes"](q, counts, reverse)
    ids0 = p["cp"]["pulley"]["quads"](np.arange(root[0].size // 3).reshape(root.shape[1:3]), reverse)
    base = np.concatenate([m.reshape(-1, 3)[ids0] for m in root])
    uniform = p["mesh_order"](p["quad"]["split_quads"](base, top, 1), (6 * arms, 4), (top, 1), reverse)
    np.testing.assert_allclose(result.reshape(uniform.shape), uniform, atol=2e-15)
    field = rng.random((6 * top * arms, 4, 2))
    native = np.stack([a.sum(axis=0) for a in np.split(field, np.cumsum(counts)[:-1])]).reshape(-1, 2)
    ref = p["pressure_interval"](*native.T)
    for r in p["ranks"](field, 0, n, top, native, counts):
        assert r["native_integral_MPa"] == pytest.approx(ref["p95_MPa"])
        assert r["integral_load_l1_N"] < 1e-11 and r["integral_area_l1_mm2"] < 1e-11


def test_reject_inexact_striping():
    with pytest.raises(ValueError, match="三乗"):
        p["stripe_counts"](48, 8, 256, False)
    with pytest.raises(ValueError, match="不一致"):
        list(p["ranks"](np.zeros((2, 4, 2)), 0, 1, 2, np.zeros((4, 2)), np.array([1])))


def test_view_verifies_rank_area_pressure_gap_and_no_contact():
    reader = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "render-pip-partition.py"))
    measures = reader["measures"]
    frame = dict(
        original_MPa="3",
        native_integral_MPa="3",
        normal_N="1.5",
        area_mm2="0.5",
        sampled_gap_mm=".005",
        limit_mm=".01",
        sampled_gap_ok="True",
        contact="x",
        phase="extension",
        angle_deg="5",
        original_face="1",
        trial="d",
        source="q",
        native="1",
        integral_load_l1_N="0",
        integral_area_l1_mm2="0",
        active="1",
        rows="1",
        columns="1",
        face_area_mm2=".5",
        face_load_N="1.5",
        max_MPa="3",
        distance_to_low_mm2=".475",
        distance_to_high_mm2=".025",
        rank_margin_fraction=".05",
        x="0",
        y="0",
        face_id="1",
        p95_MPa="3",
        delta_MPa="",
    )
    fine = frame | dict(
        rows="2",
        active="2",
        face_area_mm2=".25",
        face_load_N="1",
        max_MPa="4",
        distance_to_low_mm2=".225",
        p95_MPa="4",
        delta_MPa="1",
        y="1",
        face_id="2",
    )
    original = dict(phase="extension", angle_deg="5", x_p95_MPa="3", x_normal_N="1.5", x_area_mm2=".5")
    shape = [(1, 1), (2, 1)]
    a = measures([frame, fine], shape, original)
    assert a[:5] == [3, 3, 0.5, 1.5, 0.5] and a[5][1] == [4, 2, 0.5, 0.05, 2, 1, 0, 4]
    for k, v in dict(
        active="0",
        delta_MPa="3",
        face_id="1",
        area_mm2="0",
        face_load_N="0.1",
        max_MPa="3",
        sampled_gap_ok="False",
        rank_margin_fraction=".1",
        distance_to_high_mm2=".001",
    ).items():
        with pytest.raises(ValueError):
            measures([frame, fine | {k: v}], shape, original)
    with pytest.raises(ValueError, match="積分"):
        measures([frame, fine], shape, original | dict(x_area_mm2=".45"))
    with pytest.raises(ValueError, match="区画の分割"):
        measures([frame, fine], shape[::-1], original)
    blank = frame | dict(
        normal_N="0",
        area_mm2="0",
        active="0",
        p95_MPa="",
        face_id="",
        native_integral_MPa="",
        original_face="",
        original_MPa="",
    )
    absent = original | dict(x_normal_N="0", x_area_mm2="0", x_p95_MPa="")
    assert measures([blank], None, absent)[-1] == [None]
    with pytest.raises(ValueError, match="離隔"):
        measures([blank | dict(face_id="1")], None, absent)


@pytest.mark.parametrize(
    "key,sides,reverse", [("fds_p2", (-1, 0), False), ("fds_radial_fdp", (-1,), True), ("fds_ulnar_fdp", (0,), True)]
)
def test_nonuniform_stripes_recover_same_physical_bins(key, sides, reverse):
    n, top = 2, 256
    root = np.random.default_rng(2).normal(size=(len(sides), 7, 4, 3))
    fine = np.vstack([p["edge_spacing"].refine_outer(x[None], n, s) for x, s in zip(root, sides, strict=True)])
    sizes = p["dyadic_counts"]((fine.shape[1] - 1) * len(sides), n, top, key)

    def quads(x):
        ids = p["cp"]["pulley"]["quads"](np.arange(x[0].size // 3).reshape(x.shape[1:3]), reverse)
        return np.concatenate([m.reshape(-1, 3)[ids] for m in x])

    result = p["stripes"](quads(fine).reshape(len(sizes), 3, 4, 3), sizes, reverse)
    expected = p["mesh_order"](p["quad"]["split_quads"](quads(root), top, 1), (6 * len(sides), 3), (top, 1), reverse)
    np.testing.assert_allclose(result.reshape(expected.shape), expected, atol=2e-15)
    field = np.random.default_rng(24).random((6 * top * len(sides), 3, 2))
    original = np.add.reduceat(field, np.cumsum(sizes) - sizes, axis=0).reshape(-1, 2)
    final = list(p["ranks"](field, 0, n, top, original, sizes, dyadic=True))
    assert final[0]["rows"] == 6 * len(sides)
    assert final[1]["native_integral_MPa"] == pytest.approx(p["pressure_interval"](*original.T)["p95_MPa"])
    assert final[-1]["p95_MPa"] == pytest.approx(p["pressure_interval"](*field.reshape(-1, 2).T)["p95_MPa"])
    with pytest.raises(ValueError):
        p["dyadic_counts"](len(sizes), n, 128, key)
    with pytest.raises(ValueError):
        list(p["ranks"](field, 0, n, top, original, sizes))
    assert p["native_steps"](8, "dyadic") == [2, 4, 8]
    assert p["native_steps"](8, "edge3") == [1, 2, 4, 8]


def test_registered_histograms_preserve_old_nodes_and_each_native_stiffness():
    from types import SimpleNamespace

    cp = p["cp"]
    label = "fds_radial_fdp"

    def make(n):
        t, j, k = np.mgrid[:2, : n + 1, :3]
        ids = np.arange(t.size).reshape(t.shape)
        xyz = np.column_stack([t.ravel(), j.ravel() / n, k.ravel()]).astype(float)
        if n == 4:
            xyz[ids[:, 1, -1], 2] += 0.01
        surf = (np.empty((2 * n, 4)), None, 0.4, np.full(2 * n, float(n)))
        model = SimpleNamespace(
            X=xyz,
            grid={"fds_radial": ids},
            factors={"fds_radial": (1, n, 1)},
            surfaces={label: surf},
            limit={label: 0.1},
        )
        params = dict.fromkeys(cp["audit"]["axes"], 1)
        return SimpleNamespace(params=params | dict(fds_w=n, fds_spacing="registered"), model=model)

    a, b = make(2), make(4)
    assert cp["native_axis"](a, b) == "fds_w"
    np.testing.assert_array_equal(cp["native_mapping"](a, b, label), [0, 1, 0, 1, 2, 3, 2, 3])
    with pytest.raises(ValueError, match="法線剛性"):
        cp["parents"](a, b, label)
    b.model.surfaces[label][-1][1] = np.nan
    with pytest.raises(ValueError, match="剛性"):
        cp["native_mapping"](a, b, label)
    b = make(4)
    b.model.X[-1, 2] += 0.00001
    with pytest.raises(ValueError, match="停止点"):
        cp["native_axis"](a, b)
    with pytest.raises(ValueError, match="単方向"):
        cp["native_axis"](b, a)
    b.params["fds_spacing"] = "dyadic"
    with pytest.raises(ValueError, match="単方向"):
        cp["native_mapping"](a, b, label)
