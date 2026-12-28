"""FDS 外縁の細分を全体の立体へ戻したときの CT 登録、端面荷重と材料座標。"""

import runpy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from fingersim.fem.pip import edge_spacing, study
from fingersim.fem.pip.geometry import bones
from fingersim.fem.pip.model import PipCase, make_pip, mounting_path

api = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "check-pip-loop.py"))
coupled = api["audit"]["api"]
suite = study.plan("fds_margin")
parent = suite["volar_section4_two"]


@pytest.mark.parametrize("n", [2, 4, 8, 16])
def test_grid_and_attachment_registration(n):
    if n > 4:
        # 8・16 もすべての節点を生成。大きい XML の組立は不要。
        d = None
    else:
        d = make_pip(replace(parent, fds_edge_factor=n))
    base = make_pip(parent)
    c = suite[f"volar_section4_fds_margin_x{n}"]
    assert c == replace(parent, fds_edge_factor=n)
    assert parent.key == "P01-flexors-L0-hex2-5b0cb81281"
    assert c == PipCase(**c.input_parameters())
    assert "fds_edge_factor" not in parent.input_parameters()
    assert edge_spacing.sample_rows(c, "fdp") is None
    for name, outer in [("fds_radial", -1), ("fds_ulnar", 0)]:
        x = base.sheets[name].reference
        y = edge_spacing.registered(x, n, name)
        straight = edge_spacing.refine_outer(x, n, outer)
        assert np.array_equal(y[:, :, :-1], straight[:, :, :-1])
        assert np.array_equal(y[..., :2], straight[..., :2])
        dz = y[:, :, -1, 2] - straight[:, :, -1, 2]
        assert abs(dz).max() > 1e-4
        np.testing.assert_allclose(dz - dz[0], 0.0, atol=1e-14)
        a, b, z = y[-1, :, -1].T
        np.testing.assert_allclose(bones()[1].surface(a, b, dorsal=False) - z, 0.065, rtol=0, atol=1e-8)
        rows = edge_spacing.sample_rows(c, name)
        assert rows[len(rows) // 2] == (3 * n if outer == -1 else 10 * n)
        np.testing.assert_array_equal(y[:, rows[::n]], x)
        if n > 2:
            np.testing.assert_allclose(y[:, ::2], edge_spacing.registered(x, n // 2, name), atol=1e-14)
        if d:
            sheet = d.sheets[name]
            np.testing.assert_array_equal(y, sheet.reference)
            (w,) = [q for ids, bot, q in d.grips if not bot and np.array_equal(ids, sheet.nodes[:, :, 0])]
            np.testing.assert_allclose(w, edge_spacing.weights(c.layers, 6, n, outer) * 0.35, atol=1e-15)
        broken = x.copy()
        broken[-1, 3, -1, 2] += 1e-4
        with pytest.raises(ValueError):
            edge_spacing.registered(broken, n, name)


def test_anchor_interpolates_displacement_at_saved_and_additional_times():
    z = object.__new__(coupled["Coupled"])
    z.d = make_pip(parent)
    x = edge_spacing.registered(z.d.sheets["fds_radial"].reference, 2, "fds_radial")[:, :, -1]
    ix = int(np.argmax(z.d.angles))
    np.testing.assert_array_equal(z.anchor_at(x, 0), x)
    np.testing.assert_allclose(z.anchor_at(x, ix), mounting_path(x, 90.0, 1.0), atol=6e-12, rtol=0)
    z.d.times = z.d.times.copy()
    z.d.times[ix] = (z.d.times[ix - 1] + z.d.times[ix]) / 2
    ref = (mounting_path(x, 90.0, 1.0) + mounting_path(x, 89.0, 1.0)) / 2
    np.testing.assert_allclose(z.anchor_at(x, ix), ref, rtol=0, atol=6e-12)
    for i in (-1, len(z.d.times), None):
        with pytest.raises(ValueError):
            z.anchor_at(x, i)


def test_comparison_preserves_registration_and_other_axes():
    dest = replace(parent, fds_edge_factor=4)
    cfg = dict(
        anchor="all", order=4, scale=1.0, sf=(1, 4, 1), ff=(1, 1, 1), af=(1, 1, 1), cycle=True, fds_spacing="registered"
    )
    check = api["align_case"]
    check(parent, dest, cfg)
    for patch in [
        dict(fds_spacing="dyadic"),
        dict(sf=(1, 2, 1)),
        dict(ff=(1, 1, 2)),
        dict(scale=2.0),
        dict(order=2),
        dict(af=(1, 2, 1)),
    ]:
        with pytest.raises(ValueError):
            check(parent, dest, cfg | patch)
    with pytest.raises(ValueError):
        check(parent, replace(dest, penalty=2.0), cfg)
    for kw in [dict(fds_edges="rounded"), dict(fds_edge_factor=3), dict(volar_grid="fine")]:
        with pytest.raises(ValueError):
            replace(dest, **kw)
    with pytest.raises(ValueError):
        PipCase(fds_edge_factor=2)
