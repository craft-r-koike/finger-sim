"""変更点を局所の骨の補間だけに限る対照試験。"""

from __future__ import annotations

import numpy as np
import pytest

from fingersim.fem.pip.bone_control import control, original_edges, pn_offset
from fingersim.fem.pip.edge_contact import norm
from fingersim.fem.pip.geometry import bones


@pytest.mark.parametrize("parts", [2, 4, 8])
def test_flat_refinement_partitions_original_and_pn_keeps_ct_vertices(parts):
    original = bones()[0]
    flat = control(parts, 0)
    curved = control(parts, 1)
    n = len(original.vertices)
    assert flat.bound == 0 and 0 < curved.bound < 0.05
    np.testing.assert_array_equal(curved.bone.vertices[:n], original.vertices)
    np.testing.assert_array_equal(flat.bone.faces, curved.bone.faces)
    np.testing.assert_array_equal(flat.owner, curved.owner)
    np.testing.assert_allclose(flat.bone.vertices + curved.displacement, curved.bone.vertices, atol=0, rtol=0)

    # 元の三角形の面積が細分後の合計と等しく、面の向きも一致する。
    def vector(bone):
        a, b, c = bone.vertices[bone.faces].transpose(1, 0, 2)
        return np.cross(b - a, c - a)

    u, v = vector(original), vector(flat.bone)
    np.testing.assert_allclose(np.bincount(flat.owner, norm(v)), norm(u), rtol=1e-11, atol=1e-14)
    assert np.all((u[flat.owner] * v).sum(-1) > 0)
    target = np.arange(len(flat.owner))
    r = np.full(len(target), 0.18)
    s = np.full(len(target), 0.54)
    np.testing.assert_allclose(original_edges(curved, target, r, s), original_edges(flat, target, r, s), atol=2e-13)
    assert control(parts, 0.5).bound == pytest.approx(curved.bound / 2)


def test_bezier_offset_is_rigid_motion_invariant_and_agrees_on_shared_edge():
    x = np.array([[[0.0, 0, 0], [1, 0, 0], [0, 1, 0]], [[1, 0, 0], [0, 0, 0], [1, -1, 0]]])
    n = np.array([[[-1.0, 0, 1], [1, 0, 1], [0, 0, 1]], [[1, 0, 1], [-1, 0, 1], [0, 1, 0]]])
    n /= norm(n)[..., None]
    bary = np.array([[0.5, 0.5, 0]] * 2)
    out = pn_offset(x, n, bary)
    np.testing.assert_allclose(out, [[0, 0, 0.125]] * 2, atol=1e-14)
    R = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    np.testing.assert_allclose(pn_offset(x @ R + 2, n @ R, bary), out @ R, atol=1e-14)
    np.testing.assert_array_equal(pn_offset(x, np.broadcast_to([0, 0, 1], x.shape), bary), np.zeros_like(out))
    with pytest.raises(ValueError):
        control(4, 1.5)


def test_same_ends_control_interaction_and_plane_required():
    import runpy
    from pathlib import Path

    tool = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "summarize-pip-bone.py"))

    def trial(n, amount, k, p):
        return dict(
            {key: "same" for key in tool["SAME"]},
            penalty=k,
            input_sha256=f"{n}.{amount}.{k}",
            xplt_sha256=f"{n}.{amount}.{k}.raw",
            accepted="True",
            violations="",
            p95_MPa=str(p),
            area_mm2=str(1.6 / p),
            load_N="0.8",
            face_id="42",
        )

    cases = {
        k: [trial(*k, p)]
        for k, p in zip(
            ((1, 0, 1), (1, 0, 2), (2, 0, 1), (2, 0, 2), (2, 1, 1), (2, 1, 2)),
            (1.1, 1.8, 1.1, 1.8, 1.0, 1.2),
            strict=True,
        )
    }
    tool["validate"](cases)
    result = list(tool["interactions"]("same", cases))
    assert len(result) == 1 and result[0]["inputs_accepted"]
    assert result[0]["delta_MPa"] == pytest.approx(-0.5)
    assert result[0]["total_area_effect_MPa"] == pytest.approx(-0.5)
    assert result[0]["normal_effect_MPa"] == pytest.approx(0)
    assert result[0]["distribution_effect_MPa"] == pytest.approx(0)
    altered = cases[2, 1, 2][0]
    altered["p95_MPa"] = ""
    assert "delta_MPa" not in next(tool["interactions"]("same", cases))
    altered["phase"] = "different"
    with pytest.raises(ValueError, match="端面"):
        tool["validate"](cases)
    altered["phase"] = "same"
    del cases[2, 0, 2]
    with pytest.raises(ValueError, match="平面"):
        tool["validate"](cases)
