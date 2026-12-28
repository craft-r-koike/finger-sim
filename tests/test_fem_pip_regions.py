"""HEX8 の材料線・部分体積の積分と主面の荷重の集計を既知の解で検査する。"""

import math
import runpy
from pathlib import Path

import numpy as np
import pytest

regions = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/check-pip-regions.py"))
compare_window = regions["compare_window"]


@pytest.fixture
def block():
    z, y, x = np.meshgrid([-0.5, 0.0, 0.5], [-1.0, 1.0], [-4.0, -2.0, 1.0, 4.0], indexing="ij")
    return np.stack([x, y, z], axis=-1)


def test_undeformed_control_volume_and_rigid_motion(block):
    # 伸びを与えた後も、観察領域は初期座標で一定。剛体移動はひずみに影響しない。
    rotated = block @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    grid = np.stack([block, rotated + 10.0, rotated * [1, 1.03, 1] - 5.0])
    whole, cut, series = compare_window(grid)
    assert whole == pytest.approx(16)
    assert cut == pytest.approx(12)
    for values in series.values():
        np.testing.assert_allclose(values, [0, 0, 0.03], rtol=0, atol=1e-14)


def test_only_volume_in_window_contributes(block):
    # 長手方向 x = 1〜4 だけ 10% 伸ばす。全長では 3/8、観察区間では 2/6 を占める。
    current = block.copy()
    current[..., 0] += 0.1 * np.maximum(block[..., 0] - 1, 0)
    _, _, series = compare_window(np.stack([block, current]))
    assert series["center_strain"][1] == pytest.approx(0.0375)
    for key, values in series.items():
        if key != "center_strain":
            assert values[1] == pytest.approx(0.1 / 3)


def test_strain_varies_across_section(block):
    # 長手方向の材料線の接線は (1, 0, a*y)。中心では伸びず、幅方向に積分すると伸びる。
    a = 0.7
    current = block.copy()
    current[..., 2] += a * block[..., 0] * block[..., 1]
    _, _, series = compare_window(np.stack([block, current]))
    assert series["center_strain"][1] == pytest.approx(0)
    assert series["cut_strain_16"][1] == pytest.approx(0)
    mean = 0.5 * (math.sqrt(1 + a**2) + math.asinh(a) / a) - 1
    errors = [abs(series[f"integrated_strain_{order}"][1] - mean) for order in (4, 8, 16)]
    assert errors[2] < errors[1] < errors[0]
    assert errors[2] < 1e-13


def test_window_rejects_inverted_or_degenerate_elements(block):
    with pytest.raises(ValueError, match="長手方向"):
        compare_window(block[None, :, :, ::-1])
    with pytest.raises(ValueError, match="反転"):
        compare_window(block[None, ::-1])
    with pytest.raises(ValueError, match="縮退"):
        compare_window(np.stack([block, block * [0, 1, 1]]))
    with pytest.raises(ValueError, match="領域の幅"):
        compare_window(block[None], limits=(2, 2))
    with pytest.raises(ValueError, match="領域が空"):
        compare_window(block[None], limits=(5, 6))


def test_contact_children_preserve_force_in_each_parent():
    field = np.arange(48, dtype=float).reshape(2, 24)
    coarse = regions["aggregate"](field, (4, 6), 2)
    np.testing.assert_array_equal(coarse[0], [[14, 22, 30], [62, 70, 78]])
    np.testing.assert_array_equal(coarse[1], coarse[0] + 4 * 24)
    np.testing.assert_array_equal(coarse.sum((1, 2)), field.sum(1))
    with pytest.raises(ValueError, match="粗分割"):
        regions["aggregate"](field, (4, 6), 4)


def test_patch_loads_detect_migration_at_constant_total(block):
    load = np.array([[[1.0, 0.0]], [[2.0, 3.0]]])
    left = dict(normal_N=load, area_mm2=np.ones_like(load), top=block[-1], face=block[0])
    right = dict(left, normal_N=load[:, :, ::-1], face=block[0] + [0, 0, 0.01])
    shift, values = regions["patch_difference"](left, right)
    assert shift == pytest.approx(0.01)
    np.testing.assert_array_equal(values["first_normal_N"], values["second_normal_N"])
    np.testing.assert_array_equal(values["sum_abs_diff_normal_N"], [2, 2])
    np.testing.assert_array_equal(values["sum_abs_diff_area_mm2"], [0, 0])
    with pytest.raises(ValueError, match="上面節点"):
        regions["patch_difference"](left, dict(right, top=block[-1, :, ::-1]))
