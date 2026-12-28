"""付着層の同じ材料位置を、格子ごとに異なる積分点から独立して照合する。"""

from __future__ import annotations

import numpy as np

from .constitutive import CORNERS, gauss_components, response


def locate(knots, sample, left):
    """非等間隔の節点を区間番号と区間内座標へ変換。境界では評価する側を指定する。"""
    knots = np.asarray(knots, float)
    sample = np.asarray(sample, float)
    left = np.asarray(left, bool)
    if (
        knots.ndim != 1
        or len(knots) < 2
        or not (np.diff(knots) > 0).all()
        or knots[0] != 0
        or knots[-1] != 1
        or sample.ndim != 1
        or sample.shape != left.shape
        or not len(sample)
        or not np.all((sample >= 0) & (sample <= 1))
    ):
        raise ValueError("材料座標または区間の端点が不正です")
    # 端点の内側は片方しか存在しない。
    old = np.searchsorted(knots, sample, side="left") - 1
    new = np.searchsorted(knots, sample, side="right") - 1
    index = np.where(left, old, new).clip(0, len(knots) - 2)
    return index, (sample - knots[index]) / (knots[index + 1] - knots[index])


def evaluate_cells(reference, current, xi):
    """各要素で独立に指定した 0..1 の位置で座標と変形勾配を求める。"""
    X = np.asarray(reference, float)
    x = np.asarray(current, float)
    xi = np.asarray(xi, float)
    if (
        X.ndim != 3
        or X.shape[1:] != (8, 3)
        or x.shape != X.shape
        or xi.shape != (len(X), 3)
        or not np.all((0 <= xi) & (xi <= 1))
        or not np.isfinite(X).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError("指定した位置または HEX8 の節点が不正です")
    a = 1 + (2 * xi[:, None] - 1) * CORNERS
    shape = np.prod(a, axis=-1) / 8
    dn = CORNERS * a[:, :, [1, 2, 0]] * a[:, :, [2, 0, 1]] / 4
    # 極端に薄い部分で剛体並進による桁落ちを増やさない。
    ref = (X - X[:, :1]).transpose(0, 2, 1) @ dn
    now = (x - x[:, :1]).transpose(0, 2, 1) @ dn
    if not (np.linalg.det(ref) > 0).all():
        raise ValueError("観測点で参照配置が反転しています")
    return (shape[..., None] * X).sum(1), (shape[..., None] * x).sum(1), now @ np.linalg.inv(ref), shape


def sample(model, x, points, left, *, tensor=False):
    """座標の並びは支持層の近位から遠位、幅、骨から腱の順。左右極限は個別に残す。"""
    q, side = np.asarray(points, float), np.asarray(left, bool)
    if q.ndim != 2 or q.shape[1] != 3 or q.shape != side.shape or not len(q):
        raise ValueError("評価点の材料座標と評価側が一致しません")
    g = model.blocks[1]
    depths = g.depth_position(np.arange(g.shape[0] + 1))
    across = model.row_coordinates
    columns = g.position(np.arange(g.shape[2] + 1))
    if tuple(len(k) - 1 for k in (depths, across, columns)) != g.shape:
        raise ValueError("支持層の格子と材料座標に不一致があります")
    a, u = locate(columns, q[:, 0], side[:, 0])
    b, v = locate(across, q[:, 1], side[:, 1])
    c, w = locate(depths, q[:, 2], side[:, 2])
    index = np.ravel_multi_index((c, b, a), g.shape)
    X, y, F, weights = evaluate_cells(g.reference[index], x[g.cells[index]], np.column_stack((u, v, w)))
    axis = g.axis[index]
    E, nu, ksi = model.laws[1]
    # profile_at の h は積分点の場合と同じ、初期配置の上下を結ぶ鉛直成分。
    height = model.X[model.mount[-1], 2] - model.X[model.mount[0], 2]
    h = np.stack([height[b, a], height[b, a + 1], height[b + 1, a + 1], height[b + 1, a]], -1)
    h = np.sum(h * (weights[:, :4] + weights[:, 4:]), -1)
    scale = g.profile_at(model.profile, q[:, 0], h, depth=q[:, 2])
    if g.transition is None:
        sigma, W = response(F[:, None], axis, E, nu, ksi, compression=g.compression, distortion=g.distortion)
        sigma *= scale[:, None, None, None]
        W *= scale[:, None]
    else:
        sigma, W = g.transition.evaluate(F[:, None], g, scale[:, None], index, g.transition.at(q[:, 2, None]))
    J, length, axial, shear = gauss_components(F[:, None], axis, sigma)
    return dict(
        X=X,
        x=y,
        F=F,
        material_axis=axis,
        element=index + 1,
        E_MPa=E * scale,
        J=J[:, 0],
        length=length[:, 0],
        axial_MPa=axial[:, 0],
        shear_MPa=shear[:, 0],
        energy_MPa=W[:, 0],
        fiber_axis=axis if g.transition is None else g.transition.axis[index],
        **({"stress_MPa": sigma[:, 0]} if tensor else {}),
    )


def volume_moments(volume, field):
    """体積重みでみた集中。field の二乗の積分から有効体積を求める。"""
    volume, field = np.asarray(volume, float), np.asarray(field, float)
    if (
        field.shape != volume.shape
        or not (np.isfinite(volume).all() and np.isfinite(field).all())
        or np.any(volume <= 0)
        or np.any(field < 0)
    ):
        raise ValueError("非負の場と正の体積の対が必要です")
    total = volume.sum()
    if not total > 0:
        raise ValueError("体積がありません")
    first = (field * volume).sum()
    second = (field**2 * volume).sum()
    if not np.isfinite([total, first, second]).all():
        raise ValueError("積分値が有限ではありません")
    return dict(
        mean=first / total,
        rms=np.sqrt(second / total),
        effective_volume_mm3=(first / np.sqrt(second)) ** 2 if second else None,
    )


def section_differences(points, a, b):
    """各断面の同じ材料点で取った差と、別々に最大を取り直した差を分ける。"""
    u = np.asarray(points, float)
    if u.ndim != 2 or not len(u) or u.shape[1] != 3 or not np.all((0 <= u) & (u <= 1)):
        raise ValueError("材料点の座標を確認してください")
    for key, n in (("x", 3), ("X", 3), ("material_axis", 3), ("E_MPa", 1), ("shear_MPa", 1), ("J", 1)):
        shape = (len(u), n) if n > 1 else (len(u),)
        if any(p[key].shape != shape or not np.isfinite(p[key]).all() for p in (a, b)):
            raise ValueError("各材料点の形状または変形に誤りがあります")
        if key in ("X", "E_MPa", "material_axis") and not np.allclose(a[key], b[key], atol=1e-9, rtol=1e-9):
            raise ValueError("初期形状または弾性率、基準軸が一致しません")
    distance = np.linalg.norm((a["x"] - a["X"]) - (b["x"] - b["X"]), axis=1)
    for q in np.unique(u[:, 0]):
        ids = np.flatnonzero(u[:, 0] == q)
        for key, find in (("shear_MPa", np.argmax), ("J", np.argmin)):
            x, y = a[key], b[key]
            i, j = (ids[find(v[ids])] for v in (x, y))
            change = y[ids] - x[ids]
            k = ids[np.argmax(np.abs(change))]
            yield dict(
                s=q,
                points=len(ids),
                quantity=key,
                first_extreme=x[i],
                second_extreme=y[j],
                difference=y[j] - x[i],
                first_index=i,
                second_index=j,
                second_at_first=y[i],
                first_at_second=x[j],
                max_abs=abs(y[k] - x[k]),
                signed_at_max=y[k] - x[k],
                rms=np.sqrt(np.mean(change**2)),
                max_abs_index=k,
                across=u[k, 1],
                depth=u[k, 2],
                displacement_change_mm=distance[ids].max(),
            )


def opening(points, free, wall, width):
    """共有辺での両 Q4 面の開き角。辺の途中の極値、節点での両側の極限を含む。

    腱の下面を付着開始辺から近位へ、壁を腱から骨へたどる接線を使う。
    外側の隙間が閉じる向きを 0°、滑らかな延長を 180° とし、
    負の角度も残す。重なりの合否は別途、面の検査で判定する。
    """
    points, free, wall, width = (np.asarray(p, float) for p in (points, free, wall, width))
    if (
        points.shape != free.shape
        or points.shape != wall.shape
        or points.shape != (width.size, 3)
        or width.ndim != 1
        or len(width) < 2
        or not all(np.isfinite(a).all() for a in (points, free, wall, width))
        or width[0] != 0
        or width[-1] != 1
        or not np.all(np.diff(width) > 0)
    ):
        raise ValueError("付着開始辺と両側の接線が対応しません")
    edges = np.diff(points, axis=0)
    length = np.linalg.norm(edges, axis=1)
    if not np.all(length > 0):
        raise ValueError("付着開始辺がつぶれています")
    out = []
    for i, e in enumerate(edges / length[:, None]):

        def directions(x, segment=slice(i, i + 2), axis=e):
            y = x[segment] - points[segment]
            p = y - np.outer(y @ axis, axis)
            v = p[1] - p[0]
            scale = np.linalg.norm(p, axis=1).max()
            t = np.clip(-p[0] @ v / (v @ v), 0, 1) if v @ v else 0.0
            if not np.linalg.norm(p[0] + t * v) > 1e-12 * scale:
                raise ValueError("自由面の接線が共有辺と平行です")
            return p[0] / scale, v / scale

        a, da = directions(free)
        b, db = directions(wall)

        # 複素数 z(u) の実部は内積、虚部は符号を持つ面積。どちらも二次式。
        def product(p, q, axis=e):
            return complex(p @ q, np.cross(p, axis) @ q)

        z0 = product(a, b)
        z1 = product(a, db) + product(da, b)
        z2 = product(da, db)
        # d arg(z)/du = Im(conj(z) z') / |z|² の分子は高々二次。
        deriv = np.imag([z1.conjugate() * z2, 2 * z0.conjugate() * z2, z0.conjugate() * z1])
        roots = [t.real for t in np.roots(deriv) if abs(t.imag) < 1e-12 and 0 < t.real < 1]
        # -90° で符号域が不連続になるときは範囲を報告できない。
        for t in np.roots([z2.real, z1.real, z0.real]):
            if abs(t.imag) < 1e-12 and 0 <= t.real <= 1 and (z0 + t * (z1 + t * z2)).imag < 0:
                raise ValueError("開き角が -90° の境界を横切ります")
        for u in (0.0, *roots, 1.0):
            z = product(a + u * da, b + u * db)
            angle = np.degrees(np.angle(z))
            s = (1 - u) * width[i] + u * width[i + 1]
            out.append((angle if angle >= -90 else angle + 360, s, i, u))
    return {
        f"{key}_{k}": n
        for key, r in (("min", min(out)), ("max", max(out)))
        for k, n in zip(("deg", "width", "edge", "u"), r, strict=True)
    }


def support_points(model, start, stop):
    """支持層の体積積分点を長手・幅・骨からの深さに写す。"""
    from .junction import solid_rule

    g = model.blocks[1]
    if not (0 <= start < stop <= len(g.cells)) or g.origin or not g.rule.startswith("gauss"):
        raise ValueError("支持層内の Gauss 積分区間を確認してください")
    rows = g.indices[start:stop, 1, None]
    t = (solid_rule(g.rule)[0][:, 1] + 1) / 2
    v = model.row_coordinates
    width = v[rows] + (v[rows + 1] - v[rows]) * t
    return np.stack([g.s[start:stop], width, g.depth[start:stop]], axis=2).reshape(-1, 3)


def _location(q, X):
    return dict(s=q[0], width=q[1], depth=q[2], X_mm=X[0], Y_mm=X[1], Z_mm=X[2])


def _stress_point(data, i):
    stretch = np.linalg.svd(data["F"][i], compute_uv=False)
    return dict(
        element=int(data["element"][i]),
        shear_MPa=data["shear_MPa"][i],
        J=data["J"][i],
        principal_max=stretch[0],
        principal_min=stretch[-1],
        energy_MPa=data["energy_MPa"][i],
    )


def _prefix(d, name):
    return {name + "_" + k: v for k, v in d.items()}


def probe_grid(a, b, x, y, expected, *, chunk=512):
    """格子 a の全支持層積分点に、両方の立体解を移して評価する。

    材料座標、参照位置、弾性率、材料則を照合し、せん断応力を求める
    方向にも同じ軸を使う。積分点集合だけを替える操作では再平衡しない。
    """
    if a.laws[1] != b.laws[1] or a.laws[1][2] != 0 or a.profile != b.profile or not isinstance(chunk, int) or chunk < 1:
        raise ValueError("同一材料の支持層に限ります")
    g, h = (m.blocks[1] for m in (a, b))
    if any(getattr(g.transition, k, 0) != getattr(h.transition, k, 0) for k in ("matrix_depth", "fiber_depth")):
        raise ValueError("材料の遷移域が異なります")
    if any(getattr(g, k) != getattr(h, k) for k in ("compression", "distortion", "grade")):
        raise ValueError("材料則または剛性の勾配が異なります")
    E, _, ksi = a.laws[1]
    J, _, stress, W, _ = g.field(x, E, ksi, a.factors[1])
    weight = g.volume
    if not (np.allclose(stress.max(), expected, rtol=1e-9, atol=1e-10) and (weight > 0).all()):
        raise ValueError("保存した支持層の最大応力または初期体積が異なります")
    peaks = [None, None]
    error = np.zeros(4)
    discrepancy = np.zeros(3)
    for start in range(0, len(g.cells), chunk):
        stop = min(len(g.cells), start + chunk)
        q = support_points(a, start, stop)
        side = np.zeros_like(q, bool)
        src = sample(a, x, q, side)
        dst = sample(b, y, q, side)
        for key in ("X", "E_MPa", "material_axis", "fiber_axis"):
            if not np.allclose(src[key], dst[key], atol=1e-9, rtol=1e-9):
                raise ValueError(f"同じ材料点の初期形状・弾性率・材料軸が異なります {key}")
        for j, (k, values) in enumerate((("shear_MPa", stress), ("J", J), ("energy_MPa", W))):
            target = values[start:stop].ravel()
            if not np.allclose(src[k], target, atol=1e-9, rtol=1e-9):
                raise ValueError(f"元の積分点を復元できません {k}")
            discrepancy[j] = max(discrepancy[j], np.max(abs(src[k] - target)))
        if not np.array_equal(src["element"], np.repeat(np.arange(start + 1, stop + 1), weight.shape[1])):
            raise ValueError("材料点と元の格子が対応しません")
        for j, fields in enumerate((src, dst)):
            i = np.argmax(fields["shear_MPa"])
            peak = fields["shear_MPa"][i]
            if peaks[j] is None or peak > peaks[j]["self_shear_MPa"]:
                peaks[j] = dict(
                    **_location(q[i], src["X"][i]),
                    **_prefix(_stress_point(fields, i), "self"),
                    **_prefix(_stress_point((dst, src)[j], i), "cross"),
                    E_MPa=src["E_MPa"][i],
                    sample=int(i + start * weight.shape[1]),
                )
        w = weight[start:stop].ravel()
        d = dst["shear_MPa"] - src["shear_MPa"]
        error += np.array(
            [w @ np.abs(d), w @ (d * d), w @ np.square(src["shear_MPa"]), w @ (dst["energy_MPa"] - src["energy_MPa"])]
        )
    return dict(
        points=stress.size,
        volume_mm3=weight.sum(),
        integral_MPa_mm3=(weight * stress).sum(),
        mean_abs_MPa=error[0] / weight.sum(),
        rms_MPa=np.sqrt(error[1] / weight.sum()),
        relative_L2=np.sqrt(error[1] / error[2]) if error[2] > 0 else None,
        energy_change_N_mm=error[3],
        max_check_MPa=discrepancy[0],
        max_check_J=discrepancy[1],
        max_check_energy_MPa=discrepancy[2],
        **_prefix(peaks[0], "own"),
        **_prefix(peaks[1], "other"),
    )


def peak_split(first, second):
    """最大値を探す点と変形場を交換した 2 順序の寄与を平均する。"""
    from .pressure_split import path_terms

    q = np.array(
        [
            [first["own_self_shear_MPa"], second["other_self_shear_MPa"]],
            [first["other_self_shear_MPa"], second["own_self_shear_MPa"]],
        ]
    )
    if not np.isfinite(q).all() or np.any(q < 0):
        raise ValueError("有限なせん断応力が必要です")
    terms = path_terms(q, ("deformation", "stations"))
    return dict(
        first_MPa=q[0, 0],
        second_MPa=q[1, 1],
        second_on_first_MPa=q[1, 0],
        first_on_second_MPa=q[0, 1],
        delta_MPa=q[1, 1] - q[0, 0],
        **terms,
    )
