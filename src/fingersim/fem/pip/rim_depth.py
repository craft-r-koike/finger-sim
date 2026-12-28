"""支持層の内面を挟んで再分割し、同じ積分位置を異なる格子に対応付ける。"""

from __future__ import annotations

import numpy as np

from . import rim_subcells


def divisions(factor, side="both"):
    """内部境界に接する骨側、腱側の順。片側だけ一段進める対照を含む。"""
    if (
        type(factor) is not int
        or factor not in (1, 2, 4, 8)
        or side not in ("bone", "tendon", "both", "baseline")
        or (side == "baseline" and factor < 4)
        or (factor == 1 and side != "both")
    ):
        raise ValueError("分割倍率と細かくする側を確認してください")
    if side == "baseline":
        return factor // 2, factor // 2
    return (factor // 2 if side == "tendon" else factor, factor // 2 if side == "bone" else factor)


def counts(head):
    return divisions(head["factor"], head.get("split_side", "both"))


def split(depths, boundary, factor, side="both"):
    bone, tendon = divisions(factor, side)
    knots = np.asarray(depths, float)
    if (
        knots.ndim != 1
        or type(boundary) is not int
        or not 0 < boundary < len(knots) - 1
        or not np.isfinite(knots).all()
        or not (np.diff(knots) > 0).all()
    ):
        raise ValueError("支持層の内部境界と両側の分割数を指定してください")
    a, b, c = knots[boundary - 1 : boundary + 2]
    return np.r_[
        knots[: boundary - 1],
        np.linspace(a, b, bone, endpoint=False),
        np.linspace(b, c, tendon, endpoint=False),
        knots[boundary + 1 :],
    ]


def intervals(before, after):
    i = np.searchsorted(after, before)
    if (
        i[0] != 0
        or i[-1] != len(after) - 1
        or not (np.diff(before) > 0).all()
        or not (np.diff(after) > 0).all()
        or not np.array_equal(after[i], before)
    ):
        raise ValueError("深さ方向の格子が入れ子になっていません")
    k = np.searchsorted(before, after[:-1], side="right") - 1
    lower = (after[:-1] - before[k]) / (before[k + 1] - before[k])
    length = np.diff(after) / (before[k + 1] - before[k])
    return k, lower, length


def plan_factor(head):
    """分割に使う格子とは独立に積分区画を決める両側等分の倍率。"""
    n = head["factor"]
    k = head.get("plan_factor", n)
    if (
        type(n) is not int
        or type(k) is not int
        or n not in (2, 4, 8)
        or k not in (2, 4, 8)
        or k < n
        or (k != n and head.get("split_side", "both") != "both")
    ):
        raise ValueError("支持層の積分区画は両側の分割以上の倍率で指定してください")
    return k


def same_integration(series, required=False):
    """元の節点に戻した区画と、全点を生成した格子の両方を比較。"""
    if not series:
        raise ValueError("比較対象の分割がありません")
    first, proof, *_ = series[0]
    common = all(plan_factor(head) == plan_factor(first) and data == proof for head, data, *_ in series)
    if required and (not common or not all(k in proof for k in ("coarse_sha", "full"))):
        raise ValueError("全ての厚さで同じ体積積分区画が必要です")
    return common


def check_seed(source, target):
    """一段粗い格子、または同じ格子で積分だけを細分する。"""
    fields = ("configuration", "source", "origin", "step", "boundary", "ratio", "coarse_layers")
    try:
        left = counts(source)
        right = counts(target)
    except ValueError as exc:
        raise ValueError("初期値に指定した厚さ方向の分割条件が不正です") from exc
    # 片側だけを先に増やした試行も、両側を増やすときにだけ初期値にできる。
    if (
        source["factor"] == 1
        or (
            left == right
            and not (
                source["factor"] == target["factor"]
                and source.get("split_side", "both") == target.get("split_side", "both") == "both"
                and plan_factor(source) < plan_factor(target)
            )
        )
        or any(b not in (a, 2 * a) for a, b in zip(left, right, strict=True))
        or (left[0] != left[1] and right[0] != right[1])
        or any(source[key] != target[key] for key in fields)
        or source["fine_layers"] != source["coarse_layers"] + sum(left) - 2
        or target["fine_layers"] != target["coarse_layers"] + sum(right) - 2
    ):
        raise ValueError("初期値には同じ姿勢・分割箇所・材料の直前の倍率が必要です")


def prolong(before, after, x):
    """骨と接着面を固定し、中央索と支持層の元の写像を制限する。"""
    if (
        x.shape != before.X.shape
        or not np.isfinite(x).all()
        or before.grid.shape != after.grid.shape
        or not np.array_equal(before.columns, after.columns)
        or not np.array_equal(before.row_coordinates, after.row_coordinates)
        or not np.array_equal(before.z_tendon, after.z_tendon)
    ):
        raise ValueError("中央索か面内の材料格子が異なります")
    k, a, _ = intervals(before.z_mount, after.z_mount)
    q = x[before.mount]
    v = a[:, None, None, None]
    y = np.empty_like(after.X)
    y[after.grid] = x[before.grid]
    y[after.mount[:-1]] = (1 - v) * q[k] + v * q[k + 1]
    if not np.array_equal(y[after.mount[-1]], q[-1]) or not np.array_equal(
        y[after.mount[np.searchsorted(after.z_mount, before.z_mount)]], q
    ):
        raise ValueError("共有している節点の変位が一致しません")
    return y


def coarsen(before, after, plan, *, longitudinal=False):
    """細分格子の積分区画を粗い要素座標へ写す。戻り値の順列は区画間の対応。"""
    a, b = before.blocks[1], after.blocks[1]
    if longitudinal:
        q, r = (m.columns[m.rim :] for m in (before, after))
        if not np.array_equal(before.z_mount, after.z_mount):
            raise ValueError("長手方向と厚さは別々に分割してください")
        axis = 0
    else:
        q, r = before.z_mount, after.z_mount
        axis = 2
    k, lo, h = intervals(q, r)
    # HEX8 の局所座標は長手、幅、厚さ。格子の添字はその逆順。
    transverse = [c for c in range(3) if c != 2 - axis]
    if (
        any(a.shape[c] != b.shape[c] for c in transverse)
        or len(k) != b.shape[2 - axis]
        or len(q) != a.shape[2 - axis] + 1
    ):
        raise ValueError("支持層の分割と要素番号が不一致です")
    index = list(np.unravel_index(plan.element, b.shape))
    child = index[2 - axis]
    index[2 - axis] = k[child]
    ids = np.ravel_multi_index(tuple(index), a.shape)
    center = plan.center.copy()
    radius = plan.radius.copy()
    center[:, axis] = 2 * lo[child] + (1 + center[:, axis]) * h[child] - 1
    radius[:, axis] *= h[child]
    if (
        not (radius > 0).all()
        or np.max(abs(center) + radius) > 1
        or not np.allclose(
            np.bincount(ids, weights=radius.prod(axis=1), minlength=np.prod(a.shape)), 1.0, rtol=0, atol=1e-13
        )
    ):
        raise ValueError("積分区画が親要素を覆っていません")
    order = np.argsort(ids, kind="stable")
    extra = int(np.ceil(-np.log2(h.min())))
    return rim_subcells.Partition(ids[order], center[order], radius[order], plan.level + extra, plan.ratio), order


def audit(before, after, p, q, order, x, y):
    """静止位置、初期変形、積分重み、軸、分布、変形勾配が全点で一致するか検査。"""
    from .rim_integration import sample

    def fields(m, t, x, ids):
        g = m.blocks[1]
        grad, dv, xi, basis = rim_subcells.integration(g, t, g.rule, ids)
        elem = t.element[ids]
        cell = x[g.cells[elem]]
        height = m.X[m.mount[-1], 2] - m.X[m.mount[0], 2]
        w, v = sample(g, height, m.profile, elem, xi, basis)
        data = dict(
            reference=basis @ g.reference[elem],
            current=basis @ cell,
            dV=dv,
            F=(cell - cell[:, :1]).transpose(0, 2, 1)[:, None] @ grad,
            axis=g.axis[elem],
            support=w,
        )
        if v is not None:
            data.update(fraction=v, fiber=g.transition.axis[elem])
        return data

    if (
        before.laws != after.laws
        or before.blocks[1].rule != after.blocks[1].rule
        or not np.array_equal(np.sort(order), np.arange(len(q.element)))
        or len(p.element) != len(q.element)
    ):
        raise ValueError("積分則または区画の対応が不正です")
    peak = {}
    for j in range(0, len(order), 256):
        ids = slice(j, j + 256)
        left = fields(before, p, x, ids)
        right = fields(after, q, y, order[ids])
        if set(left) != set(right):
            raise ValueError("材料の移行が不一致です")
        for key, u in left.items():
            d = abs(u - right[key])
            if key == "dV":
                d /= u
            err = float(np.max(d))
            peak[key] = max(peak.get(key, 0.0), err)
            if not np.isfinite(err) or err > 2e-8:
                raise ValueError(f"共通の体積積分が一致しません {key} {err:g}")
    return peak


def _common(base, partial, full, x, seed, ratio):
    """両側を分割した格子の積分区画を片側だけ分割した格子に移す。"""
    y = prolong(base, full, x)
    top = rim_subcells.partition(full.blocks[1], y, ratio)
    sub, order = coarsen(partial, full, top)
    err = audit(partial, full, sub, top, order, seed, y)
    return sub, dict(plan=top.signature(), agreement=err), top, order


def common_plan(base, partial, full, x, seed, ratio):
    return _common(base, partial, full, x, seed, ratio)[:2]


def direct_plan(base, partial, full, x, seed, ratio):
    """最細から親への対応を直接作り、中間格子上の区画と全列を照合する。

    partition で新設した区画は要素番号順には並ばない。中間格子への写像で
    安定ソートした後のまま親へ戻すと、親要素内で加算順が変わる。
    """
    sub, record, top, via = _common(base, partial, full, x, seed, ratio)
    direct, ids = coarsen(base, full, top)
    through, order = coarsen(base, partial, sub)
    restore = np.argsort(via[order])[ids]
    if any(
        not np.array_equal(getattr(through, attr)[restore], getattr(direct, attr))
        for attr in ("element", "center", "radius")
    ):
        raise ValueError("中間格子を経由すると最細格子の積分区画が変わります")
    return sub, record, direct, order[restore]


def decompose(before, after, x, y):
    """旧節点の運動と、追加節点の線形補間からの偏りを別々に入れ替える。"""
    start = prolong(before, after, x)
    if y.shape != start.shape or not np.isfinite(y).all():
        raise ValueError("支持層の細分後の節点位置が不正です")
    same = np.searchsorted(after.z_mount, before.z_mount)
    joint = np.empty_like(before.X)
    joint[before.grid] = y[after.grid]
    joint[before.mount] = y[after.mount[same]]
    shared = prolong(before, after, joint)
    delta = y - shared
    if np.any(delta[after.grid]) or np.any(delta[after.mount[same]]):
        raise ValueError("追加した節点だけの変形に元の節点が混ざりました")
    return ((start, start + delta), (shared, y))


def site(model, peak):
    """最大点の物質座標と、どの隣接要素から見るかを固定する。"""
    from . import rim_jump

    e = peak["element"] - 1
    q, _, ids, left = rim_jump.positions(rim_jump.knots(model), e, peak["local"])
    return q, left[np.flatnonzero(ids == e)[0]]


def field(model, y, q, left, *, tensor=False):
    """観測位置でのみ比較。交換した変形で J が正でなければ応力を作らない。"""
    from . import rim_field, rim_jump

    indices = []
    coords = []
    for axis, point, side in zip(rim_jump.knots(model), q, left, strict=True):
        ix, location = rim_field.locate(axis, np.array([point]), np.array([side]))
        indices.append(ix[0])
        coords.append(location[0])
    g = model.blocks[1]
    e = np.ravel_multi_index(tuple(indices[::-1]), g.shape)
    X, x, F, _ = rim_field.evaluate_cells(g.reference[[e]], y[g.cells[[e]]], np.array([coords]))
    J = np.linalg.det(F[0])
    if not np.isfinite(J):
        raise ValueError("観測点の変形勾配が非有限です")
    lam = np.linalg.svd(F[0], compute_uv=False)
    out = dict(element=int(e) + 1, local=coords, reference_mm=X[0], current_mm=x[0], F=F[0], J=J, stretches=lam)
    if J <= 0:
        return out
    d = rim_field.sample(model, y, np.asarray(q)[None], np.asarray(left)[None], tensor=True)
    if d["element"][0] != e + 1 or not np.isclose(J, lam.prod(), atol=1e-12, rtol=1e-9):
        raise ValueError("評価要素、主伸長比または体積比が一致しません")
    a = F[0] @ d["material_axis"][0]
    a /= np.linalg.norm(a)
    tangential = np.linalg.norm(np.cross(a, d["stress_MPa"][0] @ a))
    if not np.isclose(tangential, d["shear_MPa"][0], rtol=1.0e-9, atol=1.0e-10):
        raise ValueError("応力テンソルとせん断応力が一致しません")
    out.update({k: d[k][0] for k in ("material_axis", "fiber_axis", "length", "shear_MPa", "axial_MPa", "energy_MPa")})
    if tensor:
        out.update(stress_MPa=d["stress_MPa"][0], E_MPa=d["E_MPa"][0])
    return out


def shear_parts(model, q, d):
    """支持層の材料軸を法線とする断面で接線応力ベクトルを項ごとに再構成する。"""
    g = model.blocks[1]
    F, J, axis = d["F"], d["J"], d["material_axis"]
    e = d["element"] - 1
    if J <= 0 or not np.isfinite(J):
        raise ValueError("せん断成分には正の体積比が必要です")
    n = F @ axis
    n /= np.linalg.norm(n)
    tangent = np.eye(3) - np.outer(n, n)
    B = F @ F.T
    E, nu, _ = model.laws[1]
    mix = g.transition
    t = mix.at(q[2]) if mix is not None else 0.0
    scale = d["E_MPa"] / E
    base = mix.support_scale(scale, t) if mix is not None else scale
    mu = E / (2 * (1 + nu))
    correction = J ** (-2 / 3)
    distortion = g.distortion * correction * (correction * np.trace(B) - 3)
    other = t * mix.matrix_modulus / 2.6 if mix is not None else 0.0
    # 球形成分と、法線に平行な線維の応力は接線成分を持たない。
    shear = tangent @ (B @ n)
    matrix = shear * (base * mu + other) / J
    extra = shear * (base * mu * distortion) / J
    fiber = np.zeros(3)
    length = None
    if mix is not None and mix.fiber_depth:
        w = F @ mix.axis[e]
        length = np.linalg.norm(w)
        if t > 0 and length > 1:
            u = w @ w - 1
            fiber = (t * 2 * mix.ksi * u**2 * np.exp(u**3) / J) * (w @ n) * (tangent @ w)
    total = matrix + extra + fiber
    force = tangent @ (d["stress_MPa"] @ n)
    if not np.allclose(total, force, atol=2e-9, rtol=1e-9) or not np.isclose(
        np.linalg.norm(total), d["shear_MPa"], atol=2e-9, rtol=1e-9
    ):
        raise ValueError("応力テンソルとせん断の成分和が一致しません")
    row = dict(
        fraction=t,
        fiber_length=length,
        shape_shear=np.linalg.norm(shear),
        shear_times_J_MPa=J * d["shear_MPa"],
        component_error_MPa=np.linalg.norm(total - force),
    )
    for key, part in (("matrix", matrix), ("distortion", extra), ("fiber", fiber)):
        row[key + "_norm_MPa"] = np.linalg.norm(part)
        row[key + "_signed_MPa"] = (part @ total) / np.linalg.norm(total) if np.linalg.norm(total) > 1.0e-12 else None
    return row


def track_maxima(series):
    """段階ごとの最大点を、材料座標と片側極限をそろえてすべての平衡解で追う。"""
    if len(series) not in (2, 3):
        raise ValueError("連続する2または3段階の細分が必要です")
    order = sorted(series, key=lambda item: item[0]["factor"])
    common = same_integration(order)
    for a, b in zip(order[:-1], order[1:], strict=True):
        check_seed(a[0], b[0])
        if b[0]["factor"] != 2 * a[0]["factor"] or not np.allclose(
            prolong(a[2], b[2], a[2].X), b[2].X, atol=1.0e-12, rtol=0
        ):
            raise ValueError("細分段階の連続性または初期形状が一致しません")
    if any(head.get("split_side", "both") != "both" for head, *_ in order):
        raise ValueError("両側を分割した系列が必要です")
    out = []
    for source, _, model, x, peak, _ in order:
        q, left = site(model, peak)
        old = field(model, x, q, left)
        for target, proof, m, y, witness, values in order:
            d = field(m, y, q, left, tensor=True)
            if (
                d["J"] <= 0
                or not np.allclose(old["reference_mm"], d["reference_mm"], atol=2.0e-12, rtol=0)
                or not np.allclose(old["material_axis"], d["material_axis"], atol=2.0e-12, rtol=0)
                or d["shear_MPa"] > values["upper_MPa"] + 1.0e-8
            ):
                raise ValueError("材料点、方向、体積比または応力上界が一致しません")
            if source is target and (
                d["element"] != witness["element"]
                or not np.isclose(d["shear_MPa"], witness["shear_MPa"], atol=1.0e-8, rtol=1.0e-9)
            ):
                raise ValueError("元の最大点の評価に失敗しました")
            parts = shear_parts(m, q, d)
            out.append(
                dict(
                    step=target["step"],
                    angle_deg=target["origin"]["angle"],
                    boundary=target["boundary"],
                    site_factor=source["factor"],
                    factor=target["factor"],
                    plan=proof["coarse_sha"],
                    same_plan=common,
                    plan_factor=plan_factor(target),
                    s=q[0],
                    width=q[1],
                    depth=q[2],
                    limits="".join("-" if v else "+" for v in left),
                    element=d["element"],
                    J=d["J"],
                    min_stretch=d["stretches"][-1],
                    max_stretch=d["stretches"][0],
                    movement_mm=np.linalg.norm(old["current_mm"] - d["current_mm"]),
                    shear_MPa=d["shear_MPa"],
                    peak_MPa=values["peak_MPa"],
                    upper_MPa=values["upper_MPa"],
                    **parts,
                )
            )
    return out


def decompose_peaks(before, after, x, y, a, b):
    """両格子の最大位置で、共通節点・追加節点・測定点の全組合せを比較。"""
    from . import pressure_split

    motions = decompose(before, after, x, y)
    sites = (site(before, a), site(after, b))
    tau = np.full((2, 2, 2), np.nan)
    detail = {}
    for i, j, k in np.ndindex(tau.shape):
        q, side = sites[k]
        d = field(after, motions[i][j], q, side)
        detail[i, j, k] = d
        if d["J"] > 0:
            tau[i, j, k] = d["shear_MPa"]
        elif i == j:
            raise ValueError("平衡解で体積比が正ではありません")
    for k, peak in enumerate((a, b)):
        d = detail[k, k, k]
        for name in ("J", "reference_mm", "current_mm", "shear_MPa", "energy_MPa", "axial_MPa"):
            if not np.allclose(d[name], peak[name], atol=2.0e-8, rtol=2.0e-8):
                raise ValueError("最大点の保存値と応答が一致しません " + name)
        direct = field(before, x, *sites[k])
        for name in ("reference_mm", "current_mm", "F", "material_axis", "fiber_axis", "shear_MPa"):
            if not np.allclose(detail[0, 0, k][name], direct[name], atol=2.0e-8, rtol=2.0e-8):
                raise ValueError("内挿で元の変形勾配か材料が変わりました " + name)
    effects = pressure_split.path_statistics(tau, ("shared", "added", "position"))
    return sites, motions, detail, effects


# 行の並びは両側粗、骨側だけ細、腱側だけ細、両側細。
SIDE_ORDER = ("baseline", "bone", "tendon", "both")


def side_effects(values, upper=None):
    """反対側を先に分割する場合と後に分割する場合の両方を残す。"""
    v = np.asarray(values, float)
    u = v if upper is None else np.asarray(upper, float)
    if v.shape != (4,) or u.shape != v.shape or not np.isfinite([v, u]).all() or np.any(u < v):
        raise ValueError("同じ積分点での4試行の値または上下界が不正です")
    bone, tendon, both = v[1:] - v[0]
    interaction = both - bone - tendon
    row = dict(zip(SIDE_ORDER, v, strict=True))
    row.update(bone_first=bone, bone_last=v[3] - v[2], tendon_first=tendon, tendon_last=v[3] - v[1])
    for k, w in (
        ("change", [-1.0, 0.0, 0.0, 1.0]),
        ("bone_effect", [-0.5, 0.5, -0.5, 0.5]),
        ("tendon_effect", [-0.5, -0.5, 0.5, 0.5]),
        ("interaction", [1.0, -1.0, -1.0, 1.0]),
    ):
        # 最大値では各解の上下界の幅もそのまま線形結合に伝える。
        w = np.asarray(w)
        row[k] = float(w @ v)
        row[k + "_lower"] = float(w @ np.where(w < 0, u, v))
        row[k + "_upper"] = float(w @ np.where(w > 0, u, v))
    if not np.allclose(
        [row["change"], row["interaction"]],
        [row["bone_effect"] + row["tendon_effect"], interaction],
        atol=1.0e-10,
        rtol=1.0e-10,
    ):
        raise ValueError("骨側と腱側の寄与が保存値と一致しません")
    return row


def side_cases(series):
    """両側の分割数以外を固定し、全解で同一の積分区画を使った組だけを返す。"""
    if len(series) != 4:
        raise ValueError("片側ずつを含む4試行が必要です")
    same = ("configuration", "source", "origin", "step", "boundary", "ratio", "coarse_layers", "factor")
    first = series[0][0]
    keys = {}
    for item in series:
        head, plan, *_ = item
        name = head.get("split_side", "both")
        counts(head)
        if name in keys or any(head[k] != first[k] for k in same) or plan != series[0][1]:
            raise ValueError("同じ姿勢・分割箇所・積分区画で両側の組合せが必要です")
        keys[name] = item
    if set(keys) != set(SIDE_ORDER):
        raise ValueError("両側の分割の組合せが不足しています")
    return [keys[k] for k in SIDE_ORDER]
