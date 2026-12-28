"""厚み方向の細分で P95 が最も異なる姿勢の主面を対応付ける。"""

from __future__ import annotations

import re
from math import log, log1p

import numpy as np

from . import CONTACT_TANGENTS
from .metrics import percentile95

SURFACE_AXES = (
    "solid_layers",
    "layer_spacing",
    "penalty",
    "tensor_penalty",
    "nominal_penalty",
    "contact_points",
    "section_order",
    "support_layers",
    "support_resolution",
)


def check_surface_axis(a, b, axis):
    """順位面を直接追跡できる立体の一因子比較。実際の節点位置は呼出側で照合する。"""
    from .comparison import numerical_axis

    if axis not in SURFACE_AXES or not a.layers or not b.layers or numerical_axis(a, b) != axis:
        raise ValueError("共通の接触面を持ち、指定条件だけが異なる立体が必要です")
    if axis == "layer_spacing":
        if a.layer_spacing != "uniform" or b.layer_spacing != "graded":
            raise ValueError("等間隔、表面細分の順に指定してください")
    elif getattr(a, axis) >= getattr(b, axis):
        raise ValueError("比較する値の小さい側、または機能を無効にした側を先に指定してください")
    return axis


def mean_pressure_effects(record):
    """P95 = 法線荷重 / 全接触面積 × (P95 / 平均面圧) の対数差を圧力差に戻す。"""
    values = np.array(
        [[float(record[side + "_" + k]) for k in ("normal_N", "area_mm2", "p95_MPa")] for side in ("first", "second")]
    )
    if not np.isfinite(values).all() or np.any(values <= 0):
        return {}
    (f0, a0, p0), (f1, a1, p1) = values

    def log_change(x, y):
        return log1p((y - x) / x) if abs(y - x) < x / 2 else log(y) - log(x)

    lf, la, lp = log_change(f0, f1), log_change(a0, a1), log_change(p0, p1)
    scale = (p1 - p0) / lp if p1 != p0 else p0
    return dict(
        mean_first_MPa=f0 / a0,
        mean_second_MPa=f1 / a1,
        factor_first=p0 * a0 / f0,
        factor_second=p1 * a1 / f1,
        normal_effect_MPa=scale * lf,
        total_area_effect_MPa=-scale * la,
        distribution_effect_MPa=scale * (lp + la - lf),
    )


def pressure_interval(area, load):
    """P95 を含む面の累積面積区間。両端までの距離は順位の感度用で、判定は変更しない。"""
    a, f = (np.asarray(x, dtype=float) for x in (area, load))
    if (
        a.shape != f.shape
        or a.ndim != 1
        or not np.isfinite(a).all()
        or not np.isfinite(f).all()
        or np.any(a < 0)
        or np.any(f < 0)
        or np.any(f[a == 0])
    ):
        raise ValueError("主面ごとの面積と荷重が不正です")
    active = np.flatnonzero(a)
    if not len(active):
        return None
    p = f[active] / a[active]
    order = np.argsort(p)
    ids, p = active[order], p[order]
    c = np.cumsum(a[ids])
    target = 0.95 * c[-1]
    j = int(np.searchsorted(c, target))
    if p[j] != percentile95(f[None], a[None])[0]:
        raise ValueError("P95 と主面の順位の不一致")
    return dict(
        face_id=int(ids[j]) + 1,
        p95_MPa=p[j],
        area_mm2=c[-1],
        normal_N=f.sum(),
        face_area_mm2=a[ids[j]],
        face_load_N=f[ids[j]],
        distance_to_low_mm2=target - (c[j - 1] if j else 0),
        distance_to_high_mm2=c[j] - target,
        next_low_MPa=p[j - 1] if j else None,
        next_high_MPa=p[j + 1] if j + 1 < len(p) else None,
    )


def sampling_series(rows):
    """同じ XPLT の同一姿勢で順位面を精査した各積分則の結果を照合する。"""
    groups = {}
    for row in rows:
        key = row["id"], row["contact"], row["phase"], float(row["angle_deg"])
        label = row["method"]
        n = int(row["points"] or row["order"] or 0)
        if not (
            (label == "solver" and not row["points"] and not row["order"])
            or (label == "section" and n in (4, 8) and not row["points"])
            or (label == "fixed" and n > 0 and not row["order"])
        ):
            raise ValueError("順位の検算に未知の積分則があります")
        item = groups.setdefault(key, {})
        if (label, n) in item:
            raise ValueError("順位の検算に重複があります")
        a, f, p, total, load, lo, hi = (
            float(row[k])
            for k in (
                "face_area_mm2",
                "face_load_N",
                "p95_MPa",
                "area_mm2",
                "normal_N",
                "distance_to_low_mm2",
                "distance_to_high_mm2",
            )
        )
        if (
            not np.isfinite([a, f, p, total, load, lo, hi]).all()
            or not 0 < a <= total + 1e-12
            or not 0 <= f <= load + 1e-12
            or not 0 <= lo <= 0.95 * total + 1e-12
            or not 0 <= hi <= 0.05 * total + 1e-12
            or not np.isclose(lo + hi, a, atol=1e-12, rtol=1e-10)
            or not np.isclose(p, f / a, atol=1e-12, rtol=1e-10)
            or int(row["face_id"]) < 1
            or (row["next_low_MPa"] and not float(row["next_low_MPa"]) <= p)
            or (row["next_high_MPa"] and not float(row["next_high_MPa"]) >= p)
        ):
            raise ValueError("順位面の圧力と累積面積が整合しません")
        item[label, n] = row
    for item in groups.values():
        if (
            not {("solver", 0), ("section", 4), ("section", 8)} <= item.keys()
            or not any(k == "fixed" for k, _ in item)
            or len({r["xplt_sha256"] for r in item.values()}) != 1
        ):
            raise ValueError("同一出典の積分則が揃っていません")
    return groups


def sampling_pair(groups, rank):
    """同じ 2 試行で両方の積分則を比較できる姿勢だけを返す。"""
    keys = [(rank[s], *motion_key(rank)[2:]) for s in ("first", "second")]
    if any(k not in groups for k in keys):
        return None
    a, b = (groups[k] for k in keys)
    if a.keys() != b.keys():
        raise ValueError("2 試行の順位の検算に同じ積分則を指定してください")
    for name, group in zip(("first", "second"), (a, b), strict=True):
        r = group["solver", 0]
        if (
            rank["method"] != "solver"
            or r["xplt_sha256"] != rank[name + "_xplt"]
            or int(r["face_id"]) != int(rank[name + "_face"])
            or any(
                not np.isclose(float(r[k]), float(rank[name + "_" + k]), atol=1e-11, rtol=1e-9)
                for k in ("area_mm2", "normal_N", "p95_MPa")
            )
        ):
            raise ValueError("順位面の精査と面圧分解の出典または結果が一致しません")
    return [
        [
            method,
            n,
            *[
                [
                    int(r["face_id"]),
                    float(r["p95_MPa"]),
                    float(r["distance_to_low_mm2"]),
                    float(r["distance_to_high_mm2"]),
                ]
                for r in (a[method, n], b[method, n])
            ],
        ]
        for method, n in sorted(a, key=lambda k: (("solver", "section", "fixed").index(k[0]), k[1]))
    ]


def primary_grids(d, key):
    """主面の組織名、下面か、接触から外れる遠位列数。節点順を含めて入力と照合。"""
    reverse = d.case.reverse
    if key in ("p1_dorsal", "p2_dorsal"):
        if reverse:
            raise ValueError("主面が骨の三角形です")
        parts = [(name, True, 0) for name in d.sheets]
    elif key == "fds_p2":
        parts = [("fds_radial", False, 1), ("fds_ulnar", False, 1)]
    elif key == "fdp_a3":
        parts = [("fdp", True, 0) if reverse else ("a3", False, 0)]
    elif key in ("fds_radial_fdp", "fds_ulnar_fdp"):
        parts = [("fdp", False, 0) if reverse else (key.removesuffix("_fdp"), True, 0)]
    else:
        raise ValueError("未知の主面です")
    expected = []
    (primary, shell_back), _ = d.contacts[key]
    for name, bottom, omit in parts:
        sheet = d.sheets[name]
        q = sheet.surface(bottom)
        if shell_back != (bottom and not sheet.solid):
            raise ValueError("接触の主面の表裏が一致しません")
        expected.append(q[:, : q.shape[1] - omit].reshape(-1, 4))
    if not np.array_equal(np.concatenate(expected), primary.reshape(-1, 4)):
        raise ValueError("主面の節点または要素順が一致しません")
    return parts


def verify_rules(deck, log):
    """XML の要求と実際に初期化した主面のルールを照合する。"""
    case = deck.case
    expected = [
        (case.contact_points, int(faces.size // 4))
        for (faces, _), _ in deck.contacts.values()
        if faces.shape[-1] == 4 and case.contact_points != 4
    ]
    actual = re.findall(r"^fs_quad_points = (\d+), quad4 faces = (\d+)\s*$", log, re.MULTILINE)
    if [(int(n), int(count)) for n, count in actual] != expected:
        raise ValueError("P01 の接触積分点数または主面の数が求解ログと一致しません")
    sections = re.findall(r"^fs_section_order = (\d+), quad4 faces = (\d+)\s*$", log, re.MULTILINE)
    required = (
        [(case.section_order, int(faces.size // 4)) for (faces, _), _ in deck.contacts.values()]
        if case.section_order
        else []
    )
    if [(int(n), int(count)) for n, count in sections] != required:
        raise ValueError("P01 の接触区間の積分次数または主面の数が求解ログと一致しません")
    paired = re.findall(
        r"^fs_paired_order = (\d+), primary = (\d+), secondary = (\d+), weights = 0\.5 0\.5\s*$",
        log,
        re.MULTILINE,
    )
    expected_paired = [
        (case.section_order, a.size // 4, b.size // 4)
        for name, ((a, _), (b, _)) in deck.contacts.items()
        if case.paired_contact and name != "fds_p2"
    ]
    if [tuple(map(int, rec)) for rec in paired] != expected_paired or log.count("fs_paired_order =") != len(paired):
        raise ValueError("両面積分の対象・次数・面積重みが求解ログと一致しません")
    variation = re.findall(r"^fs_variation = (\d+)\s*$", log, re.MULTILINE)
    variant = CONTACT_TANGENTS.index(case.contact_tangent)
    required = [str(variant) for _ in expected_paired if variant]
    if variation != required or log.count("fs_variation =") != len(required):
        raise ValueError("両面積分の接線が求解ログと一致しません")
    switches = re.findall(r"fs_tensor_penalty\s+\.+\s*:\s*(?:yes|no) \(([01])\)", log)
    # 追加設定のない R5 はこのパラメータを出力しない。
    if not switches and case.contact_points == 4 and not case.tensor_penalty and not case.section_order:
        return
    # 主面入替時の手動係数はそのまま。FDS と P2 の主面は入れ替えず、自動係数を使う。
    expected_switches = [
        str(int(case.tensor_penalty and (not case.reverse or name == "fds_p2"))) for name in deck.contacts
    ]
    if switches != expected_switches:
        raise ValueError("P01 の法線コンプライアンスの設定が求解ログと一致しません")


def samples(trial):
    """全時刻の内部場は保持せず、三つの軟部接触の主面だけを取り出す。"""
    d = trial.deck
    ref = np.concatenate([p[0] for p in d.pieces.values()])
    ix = d.base_indices[d.case.preload :]
    result = {}
    for index, (name, (primary, _)) in enumerate(d.contacts.items()):
        if name == "fds_p2":
            continue
        ids = primary[0].reshape(-1, 4)
        values = [
            trial.fields["fs " + k, 2 * index + 1][ix, :, 0] for k in ("normal load", "contact area", "peak pressure")
        ]
        result[name] = ref[ids - 1], values
    return result


def distribution(load, area, peak, p95):
    """高圧側から積算し、上位 5% の面積を超える面で P95 を再検算する。"""
    ids = np.flatnonzero(area > 0)
    if not ids.size:
        raise ValueError("P95 の照合姿勢に接触面がありません")
    pressure = load[ids] / area[ids]
    order = np.argsort(-pressure, kind="stable")
    ids, pressure = ids[order], pressure[order]
    cumulative = np.cumsum(area[ids])
    cut = int(np.searchsorted(cumulative, cumulative[-1] * 0.05, side="right"))
    if not np.isclose(pressure[cut], p95, rtol=1e-10, atol=1e-12):
        raise ValueError("面ごとの積算と P95 が一致しません")
    return {
        i: dict(
            normal_N=load[i],
            area_mm2=area[i],
            mean_MPa=pressure[j],
            peak_MPa=peak[i],
            cumulative_area_fraction=cumulative[j] / cumulative[-1],
            p95_face=j == cut,
        )
        for j, i in enumerate(ids)
    }


def trace(data, records, faces):
    """片方だけが接触する面も残す。表面の初期形状と要素の並びを両方チェックする。"""
    for pair in data["pairs"]:
        a, b = pair["first"], pair["second"]
        if pair["axis"] != "solid_layers" or a not in faces or b not in faces:
            continue
        first, second = data["names"][a], data["names"][b]
        for contact, (ref, _) in faces[a].items():
            if not np.array_equal(ref, faces[b][contact][0]):
                raise ValueError("立体の層数変更で主面の分割または初期形状が変わりました")
            diff = pair["curves"][contact + "_p95_MPa"]
            if not diff["defined"]:
                continue
            branch, angle = diff["branch"], diff["angle_deg"]
            rows = {}
            for key, name, label in ((a, first, "first"), (b, second, "second")):
                t = records[name].samples[int(branch == "extension"), angle]
                fields = (v[t].astype(float) for v in faces[key][contact][1])
                rows[name] = distribution(*fields, diff[label + "_value"])
            for i in sorted(rows[first].keys() | rows[second].keys()):
                x, y, z = ref[i].mean(axis=0)
                for name, active in rows.items():
                    yield dict(
                        first=first,
                        second=second,
                        inputs_accepted=pair["inputs_accepted"],
                        contact=contact,
                        phase=branch,
                        angle_deg=angle,
                        face_id=i + 1,
                        x0_mm=x,
                        y0_mm=y,
                        z0_mm=z,
                        name=name,
                        **active.get(i, dict(normal_N=0, area_mm2=0, p95_face=False)),
                    )


def motion_key(row):
    return row["first"], row["second"], row["contact"], row["phase"], float(row["angle_deg"])


def motion_values(row, rank):
    """厚さ方向の仮想変形と順位面の独立な再積分から、同じ姿勢の内訳を検算する。"""
    if (
        motion_key(row) != motion_key(rank)
        or row.get("axis", "solid_layers") != rank.get("axis", "solid_layers")
        or rank["method"] != "solver"
        or any(row[k] != rank[k] for k in ("first_xplt", "second_xplt", "at_peak"))
    ):
        raise ValueError("変形と面圧分解の出典または姿勢が不一致です")
    for k in ("first_p95_MPa", "second_p95_MPa", "integration_MPa", "direct_stiffness_MPa", "equilibrated_shape_MPa"):
        if rank.get(k) and not np.isclose(float(row[k]), float(rank[k]), atol=1e-11, rtol=1e-9, equal_nan=True):
            raise ValueError("変形と面圧分解の再積分値が不一致です")
    names = ["mid", "primary_length", "primary_tilt"]
    if row["contact"] in ("fds_radial_fdp", "fds_ulnar_fdp", "fdp_a3"):
        names.extend(("secondary_length", "secondary_tilt"))
    size, missing = int(row["combinations"]), int(row["missing"])
    if size != 2 ** len(names) or not 0 <= missing <= size or bool(missing) == bool(row.get("mid_MPa")):
        raise ValueError("仮想変形の組合せ数または欠測処理が不正です")
    if missing:
        return {}
    values = {}
    for k in names:
        mean, low, high = [float(row[k + s + "_MPa"]) for s in ("", "_min", "_max")]
        if not np.isfinite([mean, low, high]).all() or not low - 1e-12 <= mean <= high + 1e-12:
            raise ValueError("形状を交換した寄与の範囲が不正です")
        values[k] = mean
    if not np.isclose(sum(values.values()), float(row["equilibrated_shape_MPa"]), atol=1e-12, rtol=1e-10):
        raise ValueError("表面運動と変形による差の和が一致しません")
    return values


def pressure_moments(table):
    """実接触面積、面平均・面内積分による二つの有効面積と元の面圧順位。"""
    data = np.asarray(table, dtype=float)
    if data.ndim != 2 or data.shape[1] < 5 or not len(data) or not np.isfinite(data).all():
        raise ValueError("全主面で面積、荷重、圧力の二乗積分が必要です")
    area, load, peak, potential, square = data[:, :5].T
    if np.any(data[:, :5] < 0) or np.any(square[load == 0]):
        raise ValueError("圧力の積分に負値または無荷重での二乗項があります")
    rank = pressure_interval(area, load)
    if rank is None:
        return dict(
            area_mm2=0.0,
            normal_N=0.0,
            mean_MPa=None,
            face_effective_mm2=0.0,
            effective_mm2=0.0,
            loaded=0,
            p95_MPa=None,
            face_id=None,
            maximum_gap_mm=float(peak.max()),
        )
    face_square = np.divide(load**2, area, out=np.zeros_like(load), where=area > 0)
    # Cauchy-Schwarz を全体だけでなく各面で確認する。
    if np.any(face_square > square * (1 + 2e-10)) or square.sum() <= 0:
        raise ValueError("面平均での二乗積分が求積点から求めた値を超えています")
    q = load.sum()
    return dict(
        area_mm2=float(area.sum()),
        normal_N=float(q),
        mean_MPa=float(q / area.sum()),
        face_effective_mm2=float(q**2 / face_square.sum()),
        effective_mm2=float(q**2 / square.sum()),
        loaded=int(np.count_nonzero(area)),
        p95_MPa=rank["p95_MPa"],
        face_id=rank["face_id"],
        maximum_gap_mm=float(peak.max()),
    )


def localized_pressure(before, after):
    """P95 の差を平均面圧、同じ面での相対圧、面の交代に分ける。前後を入れ替えると各項の符号も逆になる。"""
    if len(before) != len(after):
        raise ValueError("同じ主面での接触履歴が必要です")
    a, b = (pressure_moments(t) for t in (before, after))
    i, j = a["face_id"], b["face_id"]
    result = {side + "_" + k: v for side, record in (("first", a), ("second", b)) for k, v in record.items()}
    result.update(defined=i is not None and j is not None, switched=None, shared=False)
    if not result["defined"]:
        return result
    indices = [i - 1, j - 1]
    delta = b["p95_MPa"] - a["p95_MPa"]
    result.update(switched=i != j, delta_MPa=delta)
    result.update(mean_pressure_effects(result))
    left, right = (np.asarray(t, dtype=float)[indices, :2] for t in (before, after))
    if min(left[:, 0].min(), right[:, 0].min()) <= 0:
        return result
    # 旧面、新面の両方を追う。離れている時刻にゼロ面圧を仮定しない。
    p, q = (t[:, 1] / t[:, 0] for t in (left, right))
    u, v = a["mean_MPa"], b["mean_MPa"]
    shape_before, shape_after = p / u, q / v
    factor = (shape_before.mean() + shape_after.mean()) / 2
    A, B = a["area_mm2"], b["area_mm2"]
    F, G = a["normal_N"], b["normal_N"]
    terms = dict(
        load_part_MPa=factor * (G - F) * (1 / A + 1 / B) / 2,
        area_part_MPa=factor * (G + F) * (1 / B - 1 / A) / 2,
        profile_part_MPa=(shape_after - shape_before).mean() * (u + v) / 2,
        selection_part_MPa=(p[1] - p[0] + (q[1] - q[0])) / 2,
    )
    if abs(sum(terms.values()) - delta) > 2e-11 * max(1.0, abs(p).max(), abs(q).max()):
        raise ValueError("順位の前後を対称に追ったときの和が P95 の差と異なります")
    return result | terms | dict(shared=True, first_on_second_MPa=p[1], second_on_first_MPa=q[0])


def match_normal_load(area, pressure, stiffness, target):
    """接触した点の法線貫入から同じ長さを引き、圧力の正部の積分を指定値にする。

    変形や接触面の向きを動かさない診断。元の領域を広げる操作は、非接触域の
    間隙が得られないため行わない。無荷重ではオフセットが一意に定まらない。
    """
    a, p, k = (np.asarray(q, dtype=float) for q in (area, pressure, stiffness))
    if (
        a.ndim != 1
        or not len(a)
        or a.shape != p.shape
        or a.shape != k.shape
        or not all(np.isfinite(q).all() and (q > 0).all() for q in (a, p, k))
        or not np.isfinite(target)
        or target <= 0
    ):
        raise ValueError("荷重の照合には正の面積、圧力、剛性、荷重が必要です")
    load = float((a * p).sum())
    if not np.isfinite(load):
        raise ValueError("法線荷重が非有限です")
    if target > load:
        return None
    # F(h)=Σ a_i max(p_i−k_i h,0) はゼロまで連続、単調減少、区分線形かつ凸。
    # 負勾配を接触中の標本から取り直すと、解を越えずに近付く。
    shift = 0.0
    current = p
    for _ in range(80):
        if abs(load - target) <= 1.0e-12 * target:
            return shift, current
        slope = float((a * k)[current > 0].sum())
        if not slope > 0 or not np.isfinite(slope):
            break
        shift += (load - target) / slope
        current = np.maximum(p - k * shift, 0.0)
        load = float((a * current).sum())
    raise ArithmeticError("圧力の正部の積分が指定した法線荷重と一致しません")
