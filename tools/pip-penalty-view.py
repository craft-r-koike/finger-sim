"""同じ材料面での接触係数と再平衡の寄与を可視化する。入力は再投影で検算した結果。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from fingersim.fem.pip.pressure import pressure_interval

LABELS = {
    "fds_radial_fdp": ["橈側 FDS", "FDP"],
    "fds_ulnar_fdp": ["尺側 FDS", "FDP"],
    "fdp_a3": ["A3", "FDP"],
    "fds_p2": ["FDS", "中節骨"],
}
TERMS = ("stiffness", "primary_motion", "secondary_motion")


def values(r):
    """一つの順列でも途中で非接触になる場合、三項の合計には使わない。"""
    if r["total"] != 6 or not 0 <= r["within"] <= r["defined"] <= 6:
        raise ValueError("法線係数と二つの面の順列数が不正です")
    terms = []
    limits = []
    if r["defined"] == 6:
        for k in TERMS:
            low, mean, high = (float(r[k + s + "_MPa"]) for s in ("_min", "", "_max"))
            if not np.isfinite([low, mean, high]).all() or not low - 1e-12 <= mean <= high + 1e-12:
                raise ValueError("寄与の範囲と平均が一致しません")
            terms.append(mean)
            limits.append([low, high])
        if not np.isclose(sum(terms), r["signed_change_MPa"], atol=1e-12, rtol=1e-10):
            raise ValueError("三項の和が端点間の面圧差と一致しません")
    if any((k + "_MPa" in r) != bool(terms) for k in TERMS):
        raise ValueError("一部非接触の状態で寄与が定義されています")
    change = r.get("signed_change_MPa")
    pair = []
    if change is not None:
        pair = [r["direct_stiffness_MPa"], r["joint_motion_MPa"]]
        if not np.isclose(sum(pair), change, atol=1e-12, rtol=1e-10):
            raise ValueError("二項の和が端点間の面圧差と一致しません")
    return dict(
        terms=terms,
        limits=limits,
        two=pair,
        within=r["within"],
        defined=r["defined"],
        gap=r["maximum_gap_mm"],
        change=change,
    )


def surface_mesh(a, b, k, s):
    """同一の材料面を両条件で切り出す。全姿勢の接触面と隣に一節点を持つ面を保持する。"""
    xyz, ids = a.points[k, s]
    uvw, other = b.points[k, s]
    first, second = a.raw[k, s], b.raw[k, s]
    if not np.array_equal(ids, other) or xyz.shape != uvw.shape or first.shape != second.shape:
        raise ValueError("節点または主面の対応が不正です")
    active = (first[..., 0] > 0) | (second[..., 0] > 0)
    if not np.any(active):
        raise ValueError("立体表示できる接触面がありません")
    neighbors = np.isin(ids, ids[np.any(active, axis=0)]).any(axis=1)
    nodes, mesh = np.unique(ids[neighbors], return_inverse=True)
    faces = np.flatnonzero(neighbors)
    bundle = dict(ids=(faces + 1).tolist(), cells=mesh.reshape(-1, 4).tolist(), frames=[])
    if not (np.isfinite(xyz[:, nodes]).all() and np.isfinite(uvw[:, nodes]).all()):
        raise ValueError("節点位置が不正です")
    for m, x in ((first, xyz), (second, uvw)):
        entries = []
        for raw, y in zip(m, x, strict=True):
            rank = pressure_interval(*raw.T)
            pick = np.flatnonzero(raw[faces, 0] > 0)
            if len(pick) != np.count_nonzero(raw[:, 0]):
                raise ValueError("表示から接触面が欠落しています")
            info = [] if rank is None else [rank[h] for h in ("face_id", "p95_MPa", "normal_N", "area_mm2")]
            entries.append(
                dict(
                    xyz=np.rint(y[nodes] * 1e6).astype(np.int64).ravel().tolist(),
                    active=[[int(j), *raw[faces[j]]] for j in pick],
                    p=info,
                )
            )
        bundle["frames"].append(entries)
    return bundle


def keyed(rows, names):
    out = {tuple(r[k] for k in names): r for r in rows}
    if len(rows) != len(out):
        raise ValueError("同じ接触、面、姿勢または積分次数が重複しています")
    return out


def unpack(a, b, results):
    names = ("contact", "side", "phase", "angle_deg")
    poses = keyed(results["poses"], names)
    probes = keyed(results["projections"], (*names, "order"))
    curves = keyed(results["curves"], names[:2])
    if a.case.section_order != 4 or not np.isclose(b.case.penalty, 2 * a.case.penalty, rtol=1e-12, atol=0):
        raise ValueError("4 点積分で係数を 2 倍にした対照を指定してください")
    if a.case.reverse or set(a.params) != set(LABELS):
        raise ValueError("標準の向きの掌側接触を指定してください")
    if len(poses) != len(a.raw) * len(a.poses) or len(probes) != 2 * len(poses) or len(curves) != len(a.raw):
        raise ValueError("姿勢、接触、積分次数に過不足があります")
    table = []
    summary = []
    groups = []
    for k, s in a.raw:
        side = "secondary" if s else "primary"
        curve = curves[k, side]
        g = surface_mesh(a, b, k, s)
        g.update(
            contact=k,
            side=side,
            names=LABELS[k],
            which=s,
            limit=a.limits[k],
            kn=a.params[k][0],
            error=curve["relative"],
            threshold=curve["limit"],
            series=[],
        )
        change = []
        checks = []
        for i, tag in enumerate(a.poses):
            phase = "extension" if tag[0] == "e" else "flexion"
            angle = float(tag[1:])
            point = (k, side, phase, angle)
            d = poses[point]
            for j, prefix in enumerate(("first", "second")):
                rank = g["frames"][j][i]["p"]
                if d.get(prefix + "_face") != (rank[0] if rank else None) or not np.isclose(
                    d[prefix + "_p95_MPa"], rank[1] if rank else np.nan, atol=1e-12, rtol=1e-10, equal_nan=True
                ):
                    raise ValueError("表示する面の番号か面圧に不一致があります")
            r, t = (probes[*point, q] for q in (4, 8))
            dx, dy = values(r), values(t)
            if any(h["peak"] != d["peak"] or h["ratio"] != 2 or h["gap_limit_mm"] != g["limit"] for h in (r, t)):
                raise ValueError("最大差の姿勢、接触係数または貫入の上限に不一致があります")
            if d["peak"]:
                g["peak"] = i
            shifts = (
                [x - y for x, y in zip(dx["terms"], dy["terms"], strict=True)] if dx["terms"] and dy["terms"] else []
            )
            change.append(d.get("signed_change_MPa"))
            checks.append(dx)
            g["series"].append(dict(phase=phase, angle=angle, base=dx, fine=dy))
            table.append(
                dict(
                    contact=k,
                    side=side,
                    phase=phase,
                    angle_deg=angle,
                    peak=d["peak"],
                    first_face=d.get("first_face"),
                    second_face=d.get("second_face"),
                    first_p95_MPa=d.get("first_p95_MPa") if d.get("first_face") else None,
                    second_p95_MPa=d.get("second_p95_MPa") if d.get("second_face") else None,
                    change_MPa=change[-1],
                    defined=dx["defined"],
                    within=dx["within"],
                    gap_limit_mm=g["limit"],
                    gap_max_mm=dx["gap"],
                    **{key + "_MPa": r.get(key + "_MPa") for key in (*TERMS, "direct_stiffness", "joint_motion")},
                    check_defined=dy["defined"],
                    check_within=dy["within"],
                    max_change_terms_MPa=max(map(abs, shifts), default=None),
                )
            )
        if sum(v["peak"] for v in table if v["contact"] == k and v["side"] == side) != 1:
            raise ValueError("最大差を取る姿勢が一意に指定されていません")
        top = g["peak"]
        if not np.isclose(abs(change[top]), curve["max_abs"], atol=1e-12, rtol=1e-10):
            raise ValueError("最大差と指定姿勢に不一致があります")
        both = sum(v is not None for v in change)
        both_kn = [v for v in checks if v["defined"] == 6 and v["within"] == 6]
        summary.append(
            dict(
                contact=k,
                side=side,
                positions=len(a.poses),
                common=both,
                unmatched=curve["unmatched"],
                neither=len(a.poses) - both - curve["unmatched"],
                six_defined=sum(v["defined"] == 6 for v in checks),
                six_within=len(both_kn),
                positive=sum(v is not None and v > 0 for v in change),
                negative=sum(v is not None and v < 0 for v in change),
                over_limit=sum(v is not None and abs(v) > curve["limit"] for v in change),
                motion_reduces=sum(v["terms"][1] + v["terms"][2] < 0 for v in both_kn),
                phase=curve["branch"],
                angle_deg=curve["angle_deg"],
                signed_change_MPa=change[top],
                max_abs_MPa=curve["max_abs"],
                limit_MPa=curve["limit"],
                relative=curve["relative"],
            )
        )
        groups.append(g)
    return dict(groups=groups, inputs=[dict(key=m.case.key, xplt=m.sha) for m in (a, b)]), table, summary


def render(a, b, results, out):
    assets = Path(__file__).with_name("pip-diagnostics")
    data, table, summary = unpack(a, b, results)
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    text = (assets / "penalty.html").read_text()
    for token, source in (("CSS", "penalty.css"), ("JS", "penalty.js")):
        text = text.replace("/*" + token + "*/", (assets / source).read_text())
    (out / "index.html").write_text(text.replace("/*DATA*/", raw))
    return dict(contributions=table, summary=summary)
