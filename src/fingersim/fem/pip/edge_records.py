"""P95 を担った面と自由縁との位置関係を、求解時の出力に対応付ける。"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

TISSUES = {"fds_radial_fdp": "fds_radial", "fds_ulnar_fdp": "fds_ulnar", "fdp_a3": "a3"}
ZONES = ("fixed", "p95", "all")
WIDTHS = (25, 50, 100, 200)


def measurements(row, zone, side, tissue):
    prefix = f"{zone}_{side}_"
    if not row[prefix + "tissue"]:
        if int(row["samples"]) and zone != "fixed":
            raise ValueError("接触した面の位置が欠落しています")
        return None
    if row[prefix + "tissue"] != tissue:
        raise ValueError("測定位置の組織が不一致です")
    distances = [float(row[prefix + k]) for k in ("boundary_mm", "cell_edge_mm")]
    fractions = [float(row[prefix + f"within_{v}_um"]) for v in WIDTHS]
    if (
        not np.isfinite(distances + fractions).all()
        or min(distances + fractions) < 0
        or max(fractions) > 1 + 1e-12
        or np.any(np.diff(fractions) < -1e-12)
    ):
        raise ValueError("自由縁までの距離または荷重比が不正です")
    return [round(t, 9) for t in distances + fractions]


def values(row, replay=False):
    pre = "" if replay else "solver_"
    area, load = [float(row[pre + name]) for name in ("area_mm2", "load_N")]
    face = int(row[pre + "face"] or 0)
    p = float(row[pre + "p95_MPa"]) if face else None
    if (
        not np.isfinite([area, load]).all()
        or (face and (face < 0 or min(area, load, p) <= 0 or not np.isfinite(p)))
        or (not face and (area or load or row[pre + "p95_MPa"]))
    ):
        raise ValueError("面圧・面積・法線荷重の出力が不一致です")
    return dict(rank=face, p=p, a=area, force=load)


def record(rows, tissue):
    if sorted(rows) != [4, 8]:
        raise ValueError("区間 4 点と 8 点の位置照合が必要です")
    original = values(rows[4])
    if original != values(rows[8]):
        raise ValueError("再積分時の出典が一致しません")
    result = dict(**original, re={})
    for n, r in rows.items():
        updated = values(r, replay=True)
        if (int(r["samples"]) > 0) != bool(updated["rank"]):
            raise ValueError("再積分時の接触点の有無が不一致です")
        for zone in ZONES:
            pair = [measurements(r, zone, "primary", tissue), measurements(r, zone, "other", "fdp")]
            if (pair[0] is None) != (pair[1] is None):
                raise ValueError("主面と相手面の対応が欠落しています")
            updated[zone] = pair if pair[0] is not None else None
        if original["rank"] == updated["rank"] and updated["fixed"] != updated["p95"]:
            raise ValueError("同じ順位面の位置が異なります")
        result["re"][n] = updated
    return result


def edge_series(rows, statuses, registry):
    """試験台帳の ID・一次出力・屈伸の方向を照合した上で全姿勢を返す。"""
    data = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        uid, k, pose, n = r["id"], r["contact"], r["step"], int(r["order"])
        if uid not in statuses or statuses[uid][1] != r["xplt_sha256"]:
            raise ValueError("自由縁の集計と試験台帳の出典が異なります")
        if k not in TISSUES or float(r["angle_deg"]) != float(pose[1:]) or n in data[uid][k, pose]:
            raise ValueError("接触名・姿勢・再積分の次数が不一致または重複しています")
        data[uid][k, pose][n] = r

    output = {}
    for uid, groups in data.items():
        if uid not in registry:
            raise ValueError(f"自由縁の試験条件が登録されていません {uid}")
        c = registry[uid]
        if not c.volar or not c.layers or not c.section_order or c.reverse or c.increment != 1:
            raise ValueError("1 度刻みの通常向きでの掌側立体の区間積分試験が必要です")
        angles = c.angles[c.preload :]
        steps = [("f" if i <= angles.argmax() else "e") + f"{angle:g}" for i, angle in enumerate(angles)]
        if set(groups) != {(k, step) for k in TISSUES for step in steps}:
            raise ValueError("接触組と屈伸の指定姿勢に過不足があります")
        output[uid] = dict(
            uid=uid,
            status=statuses[uid][0],
            sha=statuses[uid][1],
            penalty=c.penalty,
            layers=c.layers,
            level=c.level,
            load=c.load,
            edge=c.fds_edges,
            order=c.section_order,
            nominal=c.nominal_penalty,
            graded=c.layer_spacing,
            grid=c.volar_grid,
            section=c.fdp_section,
            width=c.fdp_width_factor,
            **({"length": c.fdp_length_factor} if c.fdp_length_factor != 1 else {}),
            a3=c.a3_refinement,
            contacts={k: [record(groups[k, s], part) for s in steps] for k, part in TISSUES.items()},
        )
    return output


def check_frame(frame, info):
    if (frame["rank"] or 0) != info["rank"]:
        raise ValueError("面圧分布と自由縁を調べた面番号が異なります")
    for key in ("a", "force", "p"):
        if frame[key] is None and info[key] is None:
            continue
        if frame[key] is None or info[key] is None or not np.isclose(frame[key], info[key], rtol=2e-6, atol=2e-7):
            raise ValueError("面圧分布と自由縁に対応する圧力・荷重・面積が不一致です")
