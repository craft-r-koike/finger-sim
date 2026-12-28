"""連成解の面圧差を、元の順位面、同じ区画での順位、子面内の偏りに分ける。"""

from __future__ import annotations

import argparse
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker

here = Path(__file__).parent
cp = runpy.run_path(str(here / "check-pip-coupled-pressure.py"))
rank = runpy.run_path(str(here / "check-pip-rank.py"))
audit = cp["audit"]


def split_pressure(a, b, parent):
    """初めの順位面を固定して F/A を分解。子面の順位から選ばれる親面も別に追う。"""
    if (
        a.ndim != 2
        or b.ndim != 2
        or a.shape[1] != 2
        or b.shape[1] != 2
        or parent.shape != (len(b),)
        or parent.dtype.kind not in "iu"
        or not len(a)
        or np.any(parent >= len(a))
        or np.any(parent < 0)
        or np.any(np.bincount(parent, minlength=len(a)) == 0)
    ):
        raise ValueError("主面と親の対応が不正です")
    # 子の順序のまま出入りを調べてから面積・荷重を集約。面積ゼロの面の圧は補わない。
    p, i = rank["state"](a)
    r, k = rank["state"](b)
    coarse = np.column_stack([np.bincount(parent, weights=field) for field in b.T])
    if not np.allclose(coarse.sum(0), b.sum(0), atol=1e-12, rtol=1e-12):
        raise ValueError("親面へ戻す際に面積または荷重が失われました")
    q, j = rank["state"](coarse)
    result = rank["decomposition"](a, coarse)
    row = {"parent_" + name: (None if not np.isfinite(v) else v) for name, v in result.items()}
    row.update(
        matched=(i is None) == (k is None),
        defined=i is not None and k is not None,
        first_MPa=p[i] if i is not None else None,
        second_MPa=r[k] if k is not None else None,
    )
    if k is not None:
        g = int(parent[k])
        row.update(
            child_face=k + 1,
            child_parent=g + 1,
            child_area_mm2=b[k, 0],
            child_force_N=b[k, 1],
            group_area_mm2=coarse[g, 0],
            group_force_N=coarse[g, 1],
            group_pressure_MPa=q[g],
            group_change_MPa=q[g] - q[j],
            local_MPa=r[k] - q[g],
            regrouped_MPa=r[k] - q[j],
            child_area_share=b[k, 0] / coarse[g, 0],
            child_force_share=b[k, 1] / coarse[g, 1] if coarse[g, 1] > 0 else None,
        )
    if not row["defined"]:
        return row
    row.update(delta_MPa=r[k] - p[i], same_parent=bool(g == i), tracked=bool(coarse[i, 0] > 0))
    if row["tracked"]:
        row.update(
            load_MPa=result["tracked_load_contribution_MPa"],
            area_MPa=result["tracked_area_contribution_MPa"],
            rank_MPa=result["face_switch_MPa"],
            selected_MPa=q[g] - q[i],
        )
        total = sum(row[field + "_MPa"] for field in ("load", "area", "rank", "group_change", "local"))
        if not np.isclose(total, row["delta_MPa"], atol=1.0e-11, rtol=1.0e-9):
            raise ValueError("順位面を追跡した分解が不一致です")
    if not np.isclose(result["signed_change_MPa"] + row["regrouped_MPa"], row["delta_MPa"], atol=1.0e-11, rtol=1.0e-9):
        raise ValueError("区画を入れ替えた差が一致しません")
    return row


def verify_trial(r, score):
    common = [v for v in r if v["defined"]]
    if not common:
        raise ValueError("比較できる面圧がありません")
    top = max(common, key=lambda t: abs(t["delta_MPa"]))
    if (
        score["valid"] != "True"
        or score["defined"] != "True"
        or int(score["points"]) != len(r)
        or int(score["unmatched"]) != sum(not v["matched"] for v in r)
    ):
        raise ValueError("収束曲線と接触した姿勢の数が一致しません")
    cp["same"](
        [abs(top["delta_MPa"]), top["first_MPa"], top["second_MPa"], top["angle_deg"]],
        [float(score[t]) for t in ("max_abs", "first_value", "second_value", "angle_deg")],
        "最大差の姿勢",
    )
    if top["phase"] != score["branch"]:
        raise ValueError("屈曲と伸展が一致しません")
    for t in r:
        t["peak"] = t is top
    return top | dict(
        ok=score["ok"],
        relative=score["relative"],
        unmatched=score["unmatched"],
        active=len(common),
        tracked_count=sum(v["tracked"] for v in common),
        identical_parent_count=sum(v["same_parent"] for v in common),
    )


def rank_axis(a, b):
    """法線係数または拘束だけを変えた場合も、同じ材料面を追跡する。"""
    change = audit["changed_axes"](a.params, b.params)
    if change not in (["scale"], ["tie_sections"]):
        return cp["native_axis"](a, b)
    (axis,) = change
    if (
        axis == "scale"
        and not 0 < a.params["scale"] < b.params["scale"]
        or audit["reverse_comparison"](axis, a.params[axis], b.params[axis])
        or not np.array_equal(a.model.X, b.model.X)
    ):
        raise ValueError("同じ初期形状で法線係数を増やすか一組織の拘束を追加してください")
    for key, ids in a.model.grid.items():
        if not np.array_equal(ids, b.model.grid[key]):
            raise ValueError("同一格子の材料面が必要です")
        cp["same"](a.model.bodies[key][3], b.model.bodies[key][3], "材料軸")
    for key in cp["keys"]:
        for m in (0, 1):
            if not np.array_equal(a.model.surfaces[key][m], b.model.surfaces[key][m]):
                raise ValueError("係数または拘束の比較で面の順序が違います")
    return axis


def analyze(source, series, folder):
    trial, eps, _, _ = source
    rows = audit["records"](folder / "loop-trials.csv")
    verified = {(r["trial"], r["source"]): r["accepted"] for r in rows}
    scores = audit["records"](folder / "loop-curves.csv")
    if len(verified) != len(rows) or len(series) < 2 or len(set(series)) != len(series):
        raise ValueError("比較する試行の数または重複を確認してください")
    a = cp["Trial"](series[0], trial, eps, verified)
    for loc in series[1:]:
        b = cp["Trial"](loc, trial, eps, verified)
        axis = rank_axis(a, b)
        steps = cp["poses"](a, None)
        if steps != cp["poses"](b, None) or len(a.steps) != len(b.steps):
            raise ValueError("姿勢数が異なります")
        for i in range(len(a.steps)):
            if any(a.steps[i][k] != b.steps[i][k] for k in ("index", "phase", "time_s", "angle_deg", "prescribed")):
                raise ValueError("姿勢の条件が違います")
        for key in cp["keys"]:
            idx = cp["native_mapping"](a, b, key)
            if axis in ("curved", "scale", "tie_sections") and not np.array_equal(idx, np.arange(len(a.area[key][0]))):
                raise ValueError("同じ格子の面が一対一で対応しません")
            rr = []
            for i in steps:
                a.original(i, key)
                b.original(i, key)
                values = split_pressure(a.area[key][i], b.area[key][i], idx)
                rr.append(
                    dict(
                        first=a.name,
                        second=b.name,
                        first_sha256=a.proof,
                        second_sha256=b.proof,
                        axis=axis,
                        spacing=b.params["fds_spacing"],
                        low=a.params[axis],
                        high=b.params[axis],
                        step=i,
                        contact=key,
                        phase=a.steps[i]["phase"],
                        angle_deg=float(a.steps[i]["angle_deg"]),
                        **values,
                    )
                )
            valid = [
                s
                for s in scores
                if (s["first_id"], s["second_id"], s["axis"], s["quantity"]) == (a.name, b.name, axis, key + "_p95_MPa")
            ]
            if len(valid) != 1:
                raise ValueError("対応する収束曲線を一意に選べません")
            peak = verify_trial(rr, valid[0])
            print(a.name, b.name, key, peak["relative"], peak.get("tracked"), flush=True)
            yield rr, peak
        a = b


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("checks", type=Path, help="check-pip-loop.py の検算済みの系列")
    p.add_argument("series", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = list(analyze(cp["pulley"]["reference"](a.parent, coupled=True), a.series, a.checks))
    a.out.mkdir(parents=True)
    audit["write"](a.out / "curves.csv", [r for table, _ in result for r in table])
    audit["write"](a.out / "peaks.csv", [peak for _, peak in result])
    jobs.save(
        a.out / "diagnostic.json",
        dict(
            diagnostic_only=True,
            input_files={name: worker.digest(a.checks / name) for name in ("loop-trials.csv", "loop-curves.csv")},
            files={name: worker.digest(a.out / name) for name in ("curves.csv", "peaks.csv")},
        ),
    )
    print(len(result), "comparisons")


if __name__ == "__main__":
    main()
