"""接触圧と表面の法線応力の差を、面圧の判定とは独立に全往復で集計する。"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from fingersim.fem import worker
from fingersim.fem.pip.model import PipCase
from fingersim.fem.pip.traction import reduce_fields

FIELDS = (
    "face_area_mm2",
    "active_mm2",
    "load_N",
    "trace_N",
    "full_trace_N",
    "pressure_sq",
    "q1_residual_sq",
    "active_residual_sq",
    "open_residual_sq",
    "full_residual_sq",
)
PAIRS = (("p1_dorsal", "p2_dorsal"), ("fds_radial_fdp", "fds_ulnar_fdp", "fdp_a3", "fds_p2"))
ORDERS = (4, 8)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def aggregate(seq, prefix):
    """姿勢ごとに現在面積で積分した二乗値を足す。時間や角度を積分した量にはしない。"""
    rows = [r for r in seq if int(r["samples"])]
    if not rows:
        return {}
    values = {n: np.array([float(r[prefix + "_" + n]) for r in rows]) for n in FIELDS}
    if (
        any(not np.isfinite(v).all() for v in values.values())
        or any((values[n] <= 0).any() for n in ("pressure_sq", "face_area_mm2", "active_mm2", "load_N"))
        or not np.allclose(
            values["full_residual_sq"],
            values["active_residual_sq"] + values["open_residual_sq"],
            rtol=1e-10,
            atol=1e-12,
        )
    ):
        raise ValueError("接触域の積分に不整合があります")
    overall = reduce_fields(values)
    overall["max_sign_diff_MPa"] = float(np.max(np.abs((values["load_N"] - values["trace_N"]) / values["active_mm2"])))
    # 一部だけ接触する面でも離隔部の二乗積分に差し引き誤差があり得る。隠さず別途保存。
    for k in ("active", "open", "full", "q1"):
        column = values[k + "_residual_sq"]
        overall[k + "_negative_count"] = int(np.count_nonzero(column < 0))
        overall[k + "_negative_sum"] = float(column[column < 0].sum())
    return {prefix + "_" + k: v for k, v in overall.items()}


def compare(rows, key="solver"):
    other = key + "_p95_MPa"
    paired = [r for r in rows if r["p95_MPa"] and r[other]]
    info = {
        key + "_same_contact": sum(bool(r["p95_MPa"]) == bool(r[other]) for r in rows),
        key + "_common": len(paired),
        key + "_swaps": sum(int(r["face"]) != int(r[key + "_face"]) for r in paired),
    }
    if paired:
        p = np.array([[float(r[k]) for k in ("p95_MPa", other)] for r in paired])
        d = abs(p[:, 0] - p[:, 1])
        info[key + "_p95_max_difference_MPa"] = d.max()
        info[key + "_at_step"] = paired[int(d.argmax())]["step"]
    return info


def steps(c):
    t = c.angles.argmax()
    return [("f" if i <= t else "e") + f"{c.angles[i]:g}" for i in range(c.preload, len(c.times))]


def identify(folder, kind):
    source = json.loads((folder / "case.json").read_text())
    c = PipCase(**source["case"])
    if c.reverse or c.section_order != 4 or not c.layers:
        raise ValueError("通常の向き・区間4点の立体を使ってください")
    info = json.loads((folder / "worker.json").read_text())
    if info["returncode"] or source["input_sha256"] != worker.digest(folder / "input/model.feb"):
        raise ValueError("未完了または別の入力です")
    digest = info["files"]["solve.xplt"]
    if digest != worker.digest(folder / "raw/solve.xplt"):
        raise ValueError("親の一次出力が異なります")
    accepted = json.loads((folder / "results/checks.json").read_text())
    if "normal_gap" not in accepted:
        raise ValueError("面内の最大貫入の検査が必要です")
    return c, dict(
        id=c.key,
        xplt_sha256=digest,
        kind=kind,
        level=c.level,
        layers=c.layers,
        layer_spacing=c.layer_spacing,
        support_resolution=c.support_resolution,
        support_layers=c.support_layers,
        mount=c.central_mount,
        penalty=c.penalty,
        edge=c.fds_edges,
        nominal=c.nominal_penalty,
        accepted=all(q["ok"] for q in accepted.values()),
    )


def verify(rows, source, c, pairs):
    sequence = steps(c)
    if not rows or len(rows) != len(sequence) * len(ORDERS) * len(pairs):
        raise ValueError("指定姿勢、次数または組の欠落です")
    collect = defaultdict(dict)
    whole_orders = {int(r["whole_order"]) for r in rows}
    if len(whole_orders) != 1 or next(iter(whole_orders)) < 2:
        raise ValueError("全域の積分次数が途中で変わっているか不正です")
    for r in rows:
        order, name, step = int(r["order"]), r["contact"], r["step"]
        bucket = collect[name, order]
        count = int(r["samples"])
        solver_load, solver_area = float(r["solver_load_N"]), float(r["solver_area_mm2"])
        if (
            source["id"] != r["id"]
            or source["xplt_sha256"] != r["xplt_sha256"]
            or order not in ORDERS
            or name not in pairs
            or step in bucket
            or step not in sequence
            or not np.isclose(float(step[1:]), float(r["angle_deg"]), rtol=0, atol=1e-9)
            or count < 0
            or bool(r["p95_MPa"]) != bool(r["face"])
            or bool(r["face"]) != bool(count)
            or bool(r["solver_p95_MPa"]) != bool(r["solver_face"])
            or not np.isfinite([solver_load, solver_area]).all()
            or min(solver_load, solver_area) < 0
            or bool(solver_load) != bool(r["solver_face"])
            or bool(solver_area) != bool(r["solver_face"])
            or any(
                r[face] and (int(r[face]) < 1 or not 0 < float(r[p]) < np.inf)
                for face, p in (("face", "p95_MPa"), ("solver_face", "solver_p95_MPa"))
            )
        ):
            raise ValueError("接触相手、主面、姿勢、次数または出典の不一致です")
        if r["p95_MPa"] and (
            not 0 < float(r["rank_active_mm2"]) <= float(r["all_active_mm2"])
            or not 0 < float(r["rank_load_N"]) <= float(r["all_load_N"])
            or not np.isclose(
                float(r["p95_MPa"]), float(r["rank_load_N"]) / float(r["rank_active_mm2"]), rtol=1e-10, atol=1e-11
            )
        ):
            raise ValueError("順位面に与えられた圧力が不正です")
        bucket[step] = r
    for name in pairs:
        for order in ORDERS:
            if list(collect[name, order]) != sequence:
                raise ValueError("屈曲・伸展を含む全指定姿勢が必要です")
        coarse = collect[name, ORDERS[0]]
        fine = collect[name, ORDERS[1]]
        for k in sequence:
            if any(
                coarse[k][j] != fine[k][j]
                for j in ("solver_p95_MPa", "solver_face", "solver_load_N", "solver_area_mm2")
            ):
                raise ValueError("再積分の間で求解結果が変わっています")
        for order in ORDERS:
            seq = list(collect[name, order].values())
            trial = dict(
                **source,
                contact=name,
                order=order,
                whole_order=next(iter(whole_orders)),
                steps=len(seq),
                touching=sum(bool(r["face"]) for r in seq),
            )
            for prefix in ("all", "rank"):
                trial.update(aggregate(seq, prefix))
            trial.update(compare(seq))
            trial.update(
                compare(
                    [q | dict(q8_p95_MPa=fine[q["step"]]["p95_MPa"], q8_face=fine[q["step"]]["face"]) for q in seq],
                    "q8",
                )
            )
            for k in ("load_max_err_N", "area_max_err_mm2"):
                if k in seq[0]:
                    trial[k] = max(float(q[k] or 0) for q in seq)
            yield trial


def local(parent, ref, csvfile, folder):
    info = json.loads((folder / "source.json").read_text())
    cfg = info["conditions"]
    if (
        cfg["parent"] != ref["id"]
        or cfg["parent_xplt_sha256"] != ref["xplt_sha256"]
        or cfg["order"] != 4
        or cfg["material"] != "inherited"
        or not ref["accepted"]
    ):
        raise ValueError("切断面、材料または全体モデルが不正です")
    rows = read(csvfile)
    if {float(r["penalty"]) for r in rows} != set(info["penalties"]):
        raise ValueError("局所の倍率が不一致です")
    checks = json.loads((folder / "audit.json").read_text())
    for k in info["penalties"]:
        accepted = checks[str(float(k))]["checks"]["accepted"]
        digest = worker.digest(folder / f"positions-{k:g}.npy")
        seq = [r for r in rows if float(r["penalty"]) == k]
        if any(
            r["positions_sha256"] != digest
            or r["accepted"] != str(accepted)
            or not 0 <= float(r["residual_N"]) < 1e-9
            or any(float(r[w]) != cfg[w] for w in ("width", "length", "depth", "bone_parts", "pn"))
            for r in seq
        ):
            raise ValueError("局所の計算条件または釣り合いが不一致です")
        entry = ref | dict(
            id=folder.name,
            positions_sha256=digest,
            accepted=accepted,
            depth=cfg["depth"],
            width=cfg["width"],
            length=cfg["length"],
            bone_parts=cfg["bone_parts"],
            pn=cfg["pn"],
            layers=cfg["depth"] * parent.layers,
            penalty=k,
        )
        yield from verify(seq, entry, parent, ("p1_dorsal",))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trial", nargs=2, type=Path, action="append", metavar=("JOB", "CSV"), default=[])
    p.add_argument("--parent", type=Path)
    p.add_argument("--strip", nargs=2, type=Path, action="append", metavar=("FOLDER", "CSV"), default=[])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if not (a.trial or a.strip) or (a.strip and not a.parent):
        p.error("全体試験または局所試験と親を指定してください")
    summary = []
    fields = []
    for job, file in a.trial:
        c, meta = identify(job, "whole")
        summary.extend(verify(read(file), meta, c, PAIRS[int(c.volar)]))
        fields.append((file, meta))
        print(job.name, len(summary), flush=True)
    if a.strip:
        c, meta = identify(a.parent, "strip")
        for folder, file in a.strip:
            summary.extend(local(c, meta, file, folder))
            fields.append((file, meta))
            print(folder.name, len(summary), flush=True)
    if len({(r["kind"], r["id"], r["penalty"], r["contact"], r["order"]) for r in summary}) != len(summary):
        raise ValueError("集計する試験が重複しています")
    a.out.mkdir(exist_ok=False, parents=True)
    write(a.out / "traction-summary.csv", summary)
    write(
        a.out / "traction-sources.csv",
        [dict(name=f.name, sha256=worker.digest(f), parent=m["id"], xplt_sha256=m["xplt_sha256"]) for f, m in fields],
    )


if __name__ == "__main__":
    main()
