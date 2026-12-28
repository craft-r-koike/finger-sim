"""保存節点から表面応力を含む接触の平衡を再構成し、係数・層数・積分次数を一つずつ比較。"""

from __future__ import annotations

import argparse
import csv
import json
import runpy
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from fingersim.fem import worker

here = Path(__file__).parent
calc = runpy.run_path(str(here / "check-pip-trace.py"))
summary = runpy.run_path(str(here / "summarize-pip-strip.py"))
common = runpy.run_path(str(here / "summarize-pip-bond-refinement.py"))


@dataclass(order=True, frozen=True)
class Case:
    depth: int
    width: int
    length: int
    order: int
    segments: int
    parts: int
    pn: float
    scale: float
    prune: bool
    penalty: float

    def __post_init__(self):
        if (
            not all(type(v) is int and v in (1, 2, 4, 8) for v in (self.width, self.depth, self.length, self.parts))
            or type(self.order) is not int
            or type(self.segments) is not int
            or any(type(v) not in (int, float) for v in (self.scale, self.pn, self.penalty))
            or self.order not in (2, 4, 8)
            or self.segments not in (2, 4, 8, 16, 32)
            or self.pn not in (0, 0.5, 1)
            or (self.parts == 1 and self.pn)
            or self.scale not in (0, 1)
            or type(self.prune) is not bool
            or self.penalty not in (0.5, 1, 2, 4, 8)
        ):
            raise ValueError("表面応力を含む接触試験の条件が不正です")

    def level(self, axis):
        return self.width if axis == "plane" else getattr(self, axis)

    def refine(self, axis):
        if axis == "plane":
            return (
                replace(self, width=2 * self.width, length=2 * self.length) if self.width == self.length < 8 else None
            )
        if axis not in ("depth", "width", "length", "segments", "order", "penalty", "parts"):
            return None
        value = 2 * self.level(axis)
        if value > (32 if axis == "segments" else 8):
            return None
        return replace(self, **{axis: value})


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def check(a, b, label):
    if np.shape(a) != np.shape(b) or not np.allclose(a, b, atol=1e-10, rtol=1e-9):
        raise ValueError(f"局所立体の復元時に不一致 {label}")


def check_reproduction(baseline, meta, rows, x):
    """応力項の寄与を取り除いた対照は同一の親・同一格子のペナルティ解と照合。"""
    original = json.loads((baseline / "source.json").read_text())
    c = meta["model"]
    if (
        original["parent"] != meta["parent"]
        or c["scale"]
        or c["penalty"] not in original["penalties"]
        or original["grid"] != meta["grid"]
        or original["conditions"]["material"] != "inherited"
        or original["conditions"]["span"] != "middle"
        or original["conditions"]["bone_parts"] != c["parts"]
        or any(original["conditions"][k] != c[k] for k in ("depth", "width", "length", "order", "pn"))
    ):
        raise ValueError("同じ条件の既存のペナルティ法が必要です")
    base = [r for r in read(baseline / "strip.csv") if float(r["penalty"]) == c["penalty"]]
    pos = np.load(baseline / f"positions-{c['penalty']:g}.npy", mmap_mode="r", allow_pickle=False)
    if (
        not base
        or original["steps"] != list(range(meta["parent"]["mandatory"]))
        or len(base) != len(original["steps"])
        or [int(r["step"]) for r in base] != original["steps"]
        or pos.shape != (len(base), *meta["grid"])
        or np.shape(x) != (len(meta["steps"]), *meta["grid"])
        or len(rows) != len(meta["steps"])
    ):
        raise ValueError("ペナルティ法の記録時刻または格子が不一致です")
    if not summary["accepted"](base):
        raise ValueError("単独検査を通過した既存解が必要です")
    e = []
    for k, i in enumerate(meta["steps"]):
        a, b = rows[k], base[i]
        if a["step"] != b["step"] or a["angle_deg"] != b["angle_deg"] or a["phase"] != b["phase"]:
            raise ValueError("ペナルティ法の対応する保存姿勢が不一致です")
        if a["face_id"] != b["face_id"] or bool(a["p95_MPa"]) != bool(b["p95_MPa"]):
            raise ValueError("ペナルティ法に戻したときに順位面または接触の有無が変わります")
        e.append(
            [
                np.linalg.norm(pos[i] - x[k], axis=-1).max(),
                abs(float(a["load_N"]) - float(b["load_N"])),
                abs(float(a["p95_MPa"]) - float(b["p95_MPa"])) if a["p95_MPa"] else 0.0,
            ]
        )
    movement, load, p95 = np.max(e, axis=0)
    if not (movement <= 1e-6 and load <= 0.001 and p95 <= 0.001):
        raise ValueError("ペナルティ法を再現できていません")
    return dict(zero_dx_mm=movement, zero_load_error_N=load, zero_p95_error_MPa=p95)


def verify(folder, ref, baseline=None):
    meta = json.loads((folder / "source.json").read_text())
    if meta["hashes"] != {k: worker.digest(folder / k) for k in ("positions.npy", "trace.csv", "faces.npy")}:
        raise ValueError("表面応力・節点・接触面の保存情報が一致しません")
    case = Case(**meta["model"])
    c = ref.case
    steps = meta["steps"]
    if (
        meta["parent"] != ref.source
        or type(meta["full"]) is not bool
        or not steps
        or any(type(i) is not int for i in steps)
        or sorted(set(steps)) != steps
        or steps[-1] >= len(c.times)
        or (meta["full"] and steps != list(range(len(c.times))))
        or (not meta["full"] and steps[0] < c.preload)
    ):
        raise ValueError("参照元または検査時刻が異なります")
    patch, coarse, first, end, d, meshes = calc["make"](ref, meta["model"])
    states, trace = [np.load(folder / (k + ".npy"), mmap_mode="r", allow_pickle=False) for k in ("positions", "faces")]
    data = read(folder / "trace.csv")
    if (
        list(patch.shape) != meta["grid"]
        or states.shape != (len(steps), *patch.shape)
        or trace.shape != (len(steps), len(patch.faces), 12)
        or len(data) != len(steps)
    ):
        raise ValueError("配列の形状または履歴長が不正です")
    rows, forces, contacts = [], [], []
    for k, (i, old) in enumerate(zip(steps, data, strict=True)):
        if int(old["step"]) != i or float(old["angle_deg"]) != c.angles[i]:
            raise ValueError("指定姿勢の順序が異なります")
        if old["solved"] == "False":
            if not old["failure"] or not (np.isnan(states[k]).all() and np.isnan(trace[k]).all()):
                raise ValueError("失敗した試験に計算値が混在しています")
            continue
        if (
            old["solved"] != "True"
            or old.get("failure")
            or int(old["iterations"]) < 0
            or int(old["continuation"]) not in (0, 4)
        ):
            raise ValueError("平衡状態または改訂回数の記録が不正です")
        seed = calc["strip"]["refine"](coarse + ref.displacement[i, :, :, first : end + 1], patch.factors)
        s = patch.evaluate(states[k], case.penalty, tangent=False)
        check(s.trace, trace[k], "各主面の荷重と面積")
        r, force = calc["describe"](patch, s, ref, i, first, seed)
        r["continuation"] = int(old["continuation"])
        rows.append(r)
        forces.append(force)
        contacts.append(s.contact[patch.grid[0]])
    complete = meta["full"] and len(rows) == len(data)
    if complete:
        audit = calc["history"](d, meshes, states, np.array(forces), np.array(contacts), rows)
        if json.loads(json.dumps(audit, default=lambda v: v.item())) != meta["audit"]:
            raise ValueError("法線方向の貫入・増分間・反力仕事の検算が不一致です")
    elif meta["audit"]:
        raise ValueError("往復の全状態が揃っていません")
    for r, prior in zip(rows, (row for row in data if row["solved"] == "True"), strict=True):
        for k, v in r.items():
            if k not in prior or not common["check_value"](v, prior[k]):
                raise ValueError(f"局所の平衡点で保存量が異なります {folder} {r['step']} {k}")
    info = dict(
        trial=folder.name,
        parent=c.key,
        **asdict(case),
        full=meta["full"],
        complete=complete,
        states=len(data),
        solved=len(rows),
        retries=sum(r["continuation"] > 0 for r in rows),
        accepted=complete and summary["accepted"](data),
        violations=data[0]["violations"] if complete else ("failed" if len(rows) != len(data) else "snapshots_only"),
        xplt_sha256=ref.source["xplt_sha256"],
        positions_sha256=meta["hashes"]["positions.npy"],
    )
    if not case.scale and len(rows) == len(data):
        if baseline is None:
            raise ValueError("表面応力を無効にした対照の参照解が必要です")
        info.update(check_reproduction(baseline, meta, data, states))
    for name in (
        "normal_upper_mm",
        "solver_error_N",
        "moment_residual_N_mm",
        "force_residual_N",
        "load_N",
        "max_active_open_mm",
        "open_load_N",
        "p95_MPa",
        "weighted_abs_gap_mm",
        "area_mm2",
        "unloaded_overlap_area_mm2",
        "peak_work_fraction",
        "peak_net_work_fraction",
    ):
        info["max_" + name] = max((r[name] for r in rows if r.get(name) is not None), default=None)
    loaded = [r for r in rows if r["load_N"] > 0]
    info["min_lower_J"] = min((r["lower_J"] for r in rows), default=None)
    info["contact_steps"] = len(loaded)
    if loaded:

        def total(k):
            return sum(r[k] for r in loaded)

        info.update(
            load_weighted_open=total("open_load_N") / total("load_N"),
            active_residual_relative=np.sqrt(total("active_residual_sq") / total("load_squared")),
            load_weighted_gap_mm=total("weighted_abs_gap_N_mm") / total("load_N"),
        )
    return case, info, data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--baseline", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    ref = calc["window"]["read_reference"](args.parent)
    if len({p.name for p in args.folders}) != len(args.folders):
        raise ValueError("試行名が重複しています")
    trials, series, history = [], {}, []
    for folder in args.folders:
        case, info, data = verify(folder, ref, args.baseline)
        if info["complete"]:
            if case in series:
                raise ValueError("同一条件を重複して集計しています")
            series[case] = data
        trials.append(info)
        history.extend(dict(trial=folder.name, **r) for r in data)
        print(len(trials), folder.name, info["solved"], info["violations"] or "ok", flush=True)
    pairs = dict(summary["measure"](ref.case, series))
    comparisons = list(summary["differences"](pairs))
    trends = list(summary["trends"](pairs))
    args.out.mkdir(parents=True)
    for key, seq in (("trials", trials), ("steps", history), ("differences", comparisons), ("trends", trends)):
        if seq:
            common["write"](args.out / f"trace-{key}.csv", seq)
    rejects = sum(r["full"] and not r["accepted"] for r in trials)
    print(len(trials), "runs", rejects, "rejected", len(trends), "trends")
    if rejects or any(r["solved"] != r["states"] for r in trials):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
