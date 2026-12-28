"""局所立体での重み付き接触。活動集合の係数、積分次数、分割を独立に比較する。"""

from __future__ import annotations

import argparse
import csv
import json
import runpy
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import numpy as np

from fingersim.fem.pip.pressure import pressure_interval

strip = runpy.run_path(str(Path(__file__).with_name("summarize-pip-strip.py")))
window = strip["window"]
values = window["values"]


@dataclass(frozen=True, order=True)
class Model:
    depth: int
    width: int
    length: int
    bone_parts: int
    order: int
    constant_MPa_mm: float

    def level(self, axis):
        return self.width if axis == "plane" else getattr(self, axis)

    def refine(self, axis):
        if axis == "plane":
            return replace(self, width=self.width * 2, length=self.length * 2)
        return replace(self, **{axis: 2 * self.level(axis)})


def audit_step(model, r, saved, shape):
    p, gap, area, q = (saved[k] for k in ("traction", "gap", "area", "measures"))
    if (
        p.shape != gap.shape
        or area.shape != gap.shape
        or p.shape != (shape[1] * shape[2],)
        or q.shape != ((shape[1] - 1) * (shape[2] - 1), 8)
        or not all(np.isfinite(v).all() for v in (p, gap, area, q))
        or (area < 0).any()
        or (p < 0).any()
        or (area[p > 0] <= 0).any()
        or q[:, 6].any()
        or (q[:, 4:6] < 0).any()
        or (q[:, 5] > q[:, 1] + 1.0e-13).any()
    ):
        raise ValueError("正の節点圧力・投影・面積を確認できません")
    # 保存した節点の状態から再計算する。符号付きの相補性と |g| の積分を区別。
    trial = p + model.constant_MPa_mm * gap
    err = max(abs(p - np.maximum(trial, 0)))
    if err >= 1e-8 or max(gap) >= 1e-9 or np.any((trial > 0) != (p > 0)):
        raise ValueError("重み付き法線接触の相補性を満たしません")
    A, F, _, square, local, open_force, *_ = q.sum(0)
    interval = pressure_interval(q[:, 0], q[:, 1])
    data = dict(
        active_nodes=(p > 0).sum(),
        kkt_error_MPa=err,
        lambda_max_MPa=p.max(),
        max_active_mean_gap_mm=np.max(abs(gap[p > 0]), initial=0.0),
        max_weighted_penetration_mm=np.max(gap, initial=0.0),
        integrated_complementarity_N_mm=np.dot(gap * area, p),
        local_complementarity_N_mm=local,
        loaded_open_side_N=open_force,
        loaded_open_peak_mm=q[:, 7].max(),
        load_N=F,
        area_mm2=A,
        effective_area_mm2=F**2 / square if F else 0.0,
        grouped_load_N=F,
        grouped_area_mm2=A,
        solver_peak_mm=q[:, 2].max(),
    )
    if F:
        if square <= 0 or interval is None:
            raise ValueError("正の法線荷重に対応する圧力の記録がありません")
        data.update(
            p95_MPa=interval["p95_MPa"],
            weighted_abs_gap_mm=local / F,
            loaded_open_fraction=open_force / F,
        )
    elif any(r[k] for k in ("p95_MPa", "weighted_abs_gap_mm", "loaded_open_fraction")) or A:
        raise ValueError("離隔状態に面圧の記録があります")
    if not np.isclose(area @ p, F, atol=1e-11, rtol=1e-11) or not np.allclose(
        [float(r[key]) for key in data], list(data.values()), atol=1e-11, rtol=1e-11
    ):
        raise ValueError("節点・主面と集計表の記録が一致しません")


def read(reference, folders, *, model_type=Model, check=audit_step, name="weighted"):
    cases, prior = window["load"]([reference], "penalty")
    replay = list(window["replay"](cases, prior, "penalty"))
    if len(replay) != 1 or not replay[0]["reproduced"] or not replay[0]["accepted"] or replay[0]["span"] != "middle":
        raise ValueError("同じ両端の運動での全姿勢の局所再現試験が必要です")
    c = cases[replay[0]["parent"]]
    seq = prior[c.key, "middle", 1, c.layer_spacing]
    output = {}
    for folder in folders:
        meta = json.loads((folder / "source.json").read_text())
        model = meta["model"]
        spec = model_type(**{k.name: model[k.name] for k in fields(model_type)})
        audit = json.loads((folder / "audit.json").read_text())
        with (folder / f"{name}.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        if (
            spec in output
            or meta["steps"] != list(range(len(seq)))
            or len(seq) != len(rows)
            or not audit
            or any(r["solved"] != "True" or r["failure"] for r in rows)
        ):
            raise ValueError("条件が重複したか、求解できなかった姿勢があります")
        for parent, r in zip(seq, rows, strict=True):
            strip["aligned"](parent, dict(r, span="middle"))
            if any(str(v) != r[k] for k, v in model.items()):
                raise ValueError("記録と条件が異なります")
            r["accepted"] = r["local_checks_passed"]
            with np.load(folder / f"state-{r['step']}.npz", allow_pickle=False) as state:
                check(spec, r, state, meta["grid"])
        if (
            window["accepted"](rows) != audit["checks"]["accepted"]
            or np.max(values(rows, "solver_error_N")) >= 1e-9
            or np.min(values(rows, "minimum_J")) <= 0
            or not np.isfinite(values(rows, "normal_upper_mm")).all()
            or (window["accepted"](rows) and np.max(values(rows, "normal_upper_mm")) > 0.031)
        ):
            raise ValueError("立体の釣り合い・体積・貫入の検査が不整合です")
        output[spec] = rows
    return c, output


def trials(c, output):
    for m, seq in sorted(output.items()):
        active = [r for r in seq if float(r["load_N"]) > 0]
        f = values(active, "load_N")
        if not len(f):
            raise ValueError("接触した姿勢がありません")
        yield dict(
            parent=c.key,
            **asdict(m),
            local_checks_passed=window["accepted"](seq),
            violations=seq[0]["violations"],
            steps=len(seq),
            touching=len(f),
            minimum_J=min(values(seq, "minimum_J")),
            max_gap_mm=max(values(seq, "normal_upper_mm")),
            max_residual_N=max(values(seq, "solver_error_N")),
            max_kkt_error_MPa=max(values(seq, "kkt_error_MPa")),
            max_active_mean_gap_mm=max(values(seq, "max_active_mean_gap_mm")),
            max_complementarity_N_mm=max(abs(values(seq, "integrated_complementarity_N_mm"))),
            max_local_complementarity_N_mm=max(values(seq, "local_complementarity_N_mm")),
            max_weighted_abs_gap_mm=max(values(active, "weighted_abs_gap_mm")),
            loaded_open_fraction_sum=values(active, "loaded_open_side_N").sum() / f.sum(),
            peak_MPa=max(values(active, "p95_MPa")),
            work_fraction=seq[0]["peak_work_fraction"],
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path, help="同じ端面での局所倍率試験の CSV")
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    c, output = read(args.reference, args.folders)
    pairs = dict(strip["measure"](c, output))
    args.out.mkdir(parents=True, exist_ok=False)
    for name, rows in [
        ("trials", trials(c, output)),
        ("differences", strip["differences"](pairs)),
        ("trends", strip["trends"](pairs)),
    ]:
        strip["write"](args.out / f"weighted-{name}.csv", rows)


if __name__ == "__main__":
    main()
