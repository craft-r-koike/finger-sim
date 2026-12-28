"""積分点の正部を使う局所接触試験。節点、主面、往復記録から整合性を再検査する。"""

from __future__ import annotations

import argparse
import csv
import json
import runpy
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from fingersim.fem.pip.pressure import pressure_interval

mixed = runpy.run_path(str(Path(__file__).with_name("summarize-pip-weighted.py")))
strip, window, values = (mixed[k] for k in ("strip", "window", "values"))


@dataclass(frozen=True, order=True)
class Model(mixed["Model"]):
    lumped: bool

    def refine(self, axis):
        # Switching between mass matrices does not form a refinement sequence.
        return self if axis == "lumped" else super().refine(axis)

    def validate(self):
        if (
            type(self.lumped) is not bool
            or any(k not in (1, 2, 4, 8) for k in (self.depth, self.width, self.length, self.bone_parts))
            or self.order not in (2, 4, 8)
            or not 0 < self.constant_MPa_mm < np.inf
        ):
            raise ValueError("不正な射影条件です")


def audit_step(model, r, saved, shape):
    model.validate()
    p, law, area, q = (saved[k] for k in ("traction", "projection_error", "area", "measures"))
    if (
        p.shape != (shape[1] * shape[2],)
        or p.shape != law.shape
        or p.shape != area.shape
        or q.shape != ((shape[1] - 1) * (shape[2] - 1), 12)
        or not all(np.isfinite(v).all() for v in (p, law, area, q))
        or (area <= 0).any()
        or (q[:, :8] < 0).any()
        or (q[:, 10] < 0).any()
        or (q[:, 5] > q[:, 1] + 1e-13).any()
        or (abs(q[:, 8]) > q[:, 4] + 1e-13).any()
        or (q[:, 3] * q[:, 0] + 1e-13 < q[:, 1] ** 2).any()
        or (q[:, 6] * q[:, 0] + 1e-13 < q[:, 1]).any()
        or (q[:, 0].astype(bool) != q[:, 1].astype(bool)).any()
    ):
        raise ValueError("積分点の面圧・荷重・面積を確認できません")
    residual = law * area
    if np.linalg.norm(residual) >= 1.0e-9 or np.max(abs(law)) >= 1.0e-8:
        raise ValueError("補助変数の釣り合いが不成立です")
    A, F, _, square, local, open_force, _, _, signed, work, l2, first = q.sum(0)
    # lambda は符号付き。総荷重、二乗ノルム、正部の恒等式を個別に確認する。
    constant = first - F
    dual = (area @ p**2 if model.lumped else l2) - work
    product = square - work - model.constant_MPa_mm * signed
    if (
        not np.allclose(
            [constant, dual, product, first], [residual.sum(), p @ residual, 0, area @ p], atol=2e-10, rtol=1e-11
        )
        or not np.allclose(q[:, 3] - q[:, 9], model.constant_MPa_mm * q[:, 8], atol=2e-10, rtol=1e-11)
        or l2 > area @ p**2 + 2e-10
    ):
        raise ValueError("節点の射影と面積分が不整合です")
    data = dict(
        area_mm2=A,
        load_N=F,
        grouped_load_N=F,
        grouped_area_mm2=A,
        lambda_min_MPa=p.min(),
        lambda_max_MPa=p.max(),
        peak_sample_pressure_MPa=q[:, 6].max(),
        solver_peak_mm=q[:, 2].max(),
        projection_error_MPa=np.max(abs(law)),
        projection_error_N=np.linalg.norm(residual),
        constant_test_N=constant,
        multiplier_test_N2_mm2=dual,
        product_error_N2_mm2=product,
        integrated_complementarity_N_mm=signed,
        local_complementarity_N_mm=local,
        effective_area_mm2=F**2 / square if F else 0,
        loaded_open_side_N=open_force,
        loaded_open_peak_mm=q[:, 7].max(),
    )
    if F:
        data.update(
            p95_MPa=pressure_interval(q[:, 0], q[:, 1])["p95_MPa"],
            weighted_abs_gap_mm=local / F,
            loaded_open_fraction=open_force / F,
        )
    elif any(r[k] for k in ("p95_MPa", "weighted_abs_gap_mm", "loaded_open_fraction")):
        raise ValueError("非接触時に面圧の記録があります")
    if not np.allclose([float(r[k]) for k in data], list(data.values()), atol=1e-11, rtol=1e-11):
        raise ValueError("節点・主面と集計表の記録が一致しません")


def read(reference, folders):
    return mixed["read"](reference, folders, model_type=Model, check=audit_step, name="projected")


def trials(c, output):
    for m, seq in sorted(output.items()):
        active = [r for r in seq if float(r["load_N"]) > 0]
        f = values(active, "load_N")
        if not len(f):
            raise ValueError("接触姿勢がありません")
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
            max_projection_error_MPa=max(values(seq, "projection_error_MPa")),
            min_lambda_MPa=min(values(seq, "lambda_min_MPa")),
            max_lambda_MPa=max(values(seq, "lambda_max_MPa")),
            peak_sample_pressure_MPa=max(values(seq, "peak_sample_pressure_MPa")),
            max_complementarity_N_mm=max(abs(values(seq, "integrated_complementarity_N_mm"))),
            max_local_complementarity_N_mm=max(values(seq, "local_complementarity_N_mm")),
            max_weighted_abs_gap_mm=max(values(active, "weighted_abs_gap_mm")),
            loaded_open_fraction_sum=values(active, "loaded_open_side_N").sum() / f.sum(),
            peak_MPa=max(values(active, "p95_MPa")),
            work_fraction=seq[0]["peak_work_fraction"],
        )


def split_folders(folders):
    complete, failed = [], []
    for folder in folders:
        with (folder / "projected.csv").open() as f:
            rows = list(csv.DictReader(f))
        meta = json.loads((folder / "source.json").read_text())
        if not rows or [int(r["step"]) for r in rows] != meta["steps"]:
            raise ValueError("保存姿勢に欠落があります")
        stops = [r for r in rows if r["solved"] != "True"]
        if not stops:
            complete.append(folder)
            continue
        for r in stops:
            if r["solved"] != "False" or not r["failure"]:
                raise ValueError("未収束理由が欠落しています")
            failed.append(dict(**meta["model"], step=r["step"], angle_deg=r["angle_deg"], failure=r["failure"]))
    return complete, failed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    complete, failed = split_folders(args.folders)
    args.out.mkdir(parents=True, exist_ok=False)
    if failed:
        strip["write"](args.out / "projected-failures.csv", failed)
    if complete:
        c, output = read(args.reference, complete)
        pairs = dict(strip["measure"](c, output))
        for name, rows in [
            ("trials", trials(c, output)),
            ("differences", strip["differences"](pairs)),
            ("trends", strip["trends"](pairs)),
        ]:
            strip["write"](args.out / f"projected-{name}.csv", rows)
    if failed:
        raise SystemExit("未収束試行は姿勢ごとに記録し、全曲線の比較から除外しました")


if __name__ == "__main__":
    main()
