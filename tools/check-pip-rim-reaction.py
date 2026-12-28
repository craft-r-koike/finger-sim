"""同じ姿勢を通る付着縁の二つの履歴で、節点力・合力・モーメント・拘束の交代を照合する。"""

from __future__ import annotations

import argparse
import json
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip import rim_subcells

here = Path(__file__).parent
jump = runpy.run_path(str(here / "check-pip-rim-jump.py"))
basis = runpy.run_path(str(here / "check-pip-contact-basis.py"))
path, io = jump["path"], jump["io"]


def pairing(root, cfg, case, peak, steps):
    """完了前の異なる履歴も、保存鎖と両端の釣り合いを再計算して対照にする。"""
    config = json.loads((root / "input.json").read_text())
    begin = config["begin"]
    if begin not in ("zero", "turn") or config != (cfg | dict(begin=begin)):
        raise ValueError("比較元の形状、積分か接触候補が異なります")
    last = root / "diagnostic.json"
    if last.exists():
        _, states = jump["verify_history"](root, json.loads(last.read_text()), config, case, peak)
    else:
        if begin != "zero":
            raise ValueError("途中計算は無負荷からの履歴だけを読み出せます")
        order = path["path_indices"](len(case.times), peak, begin, max(steps))
        predictions = []
        for i in order:
            stamp = root / f"step-{i:03}.json"
            if not stamp.exists():
                break
            mode = json.loads(stamp.read_text()).get("prediction")
            if mode is not None:
                predictions.append((i, mode))
        methods = path["strategies"](predictions, order)
        states = path["verified_states"](root, config, order, methods)
    if not all(str(i) in states for i in steps):
        raise ValueError("比較対象の姿勢が未計算です")
    return {str(i): states[str(i)] for i in steps}


def inspect(m, h, states, other):
    x, a = states
    y, b = other
    if not np.array_equal(x[m.cut], y[m.cut]) or not np.array_equal(y[m.bottom], m.X[m.bottom]):
        raise ValueError("比較する端面または骨の変位が違います")
    if h.locked(x, a) or h.locked(y, b):
        raise ValueError("接触点が壁辺に沿う反力を人工的に支えています")
    report, u, v = basis["states"](m, h, x, a, y, b)
    for endpoint, field, mu in zip(report["endpoints"], [x, y], [b, a], strict=True):
        # 相補性を検査しても、壁上の標本に沿う反力が残る場合は交換不可。
        trial = endpoint["cross"]
        trial["locked"] = bool(h.locked(field, mu))
        trial["accepted"] = trial["accepted"] and not trial["locked"]
    return report, u, v


def run(a):
    m, h, _, head, indices, peak, cfg, frames, study = jump["history"](a, with_study=True)
    primary = worker.digest(a.history / "diagnostic.json")
    steps = indices if a.steps is None else a.steps
    if len(set(steps)) != len(steps) or not set(steps) <= set(indices):
        raise ValueError("比較する姿勢は元の履歴から重複なしで選んでください")
    times = study.parent[0].angles
    states = pairing(a.comparison, cfg, study.parent[0], peak, steps)
    model = rim_subcells.expanded(m, study.plan)
    rows, stations, records = [], [], {}
    for i, _, _, _, x, mu in frames:
        if i not in steps:
            continue
        y, nu, it = path["saved"](a.comparison / f"state-{i:03}.npz", states[str(i)], m.X, len(h.ids))
        report, p, q = inspect(model, h, (x, mu), (y, nu))
        records[str(i)] = report
        totals = dict(
            step=i, angle_deg=times[i], primary=head["states"][str(i)], compared=states[str(i)], iterations=it
        )
        totals.update({k: v for k, v in report.items() if k != "endpoints"})
        for j, (end, points) in enumerate(zip(report["endpoints"], (p, q), strict=True)):
            totals.update(
                {
                    f"solution_{j + 1}_" + key: value
                    for key, value in dict(
                        active=end["original"]["active"],
                        own_residual_N=end["original"]["norm_N"],
                        cross_test=end["cross"]["accepted"],
                        cross_residual_N=end["cross"]["norm_N"],
                        cross_gap_mm=end["cross"]["worst_gap_mm"],
                        rank=end["movable"]["rank"],
                        nullity=end["movable"]["nullity"],
                        force_delta_N=end["movable"]["force_difference_N"],
                    ).items()
                }
            )
            stations.extend(dict(step=i, endpoint=j + 1, **row) for row in points)
        rows.append(totals)
        print(
            i,
            *(
                totals[k]
                for k in (
                    "coordinate_max_mm",
                    "switched",
                    "nodal_delta_N",
                    "resultant_delta_N",
                    "moment_delta_N_mm",
                    "solution_1_cross_test",
                    "solution_2_cross_test",
                )
            ),
            flush=True,
        )
    a.out.mkdir(parents=True)
    io["write"](a.out / "summary.csv", rows)
    io["write"](a.out / "constraints.csv", stations)
    jobs.save(
        a.out / "diagnostic.json",
        dict(
            diagnostic_only=True,
            source=primary,
            comparison=states,
            results=records,
            files={k: worker.digest(a.out / k) for k in ("summary.csv", "constraints.csv")},
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("study", type=Path)
    p.add_argument("--case", action="append", nargs=3, type=Path, required=True)
    p.add_argument("--history", type=Path, required=True)
    p.add_argument("--comparison", type=Path, required=True)
    p.add_argument("--steps", nargs="+", type=int)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
