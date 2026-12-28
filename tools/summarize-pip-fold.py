"""片側条件を課した局所立体の再検査。位置・乗数から残差を復元し、違反例も別欄で収録。"""

from __future__ import annotations

import argparse
import json
import runpy
from pathlib import Path

from fingersim.fem import worker

api = runpy.run_path(str(Path(__file__).with_name("check-pip-fold.py")))
read = api["read"]
write = api["write"]


def index(paths, name):
    ref = {}
    for path in paths:
        key = worker.digest(path / name)
        if key in ref:
            raise ValueError(f"同じ参照データの重複 {path}")
        ref[key] = path
    return ref


def summarize(report, history, name):
    active = [r for r in history if r["active_constraints"]]
    peak = max(history, key=lambda r: r["angle_deg"])
    trial = {
        k: v
        for k, v in report.items()
        if k not in {"hashes", "steps", "conditions", "violations", "original_violations"}
    }
    trial.update({f"contact_{k}": v for k, v in report["conditions"].items()})
    trial.update(
        trial=name,
        poses=len(history),
        full_cycle=report["full_cycle"],
        positions_sha256=report["hashes"]["positions.npy"],
        multipliers_sha256=report["hashes"]["multipliers.npy"],
        before_violations=" ".join(report["original_violations"]),
        accepted=not report["violations"],
        violations=" ".join(report["violations"]),
        active=len(active),
        active_above_1mN=sum(r["wall_resultant_N"] > 0.001 for r in active),
        peak_angle_deg=peak["angle_deg"],
    )
    for k in (
        "bilinear_overlap_mm",
        "fan_overlap_mm",
        "max_shift_mm",
        "residual_N",
        "force_error_N",
        "moment_error_N_mm",
        "junction_force_error_N",
        "junction_moment_error_N_mm",
        "wall_force_error_N",
        "wall_moment_error_N_mm",
        "max_abs_active_gap_mm",
        "outside_projection",
        "active_constraints",
        "generalized_work_N_mm",
        "wall_total_N",
        "wall_resultant_N",
        "wall_node_force_N",
        "rim_moment_N_mm",
        "rim_abs_moment_N_mm",
        "angular_constraints",
        "including_wall_work_fraction",
        "wall_work_N_mm",
        "net_work_fraction",
        "hex_bound_upper_mm",
        "mixed_bound_upper_mm",
        "display_bound_upper_mm",
        "hex_bound_lower_mm",
        "mixed_bound_lower_mm",
        "display_bound_lower_mm",
        "p2_normal_upper_mm",
        "p2_load_N",
        "p2_p95_MPa",
    ):
        trial["max_abs_" + k] = max((abs(row[k]) for row in history if row.get(k) is not None), default=None)
    for k in ("mutual_mm", "before_mutual_mm", "central_min_lower_J", "bond_min_lower_J", "support_min_J"):
        trial["min_" + k] = min(row[k] for row in history)
    for k in (
        "before_mutual_mm",
        "mutual_mm",
        "before_support_inside",
        "before_support_recovered",
        "before_tendon_inside",
        "before_tendon_recovered",
        "wall_resultant_N",
        "wall_total_N",
        "wall_node_force_N",
        "rim_moment_N_mm",
        "rim_abs_moment_N_mm",
        "angular_constraints",
        "active_constraints",
        "max_shift_mm",
        "site_force_x_N",
        "rim_max_shear_MPa",
        "support_max_shear_MPa",
        "trace_rms_MPa",
        "bond_min_lower_J",
        "p2_load_N",
        "p2_area_mm2",
        "p2_p95_MPa",
        "support_energy_N_mm",
        "near_mean_axial_MPa",
    ):
        trial["peak_" + k] = peak.get(k)
        if "before_" + k in peak:
            trial["peak_before_" + k] = peak.get("before_" + k)
    return trial


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--parents", nargs="+", type=Path, required=True)
    p.add_argument("--bases", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    parents = index(a.parents, "fields.npz")
    bases = index(a.bases, "source.json")
    trials, steps, contacts, proof = [], [], [], []
    seen = set()
    for path in a.folders:
        info = json.loads((path / "source.json").read_text())
        key = info["source"], tuple(sorted(info["conditions"].items()))
        if key in seen or info["source"] not in bases or info["parent_fields"] not in parents:
            raise ValueError("切断面・元の立体の欠落または試験の重複")
        seen.add(key)
        report, history, verified_contacts = api["model"](
            parents[info["parent_fields"]], bases[info["source"]], path, saved=True, **info["conditions"]
        )
        summary = summarize(report, history, path.name)
        trials.append(summary)
        steps.extend(dict(trial=path.name, **r) for r in history)
        contacts.extend(dict(trial=path.name, **r) for r in verified_contacts)
        proof.extend(dict(trial=path.name, **r) for r in read(path / "witnesses.csv"))
        print(len(trials), path.name, len(history), summary["violations"] or "ok", flush=True)
    if len({r["trial"] for r in trials}) != len(trials):
        raise ValueError("試験名が重複しています")
    a.out.mkdir(parents=True)
    for key, rows in (("trials", trials), ("history", steps), ("contacts", contacts), ("witnesses", proof)):
        if rows:
            write(a.out / f"fold-{key}.csv", rows)
    print(len(trials), "trials", len(steps), "states", sum(not r["accepted"] for r in trials), "rejected")


if __name__ == "__main__":
    main()
