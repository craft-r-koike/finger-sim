"""同一メッシュで荷重、腱鞘の剛性、摩擦を一つずつ変える F09 の対照実験。"""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path

from . import jobs, replay
from .model import CONTACT_TESTS, Case


def plan(extended=False):
    baseline = Case("F09", "pull", level=1, steps=96)
    yield "control", [replace(baseline, variant=v) for v in CONTACT_TESTS["F09"]]
    for name, changes in (
        ("low", dict(pull_n=0.20)),
        ("mid", dict(pull_n=0.40)),
        ("high", dict(pull_n=0.85)),
        ("softer", dict(sheath_scale=0.5)),
        ("stiffer", dict(sheath_scale=2.0)),
        ("without-tt-friction", dict(tendon_mu=0.0)),
        ("without-ts-friction", dict(sheath_mu=0.0)),
    ):
        yield name, [replace(baseline, **changes)]
    if not extended:
        return
    for name, changes in (
        ("tt-lower", dict(tendon_mu=0.02)),
        ("tt-higher", dict(tendon_mu=0.16)),
        ("ts-lower", dict(sheath_mu=0.02)),
        ("ts-higher", dict(sheath_mu=0.16)),
        ("both-low", dict(tendon_mu=0.02, sheath_mu=0.02)),
        ("both-high", dict(tendon_mu=0.16, sheath_mu=0.16)),
        ("both-higher", dict(tendon_mu=0.24, sheath_mu=0.24)),
        ("pull-130", dict(pull_n=1.30)),
        ("pull-130-rough", dict(pull_n=1.30, tendon_mu=0.16, sheath_mu=0.16)),
        ("cycles", dict(cycles=3)),
        ("faster", dict(dt=0.0005)),
        ("slower", dict(steps=192)),
        ("coarse", dict(level=0)),
        ("fine", dict(level=2)),
        ("mixed", dict(sheath_layers=8)),
    ):
        yield name, [replace(baseline, **changes)]
    yield "plates", [Case(test, v, level=1, steps=96) for test in ("F07", "F08") for v in CONTACT_TESTS[test]]
    for k in range(3):
        yield f"reference-{k}", [replace(baseline, level=k, solid_layers=8)]


def compare(metrics):
    """対照群の順序や摩擦の作用箇所が正しいことを各試行の検査に追加する。"""

    def stretch(key):
        return metrics[key]["sheath_peak_strain"]

    doses = [stretch(k) for k in ("unloaded", "low", "mid", "pull", "high")]
    result = {
        "increasing_load": all(a < b for a, b in zip(doses, doses[1:], strict=False)),
        "stiffness": stretch("softer") > stretch("pull") > stretch("stiffer"),
        "requires_both_contacts": all(abs(stretch(k)) <= 1e-7 for k in ("unloaded", "no-pair", "no-sheath")),
        "normal_transfer_without_friction": stretch("frictionless") > 1e-5,
    }
    for label, tt, ts in (
        ("pull", True, True),
        ("without-tt-friction", False, True),
        ("without-ts-friction", True, False),
        ("frictionless", False, False),
    ):
        for name, active in (("tendons", tt), ("pulley", ts)):
            m = metrics[label]
            loss = m[name + "_friction_N_mm"]
            result[label + "_" + name] = m[name + "_slip_path_mm"] > 0 and (
                loss > 1e-8 if active else abs(loss) <= 1e-8
            )
    return result


def table(path: Path, entries):
    """バッチ間で同じ試験 ID になる条件も、格納先と入力ハッシュで区別する。"""
    rows = []
    for name, root in entries:
        report = json.loads((root / "report.json").read_text("utf8"))
        cases = {case.key: case for _, case, _ in jobs.batches(root)}
        for result in report["jobs"]:
            c = cases[result["id"]]
            m = result.get("metrics", {})
            row = dict(group=name, id=c.key, status=result["status"], dt_s=c.dt, steps=c.steps, cycles=c.cycles)
            row["max_augmentations"] = c.max_augmentations
            for k in (
                "elements",
                "threads",
                "max_contact_iterations",
                "unconverged_contact_steps",
                "peak_equilibrium_norm_N",
                "solve_s",
            ):
                row[k] = result.get(k)
            if c.test == "F09":
                row.update(
                    solid_layers=c.solid_layers,
                    sheath_layers=c.sheath_layers,
                    pulley_primary=c.pulley_primary,
                    pull_N=0 if c.variant == "unloaded" else c.pull_n,
                    tendon_mu=0 if c.variant == "frictionless" else c.tendon_mu,
                    sheath_mu=0 if c.variant == "frictionless" else c.sheath_mu,
                    sheath_scale=c.sheath_scale,
                    damping_s=c.damping_s,
                    penalty_scale=c.contact_scale,
                    vreg_mm_s=c.regularization,
                )
            for k in (
                "sheath_peak_strain",
                "sheath_extension_mm",
                "sheath_lift_mm",
                "deep_mass_mg",
                "superficial_mass_mg",
                "sheath_mass_mg",
                "deep_dynamic_error_N",
                "superficial_dynamic_error_N",
                "sheath_dynamic_error_N",
                "deep_peak_axial_MPa",
                "sheath_peak_axial_MPa",
                "tendons_peak_normal_N",
                "pulley_peak_normal_N",
                "tendons_slip_path_mm",
                "pulley_slip_path_mm",
                "tendons_friction_N_mm",
                "pulley_friction_N_mm",
                "tendons_sampled_overlap_mm",
                "pulley_sampled_overlap_mm",
                "thickness_min_mm",
                "mid_shift_max_mm",
                "upper_peak_normal_N",
                "lower_peak_normal_N",
                "upper_slip_path_mm",
                "lower_slip_path_mm",
                "simultaneous_nodes",
                "simultaneous_columns",
                "friction_loss_N_mm",
                "work_variation_N_mm",
                "peak_work_error_N_mm",
            ):
                row[k] = m.get(k)
            row["reason"] = result.get("reason") or " ".join(result.get("violations", []))
            row["failed_at_s"] = result.get("failed_at")
            row["input_sha256"] = result.get("input_sha256")
            row["patch_sha256"] = result.get("contact_patch_sha256")
            rows.append(row)
    with path.open("w", encoding="utf8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def prepare(root: Path, *, extended=False):
    """入力はすべて同じ PC で作成する。転送先では再生成しない。"""
    root.mkdir(parents=True, exist_ok=False)
    batches = []
    for name, cases in plan(extended):
        jobs.prepare(root / name, cases)
        batches.append(name)
    jobs.save(root / "study-input.json", dict(format=1, batches=batches, extended=extended))


def run(root: Path, *, solver, threads, timeout, fields, collect_only, output: Path | None, extended=False):
    destination = output or root / "study.html"
    if destination.exists() or destination.suffix.lower() != ".html":
        raise ValueError("再生画面の出力先には新しい .html ファイルを指定してください")
    if not 1 <= threads <= 64 or timeout is not None and not 0 < timeout <= 86400:
        raise ValueError("スレッド数は 1〜64、制限時間は 0 秒超 86400 秒以下")
    if not collect_only:
        prepare(root, extended=extended)
    entries = []
    metrics = {}
    configs = set()
    expected = list(plan(extended))
    for label, cases in expected:
        folder = root / label
        entries.append((label, folder))
        if not collect_only:
            jobs.execute(folder, solver, threads, timeout)
        if [c for _, c, _ in jobs.batches(folder)] != cases:
            raise ValueError(f"対照条件が異なります {label}")
        valid = jobs.inspect(folder, hdf5=fields)
        report = json.loads((folder / "report.json").read_text("utf8"))
        if valid:
            for r in report["jobs"]:
                key = r["variant"] if label == "control" else (r["id"] if label == "plates" else label)
                metrics[key] = r["metrics"]
                configs.add(
                    json.dumps(
                        [r[k] for k in ("binary_sha256", "libraries", "contact_patch_sha256", "threads")],
                        sort_keys=True,
                    )
                )
    table(root / "study.csv", entries)
    checks = {
        "same_solver_and_threads": len(configs) == 1,
        "all_completed": len(metrics) == sum(len(c) for _, c in expected),
    }
    if checks["all_completed"]:
        checks.update(compare(metrics))
    ok = all(checks.values())
    result = {"ok": ok, "checks": checks}
    print("求解と対照試験", root / "study.csv", "PASS" if ok else "FAIL")
    if ok:
        sources = [p for name, p in entries if not name.startswith("reference-")]
        refs = [p for name, p in entries if name.startswith("reference-")]
        references = replay.render(sources, destination, reference=refs)
        print(destination)
        if extended:
            complete = len(references) == 4 and all(
                q["transfer_ok"] and q["distribution_ok"] for q in references.values()
            )
            result.update(ok=complete, reference_ok=complete, comparisons=references)
            print("シェルと立体の照合", "PASS" if complete else "FAIL")
    jobs.save(root / "study.json", result)
    print("総合判定", root / "study.json", "PASS" if result["ok"] else "FAIL")
    return result["ok"]
