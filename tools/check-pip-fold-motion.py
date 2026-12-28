"""付着縁の保存状態に加え、連続する状態の間で貫入と体積比の上下界を検査する。"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from fingersim.fem import worker
from fingersim.fem.pip import bond_stress, fold_sweep, volume
from fingersim.fem.pip.study import plan


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=tuple(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def geometry(base, folder, trial):
    """再集計済みの変位・格子・姿勢番号に限る。受理・棄却は元の監査から引き継ぐ。"""
    report = json.loads((folder / "source.json").read_text())
    source = json.loads((base / "source.json").read_text())
    cases = {c.key: c for c in (plan("support") | plan("fitting")).values()}
    c = cases[report["parent"]]
    n = len(c.times)
    hashes = report["hashes"]
    if (
        worker.digest(base / "source.json") != report["source"]
        or trial["source"] != report["source"]
        or trial["parent"] != c.key
        or source["parent"] != c.key
        or trial["trial"] != folder.name
        or trial["accepted"] not in ("True", "False")
        or report["parent_fields"] != source["parent_fields"]
        or report["parent_xplt"] != source["parent_xplt"]
        or trial["positions_sha256"] != hashes["positions.npy"]
        or trial["multipliers_sha256"] != hashes["multipliers.npy"]
        or any(
            worker.digest(folder / k) != hashes[k]
            for k in ("positions.npy", "multipliers.npy", "responses.csv", "contacts.csv", "witnesses.csv")
        )
        or worker.digest(base / "fields.npz") != source["hashes"]["fields.npz"]
        or report["full_cycle"] is not True
        or source["full_cycle"] is not True
        or report["steps"] != list(range(n))
        or report["steps"] != source["indices"]
        or trial["full_cycle"] != "True"
        or int(trial["poses"]) != n
        or report["conditions"]["columns"] != int(trial["contact_columns"])
        or (report["violations"] and trial["accepted"] == "True")
    ):
        raise ValueError("再集計した全往復の出典、節点または姿勢と一致しません")
    path = folder / "positions.npy"
    x = np.load(path, allow_pickle=False, mmap_mode="r")
    with np.load(base / "fields.npz", allow_pickle=False) as a:
        X, grid, mount = (a[k] for k in ("reference", "grid", "mount"))
    rows = read(folder / "responses.csv")
    if (
        x.shape != (n, *X.shape)
        or len(rows) != n
        or not np.isfinite(x).all()
        or grid.shape[0] != report.get("fine_layers", report["layers"]) + 1
        or mount.shape[0] != report.get("fine_support", report["support"]) + 1
        or not np.allclose(X, x[0], atol=1e-10, rtol=0)
        or any(
            int(r["step"]) != i or float(r["time"]) != c.times[i] or float(r["angle_deg"]) != c.angles[i]
            for i, r in enumerate(rows)
        )
    ):
        raise ValueError("増分の時刻・角度または配置が不正です")
    return c, X, x, grid, mount


def audit(base, folder, trial):
    c, X, x, grid, mount = geometry(base, folder, trial)
    blocks = []
    for tissue, net in (("tendon", grid), ("support", mount)):
        ids = bond_stress.elements(net).reshape(-1, 8)
        ref = volume.determinants(X[ids])[0]
        volume.bound(ref, ref)
        blocks.append((tissue, ids, ref))
    cols = int(trial["contact_columns"])
    head = {k: trial[k] for k in ("trial", "source", "positions_sha256", "contact_columns", "contact_mode")}
    steps = []
    for i in range(1, len(x)):
        phase = "preload" if i <= c.preload else "flexion" if i <= c.angles.argmax() else "extension"
        r = dict(
            **head, step=i, phase=phase, t0=c.times[i - 1], t1=c.times[i], from_deg=c.angles[i - 1], to_deg=c.angles[i]
        )
        ok = True
        for tissue, ids, ref in blocks:
            low = fold_sweep.jacobian_lower(ref, x[i - 1, ids], x[i, ids])
            ok = ok and low > 0
            r[tissue + "_lower_J"] = low
        for name, b in fold_sweep.inspect(x[i - 1], x[i], grid, mount, cols).items():
            r.update({name + "_" + k: v for k, v in asdict(b).items()})
            ok = ok and b.status == "within"
        r["within"] = ok
        steps.append(r)
    valid = sum(not r["within"] for r in steps)
    summary = dict(
        **head,
        intervals=len(steps),
        violations=valid,
        saved_accepted=trial["accepted"] == "True",
        accepted=trial["accepted"] == "True" and valid == 0,
        min_tendon_lower_J=min(r["tendon_lower_J"] for r in steps),
        min_support_lower_J=min(r["support_lower_J"] for r in steps),
    )
    for field in ("hex", "mixed", "display"):
        for status in ("within", "exceeded", "unresolved"):
            summary[field + "_" + status] = sum(r[field + "_status"] == status for r in steps)
        for key in ("lower_mm", "upper_mm", "depth", "visited"):
            summary[field + "_max_" + key] = max(r[field + "_" + key] for r in steps)
    return summary, steps


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trials", type=Path, nargs="+")
    p.add_argument("--bases", type=Path, nargs="+", required=True)
    p.add_argument("--verified", type=Path, nargs="+", required=True, help="summarize-pip-fold.py の出力先")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    bases = {worker.digest(b / "source.json"): b for b in a.bases}
    verified = [q for f in a.verified for q in read(f / "fold-trials.csv")]
    ids = {q["trial"]: q for q in verified}
    if (
        len(bases) != len(a.bases)
        or len(ids) != len(verified)
        or len(set(d.name for d in a.trials)) != len(a.trials)
        or not all(d.name in ids and ids[d.name]["source"] in bases for d in a.trials)
    ):
        raise ValueError("参照する付着縁の再集計と試行の対応が不正です")
    a.out.mkdir(parents=True)
    all_steps = []
    totals = []
    for d in a.trials:
        one = ids[d.name]
        summary, steps = audit(bases[one["source"]], d, one)
        all_steps.extend(steps)
        totals.append(summary)
        print(len(totals), d.name, len(steps), summary["violations"], summary["accepted"], flush=True)
    save(a.out / "motion-intervals.csv", all_steps)
    save(a.out / "motion-trials.csv", totals)
    if not all(r["accepted"] for r in totals):
        raise SystemExit("保存時または増分内の検査で棄却した試験があります")


if __name__ == "__main__":
    main()
