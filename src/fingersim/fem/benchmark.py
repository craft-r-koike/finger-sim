"""一定の物理時間に対する動的接触の速度と失敗率。準静的な増分を秒に換算しない。"""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import replace
from pathlib import Path

from . import jobs
from .model import Case


def _cases():
    for name, variant in (("profiles", "glide"), ("extra", "press")):
        for threads in (1, 2, 4, 8):
            for repeat in range(3):
                yield f"{name}/t{threads}-{repeat}", threads, [Case("speed", variant, i, 0.001, 96) for i in range(3)]
    yield "profiles/step", 1, [Case("speed", "glide", i, 0.0005, 192) for i in range(3)]
    for steps in (96, 192):
        yield (
            f"extra/cycle{steps}",
            4,
            [Case("speed", v, i, 0.096 / steps, steps) for i in range(3) for v in ("reverse", "sliding")],
        )


def plan(vreg=None):
    for name, threads, cases in _cases():
        yield name, threads, [replace(c, vreg=vreg) for c in cases]


def run(folder: Path, solver, timeout, vreg=None):
    folder.mkdir(parents=True, exist_ok=False)
    for name, threads, cases in plan(vreg):
        jobs.prepare(folder / name, cases)
        jobs.execute(folder / name, solver, threads, timeout)


def collect(folder: Path, output: Path, vreg=None, *, require_realtime=True):
    """全試行を残す。時間比は出力値を検算できた試行にだけ付ける。"""
    table = []
    for name, threads, cases in plan(vreg):
        root = folder / name
        batch = {case.key: (job, case, meta) for job, case, meta in jobs.batches(root)}
        for expected in cases:
            job, case, meta = batch[expected.key]
            if case != expected:
                raise ValueError(f"{job} の物理条件が異なります")
            r = jobs.inspect_one(job, case, meta)
            if r["threads"] != threads:
                raise ValueError(f"{job} のスレッド数が異なります")
            ok = r["status"] == "completed"
            record = {
                "batch": name,
                "variant": case.variant,
                "shell_elements": case.shape[0] * case.shape[1],
                "threads": threads,
                "dt_ms": round(1000 * case.dt, 6),
                "steps": case.steps,
                "target_s": round(case.dt * case.steps, 9),
                "status": r["status"],
                "failed_at_s": r.get("failed_at"),
                "diagnostic": r.get("reason") or ",".join(r.get("violations", [])),
                "solver_s": r.get("solve_s"),
                "io_s": r.get("io_s"),
                "process_s": r.get("process_s"),
                "launch_s": r.get("elapsed_s"),
                "peak_rss_bytes": r.get("peak_rss_bytes"),
                "solver_rtf": r.get("solve_rtf") if ok else None,
                "launch_rtf": r.get("elapsed_rtf") if ok else None,
                "iterations": r.get("iterations"),
                "input_sha256": meta["input_sha256"],
            }
            if vreg is not None:
                record["vreg_mm_s"] = vreg
                record["contact_patch_sha256"] = r.get("contact_patch_sha256")
            table.append(record)
    with output.open("x", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    counts = Counter(r["status"] for r in table)
    realtime = sum(1 for r in table if (r["launch_rtf"] or 0) >= 1)
    print(
        f"合格 {counts['completed']} / 求解失敗 {counts['failed']} / 判定不合格 {counts['rejected']} / 実時間到達 {realtime} （全 {len(table)} 試行）"
    )
    return realtime == len(table) if require_realtime else counts["completed"] == len(table)
