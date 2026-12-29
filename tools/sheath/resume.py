"""停止済みの連続膜試行を、元の荷重と直前の状態を照合して復元する。"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from fingersim.fem import worker

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "docs/fem/measurements/ip-sheath-contact"
ACTIVE = ("quad1", "quad2", "thin1", "bulk5")


def timeline(folder):
    return [json.loads(v) for v in (folder / "steps.jsonl").read_text(encoding="utf8").splitlines()]


def settings(folder):
    params = json.loads((folder / "settings.json").read_bytes())
    changes = folder / "resume.jsonl"
    if changes.is_file():
        for line in changes.read_text(encoding="utf8").splitlines():
            params.update(json.loads(line)["settings"])
    for key in ("output", "verbose", "resume"):
        params.pop(key, None)
    params.setdefault("envelope", 0.0)
    params.setdefault("envelope_k", 0.01)
    params.setdefault("envelope_divide", False)
    params.setdefault("escape", False)
    params.setdefault("predict_guard", 1.0)
    params.setdefault("search_guard", 1.0)
    return params


def next_dt(row, opts):
    h = row["dt_s"]
    if row["iterations"] < 18:
        h = min(opts["dt_ms"] * 0.001, h * 1.5)
    elif row["iterations"] > 48:
        h = max(opts["min_ms"] * 0.001, h * 0.7)
    return min(h, opts["stop_ms"] * 0.001 - row["time_s"])


def package(source, dest, label):
    """中断した増分の試行値は保存しない。直前の受理増分までを収録する。"""
    if label not in ACTIVE:
        raise ValueError("棄却した試行は再開用にできません")
    original = source / label
    config = settings(original)
    rows = timeline(original)
    n = len(rows)
    gaps = [json.loads(v) for v in (source / (label + "-checkgap.jsonl")).read_text().splitlines()]
    if len(gaps) != n or not all(t["time_s"] == r["t"] and r["ok"] for t, r in zip(rows, gaps, strict=True)):
        raise ValueError("未検査または分離未確認の区間があります")
    target = dest / label
    target.mkdir(parents=True, exist_ok=False)
    for item in ("steps.jsonl", "resume.jsonl"):
        if (original / item).exists():
            (target / item).write_bytes((original / item).read_bytes())
    meta = json.loads((original / "settings.json").read_bytes())
    meta.pop("output", None)
    (target / "settings.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")
    path = target / "states.npz"
    if label.startswith("quad"):
        start = 0
        proof = source / ("export-" + label)
        for name in ("states.npz", "series.csv", "clearance.csv", "clearance.json", "summary.json"):
            (target / name).write_bytes((proof / name).read_bytes())
    else:
        start = n - 2
        q = [np.load(original / f"{i:05d}.npy") for i in range(start, n + 1)]
        np.savez_compressed(path, time_s=np.array([r["time_s"] for r in rows[start - 1 :]]), unknowns=np.stack(q))
    with np.load(path, allow_pickle=False) as f:
        states = f["unknowns"]
        for i in range(max(1, start), n + 1):
            np.testing.assert_array_equal(states[i - start], np.load(original / f"{i:05d}.npy"))
    header = dict(
        label=label,
        first_index=start,
        step=n,
        accepted_time_s=rows[-1]["time_s"],
        next_dt_s=next_dt(rows[-1], config),
        dofs=states.shape[1],
        input_sha256=worker.digest(original / "model.feb"),
        files={p.name: worker.digest(p) for p in sorted(target.iterdir())},
    )
    (target / "checkpoint.json").write_text(json.dumps(header, indent=2) + "\n", encoding="utf8")
    print(label, n, header["next_dt_s"], path.stat().st_size, flush=True)


def check(folder):
    info = json.loads((folder / "checkpoint.json").read_bytes())
    if info["label"] not in ACTIVE or info["label"] != folder.name:
        raise ValueError("再開対象が違います")
    for name, expected in info["files"].items():
        if Path(name).name != name or worker.digest(folder / name) != expected:
            raise ValueError(f"再開データの不一致 {name}")
    rows = timeline(folder)
    n, start = info["step"], info["first_index"]
    if len(rows) != n or rows[-1]["time_s"] != info["accepted_time_s"] or not (0 <= start <= n - 2):
        raise ValueError("再開時刻の不一致")
    if info["next_dt_s"] != next_dt(rows[-1], settings(folder)):
        raise ValueError("再開刻みの不一致")
    with np.load(folder / "states.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["time_s"], np.array([0.0, *[r["time_s"] for r in rows]])[start:])
        q = f["unknowns"]
    if q.shape != (n - start + 1, info["dofs"]) or not np.isfinite(q).all() or (start == 0 and q[0].any()):
        raise ValueError("自由度の保存内容が不正です")
    return info, rows, q


def restore(folder, dest, history=None):
    from barrier import build

    info, rows, q = check(folder)
    opts = SimpleNamespace(**settings(folder))
    s = build(opts)
    blob = s.deck.xml()
    if hashlib.sha256(blob).hexdigest() != info["input_sha256"] or s.nq != q.shape[1]:
        raise ValueError("元の形状・材料・荷重、または自由度が異なります")
    # 直前2時刻の速度を含めた保存済み最終状態の釣り合いを検算。時間は進めない。
    h, t = rows[-1]["dt_s"], rows[-1]["time_s"]
    s.step_data(q[-2], q[-3], h, rows[-2]["dt_s"], t)
    x = s.pose(q[-1])
    pip, dip = s.measured(x)
    record = s.evaluate(q[-1], "force")
    np.testing.assert_allclose([pip, dip], [rows[-1]["pip_deg"], rows[-1]["dip_deg"]], rtol=0, atol=1e-8)
    if (
        max(abs(record[k]) for k in ("max_residual_N", "pip_residual_Nmm", "dip_residual_Nmm", "edc_residual_N"))
        > opts.tol
    ):
        raise ValueError("保存状態の残差が許容値を超えました")
    if s.free_step(s.start, s.surface_points(x)) != 1 or record["min_corner_J"] <= 0:
        raise ValueError("境界の区間の幾何学的な検査に失敗しました")
    start = info["first_index"]
    if history and start:
        history = history / info["label"]
        if (history / "steps.jsonl").read_bytes() != (folder / "steps.jsonl").read_bytes():
            raise ValueError("別試行の履歴です")
        for j in range(start, info["step"] + 1):
            np.testing.assert_array_equal(np.load(history / f"{j:05d}.npy"), q[j - start])
    dest.mkdir(exist_ok=False, parents=True)
    (dest / "model.feb").write_bytes(blob)
    for name in ("steps.jsonl", "resume.jsonl", "settings.json"):
        if (folder / name).exists():
            (dest / name).write_bytes((folder / name).read_bytes())
    for i in range(max(1, start), info["step"] + 1):
        np.save(dest / f"{i:05d}.npy", q[i - start])
    if start and history:
        for i in range(1, start):
            np.save(dest / f"{i:05d}.npy", np.load(history / f"{i:05d}.npy", allow_pickle=False))
    elif start:
        print(f"保存状態1〜{start - 1}は省略。全区間の再検算には完全履歴が必要です。")
    (dest / "restart.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")
    print(
        f"{folder.name} {len(rows)} increments, {1000 * t:.6f} ms, PIP {pip:.6f}, DIP {dip:.6f}, residual {record['max_residual_N']:.4g} N"
    )
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("label", choices=ACTIVE)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--history", type=Path, help="全履歴 ZIP の展開先")
    ap.add_argument("--solve", action="store_true", help="復元後、保存条件でシミュレーションを続行する")
    args = ap.parse_args()
    if not os.environ.get("FINGERSIM_CONTACT_KERNEL"):
        ap.error("tools/sheath/README.md の手順で FINGERSIM_CONTACT_KERNEL を設定してください")
    folder = DATA / args.label
    restore(folder, args.dest, args.history)
    if args.solve:
        from barrier import run

        run(SimpleNamespace(**settings(folder), output=args.dest, resume=True, verbose=False))


if __name__ == "__main__":
    main()
