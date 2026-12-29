"""組み立てた増分ポテンシャルと HEX8 の角の体積障壁を方向微分で検査する。"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from audit import stress_force
from barrier import build


def diff(s, x, seed):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=x.shape)
    v /= np.max(abs(v))
    eps = 2.0e-7
    W, g = s.elastic(x, "exact")
    tangent = s.H @ v.ravel()
    E, F = stress_force(s, x)
    low, g0 = s.elastic(x - eps * v, "force")
    high, g1 = s.elastic(x + eps * v, "force")
    numerical = (high - low) / (2 * eps)
    slope = np.sum(g * v)
    jac = (g1 - g0).ravel() / (2 * eps)
    return dict(
        energy_absolute_error=abs(W - E),
        max_force_error_N=np.max(abs(g - F)),
        derivative_error=abs(numerical - slope) / max(1.0, abs(slope)),
        tangent_error=np.linalg.norm(jac - tangent) / np.linalg.norm(jac),
    )


def check(inp, dest, n):
    opts = SimpleNamespace(**json.loads((inp / "settings.json").read_bytes()))
    s = build(opts)
    # 均一圧縮は材料カーネル単体の数値検査。運動には使用しない。
    strained = s.x0.copy()
    strained[:, 2] *= 0.40
    report = dict(compression=diff(s, strained, 0))
    rows = [json.loads(row) for row in (inp / "steps.jsonl").read_text().splitlines()]
    for i in n:
        q, q0, q1 = [np.load(inp / f"{j:05d}.npy") if j else s.q0 for j in (i, i - 1, i - 2)]
        item = rows[i - 1]
        s.step_data(q0, q1, item["dt_s"], rows[i - 2]["dt_s"], item["time_s"])
        rng = np.random.default_rng(i)
        v = rng.standard_normal(q.shape)
        v[-3:-1] *= 0.02
        v /= abs(v).max()
        # 解から微小な距離で取り、完全な釣り合いによる桁落ちを避ける。
        q = q + v * 1.0e-5
        x = s.pose(q)
        e, r, K, _, info = s.evaluate(q, "exact")
        h = 1.0e-7
        u, r0, _, _, _ = s.evaluate(q - v * h, "exact")
        w, r1, _, _, _ = s.evaluate(q + v * h, "exact")
        tangent = K @ v
        jac = (r1 - r0) / (2 * h)
        report[f"state_{i}"] = dict(
            contacts=int(info["contact_count"]),
            total_Nmm=e,
            objective_derivative_error=abs(r @ v - (w - u) / (2 * h)) / max(1.0, abs(r @ v)),
            objective_tangent_error=np.linalg.norm(jac - tangent) / np.linalg.norm(jac),
            **diff(s, x, i),
        )
    passed = all(np.isfinite(v) and v < 1.0e-5 for part in report.values() for k, v in part.items() if "error" in k)
    print(report, passed)
    dest.write_text(json.dumps(dict(ok=bool(passed), tests=report), indent=2, allow_nan=False) + "\n", encoding="utf8")
    return passed


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inp", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("n", type=int, nargs="+")
    raise SystemExit(0 if check(**vars(p.parse_args())) else 1)
