"""F09 の接触残差が上限を超えた増分を調査する。解・判定・既存の記録は変更しない。"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import numpy as np

from fingersim.fem import jobs
from fingersim.fem.contact_metrics import body_history


def corners(grid):
    a = grid[:-1, :-1]
    b = grid[:-1, 1:] - a
    c = grid[1:, :-1] - a
    return a, b, c, grid[1:, 1:] - a - b - c


def project(point, normal, target, tol):
    """一次面の法線と双一次の相手面との交点候補。自然座標を [0,1] に正規化する。"""
    a, b, c, d = target
    r = np.full(a.shape[:-1], 0.5)
    s = r.copy()
    h = np.zeros_like(r)
    for _ in range(12):
        du = b + d * s[..., None]
        dv = c + d * r[..., None]
        residual = a + du * r[..., None] + c * s[..., None] - point - h[..., None] * normal
        jac = np.stack([du, dv, np.broadcast_to(-normal, a.shape)], axis=-1)
        # 退化・平行な候補は後で除外する。
        valid = np.linalg.det(jac) > 1e-12
        delta = np.zeros_like(residual)
        delta[valid] = np.linalg.solve(jac[valid], residual[valid, ..., None])[..., 0]
        r -= delta[..., 0]
        s -= delta[..., 1]
        h -= delta[..., 2]
        if np.max(abs(delta)) < 1e-11:
            break
    valid &= (r >= -tol) & (r <= 1 + tol) & (s >= -tol) & (s <= 1 + tol)
    valid &= np.linalg.norm(residual, axis=-1) < 1e-7
    for j, i in np.argwhere(valid):
        yield -h[j, i], point + h[j, i] * normal, j + s[j, i]


def locate(band, other, face, observed, tol, width):
    """積分点ごとの履歴を出力しないため、面最大値と整合する候補だけを報告する。"""
    a, b, c, d = [q.reshape(-1, 3)[face] for q in corners(band)]
    target = corners(other)
    candidates = []
    gauss = (0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3))
    for u in gauss:
        for v in gauss:
            point = a + b * u + c * v + d * u * v
            normal = -np.cross(b + d * v, c + d * u)
            normal /= np.linalg.norm(normal)
            for gap, q, j in project(point, normal, target, tol / 2):
                ny = len(other) - 1
                margin = min(j, ny - j) * width / ny
                if abs(gap - observed) <= 1e-6:
                    candidates.append((abs(gap - observed), gap, *q, margin))
    if not candidates:
        raise ValueError(f"面 {face + 1} の最大めり込みを復元できません")
    return min(candidates), len(candidates)


def investigate(root):
    entries = list(jobs.batches(root))
    if len(entries) != 1:
        raise ValueError("単独の F09 試験を指定してください")
    job, c, meta = entries[0]
    trial = jobs.read_trial(job, c, meta)
    if (
        c.test != "F09"
        or c.representation != "shell"
        or c.pulley_primary != "sheath"
        or trial.row.get("violations") != ["contact_iterations"]
    ):
        raise ValueError("接触反復だけが不合格の腱鞘主面・全シェル試験を指定してください")
    bodies = body_history(trial.deck, trial.fields)
    top = bodies["superficial"].top
    width = top[0, -1, 0, 1] - top[0, 0, 0, 1]
    contact = trial.deck.contact[1]
    tol = float(contact.findtext("search_tol"))
    gap_limit = float(contact.findtext("gaptol"))
    failures = trial.checks["contact_iterations"]["violations"]
    blocks = (
        (job / "raw/solve.log").read_text(encoding="utf8", errors="replace").split("------- converged at time")[:-1]
    )
    for step in sorted({f["step"] for f in failures if f["interface"] == 2}):
        last = blocks[step - 1].rpartition("augmentation #")[2]
        values = re.findall(r"(?:D multiplier|maximum gap)\s+:\s+(\S+)", last)
        gaps = trial.fields["fs peak overlap", 3][step, :, 0]
        loads = trial.fields["fs normal load", 3][step, :, 0]
        indices = np.flatnonzero(gaps > gap_limit)
        for face in indices:
            candidate, count = locate(bodies["sheath"].back[step], top[step], face, float(gaps[face]), tol, width)
            _, gap, x, y, z, margin = candidate
            yield dict(
                input_sha256=meta["input_sha256"],
                dt_ms=c.dt * 1000,
                penalty_scale=c.contact_scale,
                step=step,
                t_ms=step * c.dt * 1000,
                status=trial.row["status"],
                surface="pulley",
                primary_face_id=int(face) + 1,
                loaded_faces=int((loads > 0).sum()),
                over_limit_faces=len(indices),
                final_iter=int(last.split()[0]),
                last_D=float(values[-2]),
                last_gap_mm=float(values[-1]),
                overlap_mm=float(gaps[face]),
                reconstructed_overlap_mm=round(gap, 9),
                candidate_count=count,
                projection_x_mm=round(x, 6),
                projection_y_mm=round(y, 6),
                projection_z_mm=round(z, 6),
                edge_margin_reference_mm=round(margin, 7),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    rows = [row for root in args.inputs for row in investigate(root)]
    if not rows:
        parser.error("指定の組で正のめり込みが許容範囲を超えた面はありません")
    with args.out.open("x", encoding="utf8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(args.out, len(rows))
