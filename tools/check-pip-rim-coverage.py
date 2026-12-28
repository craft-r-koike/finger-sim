"""支持層の壁と中央索下面の探索を両側で再検査し、各増分の正体積と離隔を調べる。"""

from __future__ import annotations

import argparse
import runpy
from dataclasses import asdict
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip import fold, fold_bounds, fold_sweep, rim_exterior, volume

history = runpy.run_path(str(Path(__file__).with_name("check-pip-rim-jump.py")))
io = history["io"]


def classify(tool, x, mu, mount):
    """付着側の各条件について、乗数と支持壁に働く力・偶力を区別する。"""
    stats = {}
    if isinstance(tool, fold.BothRims):
        # 有限面の適格性は両側を結合した後に決まる。付着側を先に切り出すと
        # 無限に延長した面でのみ負になる値が復活する。分離証明とゼロ反力を再検算。
        if mu.shape != (len(tool.ids),):
            raise ValueError("両側の壁の反力の数が異なります")
        if tool.finite_ridges:
            proof = fold.audit_ridges(tool, x, mu)
            removed = [r for r in proof["certificates"] if r["index"] >= tool.offset]
            stats.update(
                finite_separated=len(removed),
                finite_raw_minimum_mm=min((r["raw"] for r in removed), default=0.0),
                finite_min_clearance_mm=min((r["clearance_mm"] for r in removed), default=None),
            )
            ok = tool.bonded.eligible(x)
            for r in removed:
                ok[r["index"] - tool.offset] = False
        else:
            ok = tool.bonded.eligible(x)
        tool, mu = tool.bonded, mu[tool.offset :]
    else:
        ok = tool.eligible(x)
    h = tool.gaps(x)
    active = mu > 0.0
    if (
        h.shape != mu.shape
        or np.any(mu < 0)
        or not np.isfinite(h[ok]).all()
        or not np.isfinite(mu).all()
        or (active & ~ok).any()
        or np.max(abs(h[active]), initial=0.0) >= 1e-10
    ):
        raise ValueError("付着側の接触反力または離隔が不正です")
    kind = tool.coords[:, 4]
    for label, part in (("wall", tool.across), ("tendon", tool.tendon_edges.surface)):
        if part.screen:
            disjoint = part.clearance > 1e-10
            stats[label + "_separated"] = int(disjoint.sum())
            stats[label + "_min_clearance_mm"] = float(np.min(part.clearance[disjoint])) if disjoint.any() else None
            stats[label + "_raw_minimum_mm"] = float(np.min(part.gaps(x)[disjoint], initial=0.0))
    # 共有辺の角度条件はスカラー三重積を初期の面積で割った量。貫入深さとは違う。
    groups = {
        "angular_hex": kind == -2,
        "angular_fan": kind == -3,
        "point_hex": kind == -1,
        "point_fan": kind >= 0,
        "edges": kind < -3,
    }
    if not (sum(m.astype(int) for m in groups.values()) == 1).all():
        raise ValueError("付着側の候補を分類できません")
    ids = np.flatnonzero(active)
    moment = -fold.rim_moments(tool, x, mount, mu) if len(ids) else np.empty(0)
    force = np.empty(0)
    if len(ids):
        reactions = tool.selected_gradients(x, ids)[:, tool.split :] * mu[ids, None, None]
        force = np.linalg.norm(reactions.sum(1), axis=1)
    for label, mask in groups.items():
        on = mask[ids]
        prefix = label + "_"
        stats.update(
            {
                prefix + "minimum_mm": float(np.min(h[mask & ok], initial=0.0)),
                prefix + "below": int((mask & ok & (h < -1e-10)).sum()),
                prefix + "active": int(on.sum()),
                prefix + "force_N": float(force[on].sum()),
                prefix + "abs_torque_N_mm": float(abs(moment[on]).sum()),
                prefix + "torque_N_mm": float(moment[on].sum()),
            }
        )
    return stats


def candidates(m, h, opts, extra):
    count = opts.get("bonded_columns", 0)
    g, t = fold.bonded_side(m.grid, m.mount, extra)
    if count:
        if count != extra or not isinstance(h, fold.BothRims):
            raise ValueError("平衡を解いた探索範囲と検査する列数が異なります")
        return g, t, h, h.offset
    parameters = dict(opts)
    parameters.pop("audit")
    return g, t, fold.RimEdges(m.X, g, t, **(parameters | dict(columns=extra, shared_edge=False))), None


def bounds(z, label, results, errors):
    for name, b in results.items():
        key = label + "_" + name
        z.update({key + "_" + k: v for k, v in asdict(b).items()})
        if b.status != "within":
            errors.append(key + "_" + b.status)


def audit(m, x, mu, opts, check, extra, previous=None):
    g, t, tool, offset = check
    load = np.zeros(len(tool.ids)) if offset is None else mu
    r = classify(tool, x, load, t)
    errors = [k for k in r if k.endswith("_below") and r[k]]
    # 保存された変位から再計算。角度拘束と実際の面間の重なりの判定は分ける。
    bounds(r, "attached", fold_bounds.inspect(x, g, t, extra), errors)
    ext = rim_exterior.inspect(x, m.grid, m.mount, opts["columns"], extra, previous=previous)
    if not ext.separated:
        errors.append("outside_unresolved")
    r.update({"outside_" + k: v for k, v in asdict(ext).items()})
    r.update(covered=not errors, violations=" ".join(errors))
    return r


def sweep(m, opts, check, extra, old, x, *, projected=True, implicit=False):
    g, t, _, _ = check
    errors = []
    r = {}
    for tissue, block in zip(("tendon", "support"), m.blocks, strict=True):
        ref = volume.determinants(m.X[block.cells])[0]
        low = fold_sweep.jacobian_lower(ref, old[block.cells], x[block.cells])
        if not np.isfinite(low) or low <= 0:
            errors.append(tissue + "_J")
        r[tissue + "_lower_J"] = float(low)
    for label, grid, mount, n in (("free", m.grid, m.mount, opts["columns"]), ("attached", g, t, extra)):
        bounds(r, label, fold_sweep.inspect(old, x, grid, mount, n, projected=projected, implicit=implicit), errors)
    r.update(covered=not errors, violations=" ".join(errors))
    return r


def run(a):
    m, h, opts, head, indices, _, cfg, frames = history["history"](a)
    checks = candidates(m, h, opts, a.columns)
    poses = []
    increments = []
    prev_x, prev_i = None, None
    for i, _, r, row, x, mu in frames:
        diag = audit(m, x, mu, opts, checks, a.columns, prev_x)
        p = r["envelope_p2_p95_MPa"]
        item = dict(**row, p2_p95_MPa=float(p) if p else None, **diag)
        if a.bonded_columns:
            for key in ("hex", "mixed", "display"):
                for kind in ("lower_mm", "upper_mm"):
                    if not np.isclose(
                        float(r[f"bonded_{key}_bound_{kind}"]), diag[f"attached_{key}_{kind}"], atol=1e-12, rtol=1e-10
                    ):
                        raise ValueError("元の区画検査が再現しません")
        poses.append(item)
        if a.sweep and prev_x is not None:
            data = sweep(m, opts, checks, a.columns, prev_x, x, projected=not a.legacy_bound, implicit=a.implicit_bound)
            increments.append(dict(first=prev_i, second=i, **data))
        prev_x, prev_i = x, i
        print(
            i,
            diag["violations"] or "ok",
            item["angular_fan_minimum_mm"],
            item["attached_mixed_upper_mm"],
            increments[-1]["violations"] if increments else "",
            flush=True,
        )
    a.out.mkdir(parents=True)
    if increments:
        io["write"](a.out / "intervals.csv", increments)
    io["write"](a.out / "poses.csv", poses)
    files = {p.name: worker.digest(p) for p in a.out.iterdir()}
    meta = dict(
        diagnostic_only=True,
        source=worker.digest(a.history / "diagnostic.json"),
        configuration=cfg,
        indices=indices,
        cycle=head["cycle"],
        tested_columns=a.columns,
        swept=a.sweep,
        projected=a.sweep and not a.legacy_bound,
        **({"implicit": True} if a.implicit_bound else {}),
        failed_states=[r["step"] for r in poses if not r["covered"]],
        failed_intervals=[r["second"] for r in increments if not r["covered"]],
        files=files,
    )
    jobs.save(a.out / "diagnostic.json", meta)
    print("checked", len(poses), len(increments), meta["failed_states"], meta["failed_intervals"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("study", type=Path)
    parser.add_argument(
        "--case", action="append", nargs=3, metavar=("BASE", "WALL", "VERIFIED"), type=Path, required=True
    )
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--columns", type=int, default=2, help="接着した下面の探索列数")
    parser.add_argument("--legacy-bound", action="store_true", help="増分内の上界に投影範囲の係数を追加しない旧検査")
    parser.add_argument("--sweep", action="store_true", help="元の格子で保存した姿勢間を線形に補間して全区間を調べる")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--implicit-bound", action="store_true", help="双一次面の暗黙式でも投影域を使って重なりを囲う")
    args = parser.parse_args()
    if args.implicit_bound and (args.legacy_bound or not args.sweep):
        parser.error("--implicit-bound は --sweep 使用時かつ --legacy-bound 未指定時のみ使えます")
    run(args)


if __name__ == "__main__":
    main()
