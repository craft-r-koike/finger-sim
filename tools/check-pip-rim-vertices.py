"""中央索の節点と自由壁の接触を、既存の動作履歴または材料試験の変更前後で照合する。"""

from __future__ import annotations

import argparse
import json
import runpy
from dataclasses import asdict
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip import fold, rim_subcells, surfaces

aligned = runpy.run_path(str(Path(__file__).with_name("check-pip-rim-aligned.py")))
law, jump, io = (aligned[k] for k in ("law", "jump", "io"))


def vertex_row(contacts, x):
    """反力ゼロでも確認。節点と各相手面で最小を取る。"""
    active = contacts.eligible(x)
    gap = contacts.gaps(x)
    result = {}
    for tag, group in (("hex", contacts.coords[:, 4] == -60), ("fan", contacts.coords[:, 4] < -60)):
        ids = np.flatnonzero(active & group)
        result[tag + "_count"] = len(ids)
        k = ids[np.argmin(gap[ids])] if len(ids) else None
        result[tag + "_min_mm"] = None if k is None else float(gap[k])
        result[tag + "_node"] = None if k is None else int(contacts.point[k])
        result[tag + "_penetrating"] = int(np.sum(gap[ids] < -1e-10))
    return result


def verify_rejection(study, m, folder, *, intermediate=False):
    """棄却した解は、新しい計算に混ぜず、元の材料と候補で再評価する。"""
    info = json.loads((folder / "input.json").read_text())
    remove = {"lateral_edges"} if intermediate else {"tendon_vertices", "lateral_edges"}
    if (
        not m.info.get("tendon_vertices")
        or (intermediate and not m.info.get("lateral_edges"))
        or info != {k: v for k, v in m.info.items() if k not in remove}
    ):
        raise ValueError("材料、壁格子または予測設定が異なります")
    header = folder / "changed-rejected.json"
    data = json.loads(header.read_text())
    reasons = (
        {name + "_bound_exceeded" for name in ("hex", "mixed", "display")}
        if intermediate
        else {"after_tendon_inside", "mutual_mm"}
    )
    if (
        data["diagnostic_only"] is not True
        or data["phase"] != "review"
        or data["input_sha"] != worker.digest(folder / "input.json")
        or data["plan"] != m.plan.signature()
        or not reasons.issubset(data["violations"])
    ):
        raise ValueError("中央索と壁の重なりで棄却された試行を指定してください")
    g = m.new
    opt = {k: v for k, v in m.opt.items() if k not in remove}
    h = fold.wall_contacts(g.X, g.grid, g.mount, **{k: v for k, v in m.kw.items() if k not in remove})
    current = fold.wall_contacts(g.X, g.grid, g.mount, **m.kw)
    indices = fold.wall_indices(h, current)
    i = info["step"]
    source = folder / "changed-rejected"
    name = f"state-{i:03}.npz"
    if set(data["files"]) != {name, "responses.csv"} or any(
        worker.digest(source / k) != v for k, v in data["files"].items()
    ):
        raise ValueError("棄却した状態の保存値が不一致です")
    x, mu, it = law["path"]["saved"](source / name, data["files"][name], g.X, len(h.ids))
    if it != data["steps"]:
        raise ValueError("保存した反復数が異なります")
    seed = m.x
    if "ramp" in info:
        seed, _ = law["ramp_seed"](g, h, m.plan, m.x, m.mu[indices], info, None, False, prior=folder)
    state = rim_subcells.expanded(g, m.plan).evaluate(x, tangent=False)
    check = fold.check_prediction(h, state, mu)
    fold.audit_ridges(h, x, mu)
    solver = law["path"]["solver"]
    integrated = solver["fixed_samples"](g, state, m.plan)
    row, _, witness, bad = solver["inspect"](study.parent, i, g, x, mu, h, state, it, seed, opt)
    checks = io["review"](dict(violations=bad, conditions=opt), [row], [x], g.grid, g.mount)
    original = io["read"](source / "responses.csv")[0]
    if (
        any(not np.isclose(float(original[k]), v, rtol=2e-10, atol=2e-12) for k, v in integrated.items())
        or checks["violations"] != data["violations"]
        or any(
            not np.isclose(float(original[k]), float(row[k]), atol=1e-12, rtol=1e-8)
            for k in (
                "mutual_mm",
                "after_tendon_min_mm",
                "after_tendon_inside",
                "residual_N",
                "max_shift_mm",
                "p2_p95_MPa",
                "hex_bound_side",
                "hex_bound_face",
                "hex_bound_lower_mm",
                "hex_bound_upper_mm",
            )
        )
    ):
        raise ValueError("元の平衡時の検査結果を再現できません")
    loads = np.zeros(len(current.ids))
    loads[indices] = mu
    trial_force, trial_other = fold.errors(state, current, loads)
    if not np.isclose(check["force_N"], trial_force, atol=1.0e-12) or trial_other <= 1.0e-10:
        raise ValueError("同じ解に新しい節点条件だけを加えた違いが不明です")
    return (
        current,
        x,
        loads,
        dict(
            sha=worker.digest(header),
            violations=data["violations"],
            original=check,
            expanded_force_N=trial_force,
            expanded_complementarity=trial_other,
            witness=witness,
            bounds={k: v for k, v in row.items() if "_bound_" in k and not k.startswith("bonded_")},
        ),
    )


def point_check(vertex, geom, x, loads, selected):
    gap = vertex.gaps(x)
    valid = vertex.eligible(x)
    rows = []
    for k in selected:
        u, v = vertex.wall_coordinates(x, k)
        z = vertex.surface.n[k]
        node = vertex.point[k]
        corner = vertex.ids[k, 4:]
        a, b, c, d = x[corner]
        weights = np.array([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v])
        # 三角面の接触点は四隅への力の形状関数で復元する。
        if vertex.coords[k, 4] != -60:
            weights = -vertex.surface.signs[k, :4][::-1]
        y = weights @ np.array([a, b, c, d])
        r = x[node] - y
        if valid[k] and (np.linalg.norm(r - gap[k] * z) > 1e-10 or abs(np.linalg.norm(z) - 1) > 1e-12):
            raise ValueError("追加した節点と相手面上の射影位置が合いません")
        if loads[k] > 0 and not valid[k]:
            raise ValueError("無効な射影に反力があります")
        layer, width, column = map(
            int, np.unravel_index(int(np.flatnonzero(geom.grid.ravel() == node)[0]), geom.grid.shape)
        )
        rows.append(
            dict(
                vertex=int(node),
                layer=layer,
                width=width,
                column=column,
                index=int(k),
                facet=int(vertex.coords[k, 4]),
                side=int(vertex.coords[k, 1]),
                depth=int(vertex.coords[k, 0]),
                wall_u=float(u),
                wall_v=float(v),
                active_geometry=bool(valid[k]),
                gap_mm=float(gap[k]) if valid[k] else None,
                load_N=float(loads[k]),
            )
        )
    return rows


def validate_pair(g, vertex, x, y, before, after):
    positions = vertex.eligible(x)
    active = positions & (vertex.gaps(x) < -1e-10)
    marked = np.flatnonzero(active | (after > 0))
    if not active.any() or before.any():
        raise ValueError("元の反力と追加した接触の入力を確認してください")
    old = point_check(vertex, g, x, before, marked)
    new = point_check(vertex, g, y, after, marked)
    _, missed, w = fold.witnesses(x[g.grid], x[g.mount])
    _, count, p = fold.witnesses(y[g.grid], y[g.mount])
    used = surfaces.boundary(g.grid.shape)[0]
    nodes = {int(g.grid.ravel()[used[item.sample]]) for item in w if item.sample < len(used)}
    if not missed or count or p or not nodes.issubset(set(vertex.point[active])) or not nodes:
        raise ValueError("支持層内への逆写像と新しい接触条件が対応していません")
    a, b = vertex.resultants(y, after)
    norm = np.linalg.norm((a + b).sum(0))
    moment = np.linalg.norm(np.cross(y, a + b).sum(0))
    if norm >= 1e-11 or moment >= 1e-10:
        raise ValueError("新しい接触の作用反作用が一致しません")
    return [dict(stage="original", **r) for r in old] + [dict(stage="revised", **r) for r in new], dict(
        vertex_ids=sorted(nodes),
        inside=[missed, count],
        inverse=[asdict(t) for t in w],
        force_error_N=norm,
        moment_error_N_mm=moment,
        max_shift_mm=np.linalg.norm(y - x, axis=1).max(),
        shift_mm={str(i): np.linalg.norm(y[i] - x[i]) for i in sorted(nodes)},
    )


def edge_row(edge, x):
    active = np.flatnonzero(edge.eligible(x))
    gap = edge.gaps(x)
    return dict(
        lateral_count=len(active),
        lateral_min_mm=float(gap[active].min()) if len(active) else None,
        lateral_penetrating=int(np.sum(gap[active] < -1e-10)),
    )


def edge_check(edge, x, loads, selected, columns, width):
    """診断値を形状関数から独立に、2直線の最短線分で求める。"""
    gap = edge.gaps(x)
    valid = edge.eligible(x)
    result = []
    for k in selected:
        depth, j, col, side, tag = map(int, edge.coords[k])
        if tag != -65 or j != side * (width - 1):
            raise ValueError("外縁同士の候補が必要です")
        p, a, t, b = edge.ids[k, [3 * side, 1 + side, 4 + 3 * side, 5 + side]]
        row = dict(
            index=int(k),
            side=side,
            depth=depth,
            column=col,
            wall=depth * width + j,
            face=j * columns + col,
            tendon_start=int(p),
            tendon_end=int(a),
            wall_start=int(t),
            wall_end=int(b),
            load_N=float(loads[k]),
            active_geometry=bool(valid[k]),
            tendon_u=None,
            wall_r=None,
            gap_mm=None,
        )
        if valid[k]:
            d = x[a] - x[p]
            e = x[b] - x[t]
            u, v = np.linalg.lstsq(np.stack((d, -e), axis=1), x[t] - x[p], rcond=None)[0]
            sep = x[t] + v * e - x[p] - u * d
            if not (
                0 < u < 1
                and 0 < v < 1
                and np.linalg.norm(sep - gap[k] * edge.n[k]) < 1e-10
                and np.linalg.norm(np.array([u, v]) - edge.uv[k]) < 1e-9
                and abs(np.linalg.norm(edge.n[k]) - 1) < 1e-12
            ):
                raise ValueError("外縁への垂線の足と接触点が一致しません")
            row.update(tendon_u=float(u), wall_r=float(v), gap_mm=float(gap[k]))
        elif loads[k] > 0:
            raise ValueError("辺の外の交点に反力があります")
        result.append(row)
    return result


def compare_edges(edge, z, y, before, after, columns, width, bounds):
    active = edge.eligible(z) & (edge.gaps(z) < -1e-10)
    if before.any() or not active.any() or not after.any():
        raise ValueError("旧解の入込みと修正後の反力が必要です")
    selected = np.flatnonzero(active | (after > 0))
    old = edge_check(edge, z, before, selected, columns, width)
    new = edge_check(edge, y, after, selected, columns, width)
    if not any(
        active[r["index"]] and r["wall"] == bounds["hex_bound_side"] and r["face"] == bounds["hex_bound_face"]
        for r in old
    ):
        raise ValueError("外縁同士の入込みと区間の検査箇所が対応しません")
    if edge_row(edge, y)["lateral_penetrating"]:
        raise ValueError("辺同士の入込みが残っています")
    a, b = edge.resultants(y, after)
    norm = np.linalg.norm((a + b).sum(0))
    moment = np.linalg.norm(np.cross(y, a + b).sum(0))
    if norm >= 1e-11 or moment >= 1e-10:
        raise ValueError("追加した辺反力の作用反作用が一致しません")
    return [dict(stage="vertices", **r) for r in old] + [dict(stage="revised", **r) for r in new], dict(
        force_error_N=norm,
        moment_error_N_mm=moment,
        new_load_N=float(after.sum()),
        max_shift_mm=np.linalg.norm(y - z, axis=1).max(),
    )


def paired(depth, original, intermediate, revised):
    if not any((depth, original, intermediate, revised)):
        return False
    if not (depth and revised and (original or intermediate)):
        raise ValueError("厚さ格子と新しい試行、棄却された元の試行または節点探索の試行を指定してください")
    return True


def run(a):
    compare_material = paired(a.depth, a.original, a.intermediate, a.revised)
    base, h, opts, _, _, _, cfg, frames, study = jump["history"](a, with_study=True)
    history = worker.digest(a.history / "diagnostic.json")
    a.out.mkdir(parents=True)
    if compare_material:
        origins = {i: (row, x) for i, _, _, row, x, _ in frames}
        m = aligned["load_level"]([a.depth, a.revised], study, base, opts, history, cfg, origins)
        y, after, metrics = m.seeds["changed"]
        stages = []
        report = dict(revised=m.sha, rechecked=metrics)
        if a.original:
            contact, x, before, old = verify_rejection(study, m, a.original)
            f = contact.free
            sl = slice(f.vertex_start, f.lateral_start)
            cases, compare = validate_pair(m.new, f.vertices, x, y, before[sl], after[sl])
            stages.append(("original", x))
            io["write"](a.out / "candidates.csv", cases)
            report.update(original=old, comparison=compare)
        if a.intermediate:
            # 節点を含まない試行で平衡に達しない場合も、節点探索から
            # 辺探索への変更だけを独立に比較できる。両端の検査は同じ。
            contact, z, partial, prior = verify_rejection(study, m, a.intermediate, intermediate=True)
            f = contact.free
            sl = slice(f.lateral_start, contact.offset)
            records, proof = compare_edges(
                f.lateral, z, y, partial[sl], after[sl], opts["columns"], base.grid.shape[1] - 1, prior["bounds"]
            )
            io["write"](a.out / "edges.csv", records)
            stages.append(("vertices", z))
            report.update(intermediate=prior, edges=proof)
        stages.append(("revised", y))
        vertex = f.vertices
        edge = (
            fold.LateralPairs(m.new.X, m.new.grid, m.new.mount, f.limit.wall)
            if not hasattr(f, "lateral")
            else f.lateral
        )
        rows = [dict(source=k, **vertex_row(vertex, z), **edge_row(edge, z)) for k, z in stages]
    else:
        f = h.free if isinstance(h, fold.BothRims) else h
        vertex = fold.TendonVertices(base.X, base.grid, f.limit.wall)
        edge = fold.LateralPairs(base.X, base.grid, base.mount, f.limit.wall)
        rows = [
            dict(step=i, angle_deg=row["angle"], **vertex_row(vertex, x), **edge_row(edge, x))
            for i, _, _, row, x, _ in frames
        ]
        report = dict(
            stages=len(rows), material=cfg["material"], candidates=len(vertex.ids), lateral_candidates=len(edge.ids)
        )
    io["write"](a.out / "vertices.csv", rows)
    files = {f.name: worker.digest(f) for f in a.out.glob("*.csv")}
    jobs.save(a.out / "diagnostic.json", dict(diagnostic_only=True, history=history, files=files, **report))
    print(
        "checked",
        len(rows),
        sum(r["hex_penetrating"] + r["fan_penetrating"] + r["lateral_penetrating"] for r in rows),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("study", type=Path)
    p.add_argument("--case", action="append", nargs=3, metavar=("BASE", "WALL", "VERIFIED"), type=Path, required=True)
    p.add_argument("--history", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--depth", type=Path)
    p.add_argument("--original", type=Path)
    p.add_argument("--revised", type=Path)
    p.add_argument("--intermediate", type=Path, help="節点探索だけ追加した中間の棄却試行")
    a = p.parse_args()
    if a.out.exists() or len(a.case) != 4:
        p.error("入力4組と新しい出力先を指定してください")
    run(a)


if __name__ == "__main__":
    main()
