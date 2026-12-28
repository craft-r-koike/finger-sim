"""同じ独立節点を持つ断面細分の平衡を比べ、材料、慣性、接触、近位荷重を別々に戻す。"""

from __future__ import annotations

import argparse
import json
import runpy
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip import normal, volume
from fingersim.fem.pip import section_balance as sb
from fingersim.fem.pip.surfaces import penetration

audit = runpy.run_path(str(Path(__file__).with_name("summarize-pip-coupled.py")))
api = audit["api"]
CONTACT = "fdp_a3"


def condition(h, *, length=False):
    n = h["ff"][2 if length else 1]
    suffix = "-length" if length else ""
    raw = h.get("curved", "none")
    s = raw.removesuffix(suffix)
    k = h["scale"]
    if (
        n not in (2, 4, 8)
        or h["ff"] != ([1, 1, n] if length else [1, n, 1])
        or h["af"] != h["ff"]
        or h["sf"] != [1, 1, 1]
        or h["anchor"] != "all"
        or h.get("fdp_axis", "parent") != "parent"
        or h.get("layer_axis", "parent") != "parent"
        or h.get("fds_spacing", "uniform") != "uniform"
        or h["order"] != 4
        or any(f in h for f in ("release", "double_contact", "carry_shift"))
        or h.get("tie_sections") != "both" + suffix
        or (raw != "none" and (s == "none" or not raw.endswith(suffix)))
        or s not in ("none", "a3", "fdp", "both")
        or k not in (1, 2)
        or h["cycle"] is not False
    ):
        raise ValueError("同じ材料軸と荷重条件で両断面の追加点を元の節点に従わせた単独増分が必要です")
    return n, int(s in ("fdp", "both")), int(s in ("a3", "both")), int(k)


@dataclass
class Sample:
    path: Path
    info: dict
    ref: np.ndarray
    roots: np.ndarray
    digest: str


def collect(d, eps, paths, steps, *, length=False):
    samples = {}
    maps = {}
    for q in paths:
        h = json.loads((q / "input.json").read_text())
        key = condition(h, length=length)
        if key in samples or h["steps"] != steps or q.name in [s.path.name for s in samples.values()]:
            raise ValueError("断面試験の重複または指定増分と異なる記録です")
        n = key[0]
        if n not in maps:
            part = (1, 1, n) if length else (1, n, 1)
            z = api["Coupled"](
                d, eps, part, part, anchor="all", order=4, tie_sections="both-length" if length else "both"
            )
            roots = z.movable[z.ties.root]
            maps[n] = roots, z.X[roots], z.X.shape
            del z
        roots, ref, shape = maps[n]
        motion = np.load(q / "motion.npy", mmap_mode="r", allow_pickle=False)
        if (
            motion.shape != (len(steps), *shape)
            or motion.dtype != float
            or len(roots) != h["independent_nodes"]
            or not np.isfinite(motion[:, roots]).all()
        ):
            raise ValueError("節点記録と独立な変位が不一致です")
        digest = worker.digest(q / "audit.json")
        samples[key] = Sample(q, h, ref, motion[:, roots], digest)
    widths, scales = sorted({k[0] for k in samples}), sorted({k[3] for k in samples})
    if (
        not widths
        or len(widths) == 2
        and widths[1] != widths[0] * 2
        or set(samples) != set(product(widths, (0, 1), (0, 1), scales))
    ):
        raise ValueError("各断面で形と係数の全組合せ、隣り合う分割が必要です")
    first = next(iter(samples.values()))
    if any(not np.allclose(s.ref, first.ref, rtol=0, atol=1e-12) for s in samples.values()):
        raise ValueError("独立節点の基準位置が同じではありません")
    return samples, list(sb.edges(widths, scales, length=length))


def geometry(z, trial, i, state):
    """交換した変形でも要素内部、両向きの法線貫入、全外表面を再検査する。"""
    x = state.x
    lower = volume.bound(z.base, volume.determinants(x[z.cells])[0]).lower
    ratio = 0.0
    ok = True
    for key, (a, b, radius, _) in z.surfaces.items():
        limit = z.limit[key]
        pairs = ((a, b), (b, a)) if key in state.secondary else ((a, b),)
        ratio = max(ratio, state.pressure[key][:, 2].max() / limit)
        for g, h in pairs:
            gp = normal.bound_gap(x[g], x[h], limit, radius)
            ok = ok and gp["state"] == "within"
            ratio = max(ratio, gp["upper_mm"] / limit)
    d = trial.deck
    target = SimpleNamespace(
        case=d.case, sheets=d.sheets, deformable=d.deformable, times=d.times[[i]], angles=d.angles[[i]]
    )
    sheets = {name: x[z.grid[name]][None] for name in z.bodies}
    outer = penetration(target, sheets)[0]
    return dict(
        min_lower_J=lower,
        max_gap_ratio=ratio,
        surface_ok=outer["ok"],
        geometry_ok=bool(lower > 0 and ok and ratio <= 1 and outer["ok"]),
    )


def response(axis, base, a, b, swap, label):
    records = [[swap[r, s] for s in (a, b)] for r in (a, b)]
    f = np.stack([[t[1] for t in row] for row in records])
    x, y = records[0][0][2], records[1][1][2]
    values = sb.balance(f, y - x)
    data = [r[0] for row in records for r in row]
    row = dict(
        axis=axis,
        first=data[0]["model"],
        second=data[3]["model"],
        pose=label,
        index=base,
        mixed_geometry_ok=all(t["geometry_ok"] for t in data),
        **values,
    )
    for name in ("normal_N", "area_mm2", "p95_MPa", "parent_p95_MPa"):
        items = [r[name] for r in data]
        direct, motion = sb.terms(*items)
        if not np.isclose(direct + motion, items[3] - items[0], rtol=1e-11, atol=1e-11):
            raise ArithmeticError("両順序の圧力差が一致しません")
        row.update({"delta_" + name: items[3] - items[0], "direct_" + name: direct, "motion_" + name: motion})
    return row


def examine(source, samples, pairs, indices, *, length=False):
    rows = []
    combined = []
    metadata = {}
    keep = {i: {} for i in indices}
    done = set()
    trial = source[0]
    shape = tuple(int(j - 1) for j in trial.deck.sheets["a3"].reference.shape[1:3])
    for key, case in sorted(samples.items()):
        adjacent = [e for e in pairs if key in e[1:]]
        peers = [key] + [a if b == key else b for _, a, b in adjacent]

        def observe(z, parent, i, state, row, contacts, *, case=case, key=key, peers=peers):
            if parent is not trial or i not in indices:
                raise ValueError("親または検査時点が違います")
            j, pose = indices[i]
            roots = z.movable[z.ties.root]
            if not np.allclose(z.X[roots], case.ref, atol=1e-12, rtol=0) or not np.array_equal(
                case.roots[j], state.x[roots]
            ):
                raise ValueError("独立節点に戻した運動が再現されません")
            for k in peers:
                other = samples[k]
                if key == k:
                    result = state
                else:
                    x = sb.replace_motion(z, state, other.roots[j])
                    result = z.evaluate(x, key[3], tangent=False)
                v = sb.reduce_forces(z.ties, z.movable, result)
                status = geometry(z, parent, i, result)
                metrics = sb.common_pressure(result.pressure[CONTACT], shape, key[0], length=length)
                if key == k:
                    original = next(t for t in contacts if t["contact"] == CONTACT)
                    audit["same"](metrics["p95_MPa"], original["p95_MPa"])
                    audit["same"](metrics["parent_p95_MPa"], original["grouped_p95_MPa"])
                    if not status["geometry_ok"]:
                        raise ValueError("平衡点の形状検査に不合格です")
                summary = dict(
                    model=case.path.name,
                    motion=other.path.name,
                    index=i,
                    pose=pose,
                    solved=key == k,
                    residual_N=result.error,
                    **status,
                    **metrics,
                )
                rows.append(summary)
                keep[i][key, k] = summary, v, other.roots[j]

        rec = audit["inspect"](case.path, source, observer=observe)
        if (
            not rec.trial["accepted"]
            or rec.trial["source"] != case.digest
            or rec.info != case.info
            or any((key, key) not in keep[i] for i in keep)
        ):
            raise ValueError("単独再平衡の検査に失敗しました " + case.path.name)
        metadata[case.path.name] = rec.trial
        done.add(key)
        for axis, a, b in adjacent:
            if {a, b} <= done:
                for i, (_, pose) in indices.items():
                    combined.append(response(axis, i, a, b, keep[i], pose))
                    del keep[i][a, b], keep[i][b, a]
        print(case.path.name, len(combined), flush=True)
    if (
        len(rows) != (2 * len(pairs) + len(samples)) * len(indices)
        or len(combined) != len(pairs) * len(indices)
        or any(len(records) != len(samples) for records in keep.values())
    ):
        raise ValueError("組合せの取り違えがあります")
    return rows, combined, metadata


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--length", action="store_true", help="両組織を長手方向に細分した対照。省略時は幅・周方向")
    p.add_argument("--poses", nargs="+", default=["f35", "f88", "e85", "e73"])
    a = p.parse_args()
    if a.out.exists():
        p.error("新しい出力先が必要です")
    source = api["pulley"]["reference"](a.parent, coupled=True)
    trial, eps, _, _ = source
    d = trial.deck
    steps = list(map(int, d.base_indices[api["strip"]["locate"](d.case, a.poses)]))
    if (
        not d.case.paired_contact
        or not d.case.position_correction
        or len(steps) != len(set(steps))
        or steps != sorted(steps)
    ):
        raise ValueError("両面積分・補正済みの親と時刻順の姿勢が必要です")
    indices = {i: (j, a.poses[j]) for j, i in enumerate(steps)}
    samples, pairs = collect(d, eps, a.inputs, steps, length=a.length)
    rows, combined, meta = examine(source, samples, pairs, indices, length=a.length)
    a.out.mkdir(parents=True)
    files = {}
    for name, table in (("states.csv", rows), ("exchange.csv", combined)):
        path = a.out / name
        audit["write"](path, table)
        files[name] = worker.digest(path)
    bad = sum(not r["mixed_geometry_ok"] for r in combined)
    jobs.save(
        a.out / "diagnostic.json",
        dict(
            diagnostic_only=True,
            **({"direction": "length"} if a.length else {}),
            parent=d.case.key,
            xplt=trial.row["xplt_sha256"],
            samples=a.poses,
            files=files,
            increments=meta,
            states=len(rows),
            exchanges=len(combined),
            geometry_failures=bad,
        ),
    )
    print("checked", len(rows), len(combined), bad)


if __name__ == "__main__":
    main()
