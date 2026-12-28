"""FDS 停止部の再登録と、その後の再平衡が同じ面の P95 に及ぼす影響を区別する。"""

from __future__ import annotations

import argparse
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip import pressure_split as split
from fingersim.fem.pip.pressure import pressure_interval

base = runpy.run_path(str(Path(__file__).with_name("check-pip-coupled-pressure.py")))
audit, quad, same = base["audit"], base["pulley"]["quad"], base["same"]
LABELS = ("anchor", "primary", "secondary", "stiffness")


def matching(a, b):
    """幅の再細分や別の停止面まで含まない。同じ面と支配面積に対応付ける。"""
    x, y = a.model, b.model
    if (
        a.params["fds_spacing"] != "dyadic"
        or b.params["fds_spacing"] != "registered"
        or audit["changed_axes"](a.params, b.params) != ["fds_spacing"]
        or a.params["fds_w"] < 2
        or x.X.shape != y.X.shape
        or x.grid.keys() != y.grid.keys()
        or any(not np.array_equal(x.grid[k], y.grid[k]) for k in x.grid)
        or any(not np.array_equal(getattr(x, k), getattr(y, k)) for k in ("fixed", "bone", "loaded", "weights"))
    ):
        raise ValueError("同じ親・剛体・荷重・外縁配置で登録だけが異なる試行を指定してください")
    fixed = np.zeros(len(x.X), bool)
    fixed[x.fixed] = True
    anchor = np.zeros_like(fixed)
    for name in ("fds_radial", "fds_ulnar"):
        ids = x.grid[name][:, :, -1]
        anchor[ids] = True
        parent = x.section_nodes(name)[:: a.params["fds_w"]]
        if not np.array_equal(x.X[ids[:, parent]], y.X[ids[:, parent]]):
            raise ValueError("親の停止位置まで変わっています")
    delta = y.X - x.X
    if (
        not fixed[anchor].all()
        or np.any(delta[~anchor] != 0)
        or np.any(delta[:, :2] != 0)
        or not np.isfinite(delta).all()
        or not np.any(delta[:, 2] != 0)
    ):
        raise ValueError("停止面の高さ以外に初期形状の変更があります")
    for key in base["keys"]:
        u, v, r, k = x.surfaces[key]
        t, w, s, h = y.surfaces[key]
        if (
            not np.array_equal(u, t)
            or not np.array_equal(v, w)
            or r != s
            or x.limit[key] != y.limit[key]
            or any(z.shape != (len(u),) or not np.isfinite(z).all() or (z <= 0).any() for z in (k, h))
        ):
            raise ValueError("主面・相手面または接触条件の対応が不正です")
    return fixed, anchor


def variants(left, right, ids, anchor):
    """停止面とそれ以外を分ける。面がどちら側に現れても停止点は同時に変更する。"""
    p, q = left[ids], right[ids]
    stop = anchor[ids, None]
    modes = {(0, 0): p, (1, 0): np.where(stop, q, p), (0, 1): np.where(stop, p, q), (1, 1): q}
    d = np.linalg.norm(q - p, axis=-1)
    shift = [d[mask].max(initial=0.0) for mask in (anchor[ids], ~anchor[ids])]
    return modes, shift


def exchange(a, b, i, key, anchor):
    """節点を混ぜた状態は接触積分だけを行う。端点は保存した全主面の面積と力も照合。"""
    u, v, radius, kn = a.model.surfaces[key]
    kn2 = b.model.surfaces[key][3]
    level = a.params["fds_w"]
    first, second = a.original(i, key), b.original(i, key)
    major, (am, dm) = variants(a.xyz[i], b.xyz[i], u, anchor)
    minor, (an, dn) = variants(a.xyz[i], b.xyz[i], v, anchor)
    side = a.model.limit[key]
    out = dict(
        n=level,
        first=a.name,
        second=b.name,
        step=i,
        phase=a.steps[i]["phase"],
        angle_deg=float(a.steps[i]["angle_deg"]),
        contact=key,
        primary_anchor_mm=am,
        secondary_anchor_mm=an,
        primary_motion_mm=dm,
        secondary_motion_mm=dn,
        limit_mm=side,
        changed_kn=int((kn != kn2).sum()),
        max_relative_kn_change=float(np.max(abs(kn2 / kn - 1))),
    )
    fields = []
    cache = {}
    pressure = np.full((2,) * 4, np.nan)
    mask = np.empty(pressure.shape, bool)
    for z, j, k, stiff in np.ndindex(pressure.shape):
        signature = (int(z and max(am, an) > 0), int(j and dm > 0), int(k and dn > 0))
        if signature not in cache:
            cache[signature] = quad["sections"](major[z, j], minor[z, k], a.params["order"], radius)
        q = cache[signature]
        area = q[:, 0]
        force = q[:, 1] * (kn2 if stiff else kn) * a.params["scale"]
        gap = q[:, 2].max()
        rank = pressure_interval(area, force)
        flag = f"{z}{j}{k}{stiff}"
        mask[z, j, k, stiff] = gap <= side
        if rank:
            pressure[z, j, k, stiff] = rank["p95_MPa"]
        fields.append(
            dict(
                n=level,
                step=i,
                contact=key,
                order=flag,
                area_mm2=area.sum(),
                load_N=force.sum(),
                p95_MPa=rank["p95_MPa"] if rank else None,
                face_id=rank["face_id"] if rank else None,
                gap_mm=gap,
                within=bool(mask[z, j, k, stiff]),
            )
        )
        if flag in ("0000", "1111"):
            old, saved, label = (a, first, "before") if not z else (b, second, "after")
            same(np.column_stack([area, force]), old.area[key][i], "登録前後の主面")
            if (saved is None) != (rank is None) or rank and saved["face_id"] != rank["face_id"]:
                raise ValueError("停止部の再登録の両端で順位が違います")
            out[label + "_MPa"] = rank["p95_MPa"] if rank else None
            out[label + "_face"] = rank["face_id"] if rank else None
    if not (mask.flat[0] and mask.flat[-1]):
        raise ValueError("再積分した端点の貫入が過大です")
    stats = split.path_statistics(pressure, LABELS, allowed=mask)
    out.update(
        available_orders=stats["available"],
        admissible_orders=stats["admissible"],
        **stats["all_terms"],
        **{"limited_" + k: v for k, v in stats["limited_terms"].items()},
    )
    out["change_MPa"] = None if first is None or second is None else second["p95_MPa"] - first["p95_MPa"]
    if stats["all_terms"]:
        same(sum(out[k + "_MPa"] for k in LABELS), out["change_MPa"], "登録の影響")
    return out, fields


def summarize(rows):
    """欠測値をゼロ補完しない。定義域の不一致は別に数える。"""
    result = []
    for n, key in sorted({(r["n"], r["contact"]) for r in rows}):
        group = [r for r in rows if r["n"] == n and r["contact"] == key]
        valid = [r for r in group if r["change_MPa"] is not None]
        missing = sum((r["before_MPa"] is None) != (r["after_MPa"] is None) for r in group)
        row = dict(
            n=n,
            contact=key,
            states=len(group),
            active=len(valid),
            missing=missing,
            incomplete=sum(r["available_orders"] < 24 for r in valid),
            excessive=sum(r["admissible_orders"] < r["available_orders"] for r in valid),
        )
        if valid:
            q = max(valid, key=lambda v: abs(v["change_MPa"]))
            scale = max(v["after_MPa"] for v in valid)
            row.update(
                **{k: v for k, v in q.items() if k not in row},
                peak_difference_pct=(100 * abs(q["change_MPa"]) / scale if scale > 0 and not missing else None),
            )
        result.append(row)
    return result


def analyze(source, left, right, verified, selected):
    trial, eps, _, _ = source
    a, b = (base["Trial"](p, trial, eps, verified) for p in (left, right))
    fixed, anchor = matching(a, b)
    poses = base["poses"](a, selected)
    if poses != base["poses"](b, selected):
        raise ValueError("停止部の登録の前後で姿勢の時刻が違います")
    before = a.model.X[anchor]
    after = b.model.X[anchor]
    signature = dict(
        first=a.name,
        second=b.name,
        n=a.params["fds_w"],
        first_hash=a.proof,
        second_hash=b.proof,
        max_shift_mm=np.linalg.norm(after - before, axis=1).max(),
        anchors=int(anchor.sum()),
        changed=int(np.any(after != before, axis=1).sum()),
        steps=poses,
    )
    rows, fields = [], []
    for t, i in enumerate(poses):
        if any(a.steps[i][k] != b.steps[i][k] for k in ("index", "phase", "time_s", "angle_deg", "prescribed")):
            raise ValueError("同じ境界時刻が必要です")
        for s in (a, b):
            if not np.array_equal(s.xyz[i, fixed], s.model.prescribed(trial, i)[fixed]):
                raise ValueError("保存した境界と登録済みの境界条件が違います")
        if not np.array_equal(a.xyz[i, fixed & ~anchor], b.xyz[i, fixed & ~anchor]):
            raise ValueError("FDS 以外の端部に変化があります")
        for key in base["keys"]:
            row, cube = exchange(a, b, i, key, anchor)
            rows.append(row)
            fields.extend(cube)
        if t % 20 == 0:
            print(a.name, b.name, t, i, flush=True)
    return signature, rows, fields


def run(args):
    source = base["pulley"]["reference"](args.parent)
    verified = {}
    for path in args.verified:
        for row in audit["records"](path):
            key = row["trial"], row["source"]
            if key in verified and row["accepted"] != verified[key]:
                raise ValueError("照合済み試験の判定に不一致があります")
            verified[key] = row["accepted"]
    inp, rows, fields = [], [], []
    for left, right in args.pair:
        signature, steps, cubes = analyze(source, left, right, verified, args.poses)
        if any(r["n"] == signature["n"] for r in inp):
            raise ValueError("同じ分割数の組を複数指定しました")
        inp.append(signature)
        rows.extend(steps)
        fields.extend(cubes)
    summary = summarize(rows)
    args.out.mkdir(parents=True)
    for label, table in (("steps", rows), ("states", fields), ("peaks", summary)):
        audit["write"](args.out / (label + ".csv"), table)
    jobs.save(
        args.out / "diagnostic.json",
        dict(
            diagnostic_only=True,
            labels=LABELS,
            source=inp,
            files={k.name: worker.digest(k) for k in args.out.iterdir()},
        ),
    )
    print(len(rows), "steps", len(fields), "combinations", len(summary), "peaks")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("--pair", type=Path, nargs=2, action="append", required=True)
    p.add_argument("--verified", type=Path, nargs="+", required=True)
    p.add_argument("--poses", nargs="+")
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
