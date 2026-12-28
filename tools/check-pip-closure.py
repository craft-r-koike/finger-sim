"""薄い付着層で全保存状態と増分間の点の内外を再検査し、距離の符号が異なる点を出力する。"""

from __future__ import annotations

import argparse
import csv
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem.pip.mechanics import history
from fingersim.fem.pip.support import corners
from fingersim.fem.pip.surfaces import signed, surface


def cell_clearance(grid, point):
    """HEX8 の形状関数は内部で非負。いずれの要素の外接箱からも離れていれば確実に外側。"""
    planes = np.stack([corners(plane) for plane in grid])
    cells = np.concatenate((planes[:-1], planes[1:]), axis=-2).reshape(-1, 8, 3)
    lower = np.maximum(np.maximum(cells.min(1) - point, point - cells.max(1)), 0)
    return float(np.linalg.norm(lower, axis=1).min())


def solid_angle(triangles, point):
    r = triangles - point
    u = r / np.linalg.norm(r, axis=2, keepdims=True)
    angles = np.arctan2(np.linalg.det(u), 1 + (u * np.roll(u, 1, axis=1)).sum((1, 2)))
    return float(angles.sum() / (2 * np.pi))


def samples(d, positions):
    # 照合のため、保存時と区間内の標本列を求め直す。
    h = min(s.h for s in d.sheets.values())
    for i, angle in enumerate(d.angles):
        if i:
            motion = max(np.linalg.norm(x[i] - x[i - 1], axis=-1).max() for x in positions.values())
            split = max(2, int(np.ceil(motion / h)))
            if split > 12:
                raise ValueError("検査上限を超えた変位の増分があります")
            for u in np.arange(1, split) / split:
                g = {name: x[i - 1] * (1 - u) + x[i] * u for name, x in positions.items()}
                yield i, u, d.angles[i - 1] * (1 - u) + angle * u, g
        yield i, 1.0, angle, {name: x[i] for name, x in positions.items()}


def audit(d, positions):
    import igl

    results = {
        kind: dict(id=d.case.key, kind=kind, samples=0, points=0, checked=0, inside=0, false_inside=0, missed=0)
        for kind in ("saved", "intermediate")
    }
    changes = []
    for step, fraction, angle, grids in samples(d, positions):
        current = results["saved" if fraction == 1 else "intermediate"]
        current["samples"] += 1
        layer = grids["interface"]
        v, f, _ = surface(layer)
        lo, hi = v.min(0), v.max(0)
        for name, x in grids.items():
            if name == "interface":
                continue
            if fraction == 1:
                q = surface(x)[2]
            else:
                q = (x[len(x) // 2] if len(x) > 2 else x.mean(0)).reshape(-1, 3)
            ids = np.flatnonzero(((q >= lo) & (q <= hi)).all(axis=1))
            if not len(ids):
                continue
            p = q[ids]
            raw, face, closest, normal = igl.signed_distance(p, v, f, igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL)
            result = signed(p, v, f, check_winding=True)
            if not np.array_equal(abs(raw), abs(result)):
                raise ValueError("符号以外の距離が変化しています")
            current["points"] += len(p)
            current["checked"] += int(np.sum(abs(raw) > 1e-9))
            current["inside"] += int(np.sum(result < -1e-9))
            for j in np.flatnonzero((raw < 0) != (result < 0)):
                current["false_inside" if raw[j] < 0 else "missed"] += 1
                clearance = cell_clearance(layer, p[j])
                w = solid_angle(v[f], p[j])
                if not abs(w - int(result[j] < 0)) <= 1e-7 or (result[j] < 0 and clearance > 1e-9):
                    raise ValueError("立体角または要素の外接箱との不一致")
                triangle = v[f[face[j]]]
                uv = np.linalg.lstsq((triangle[1:] - triangle[0]).T, closest[j] - triangle[0], rcond=None)[0]
                changes.append(
                    dict(
                        id=d.case.key,
                        step=step,
                        fraction=fraction,
                        angle_deg=angle,
                        source=name,
                        point=ids[j],
                        x_mm=p[j, 0],
                        y_mm=p[j, 1],
                        z_mm=p[j, 2],
                        triangle=face[j],
                        smallest_barycentric=min(*uv, 1 - uv.sum()),
                        normal_dot_mm=(p[j] - closest[j]) @ normal[j],
                        pseudo_mm=raw[j],
                        checked_mm=result[j],
                        solid_angle_over_4pi=w,
                        box_lower_mm=clearance,
                    )
                )
    return list(results.values()), changes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jobs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    frozen = runpy.run_path(str(Path(__file__).with_name("check-pip-quadrature.py")))["Frozen"]
    summary, changes, seen = [], [], set()
    for path in args.jobs:
        model = frozen(path)
        d = model.d
        if d.attachment is None or d.case.key in seen:
            raise ValueError("個別の支持層つき全体モデルが必要です")
        seen.add(d.case.key)
        result, discrepancies = audit(d, history(d, model.f, with_support=True))
        summary.extend(result)
        changes.extend(discrepancies)
        print(path.name, len(discrepancies), flush=True)
        del model
    args.out.mkdir(parents=True, exist_ok=False)
    for slug, rows in (("summary", summary), ("changes", changes)):
        if rows:
            with (args.out / f"{slug}.csv").open("x", newline="", encoding="utf8") as f:
                writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)


if __name__ == "__main__":
    main()
