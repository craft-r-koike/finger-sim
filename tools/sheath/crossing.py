"""元の双一次面と他方の辺が実際に交わるかを、線分との交点から調べる。"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from clearance import moving, quads, read_library

from fingersim.fem.pip.sheath import FLEXORS


def roots(face, p, q):
    """線分に直交する2軸へ射影し、面の一方の座標を消去した二次式を解く。"""
    r = q - p
    if r @ r < 1.0e-22:
        return []
    e = np.cross(r, np.eye(3)[abs(r).argmin()])
    e /= np.linalg.norm(e)
    f = np.cross(e, r) / np.linalg.norm(r)
    a, b, c, d = face
    coef = np.stack([a - p, b - a, d - a, a - b + c - d])
    l0, l1, l2, l3 = coef @ e
    m0, m1, m2, m3 = coef @ f
    poly = [l1 * m3 - m1 * l3, l0 * m3 + l1 * m2 - m0 * l3 - m1 * l2, l0 * m2 - m0 * l2]
    result = []
    for x in np.roots(poly):
        if not np.isreal(x) or not 0 < x.real < 1:
            continue
        u = float(x.real)
        scale = np.array([l2 + l3 * u, m2 + m3 * u])
        j = np.argmax(np.abs(scale))
        if abs(scale[j]) <= 1.0e-15:
            continue
        v = -float((l0 + l1 * u, m0 + m1 * u)[j]) / scale[j]
        if not 0 < v < 1:
            continue
        at = np.array([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v]) @ face
        t = (at - p) @ r / (r @ r)
        error = np.linalg.norm(at - (p + t * r))
        normal = np.cross(b - a + v * coef[3], d - a + u * coef[3])
        if 0 < t < 1 and error < 1.0e-9 and abs(normal @ r) > 1.0e-12:
            result.append(dict(u=u, v=v, t=t, xyz_mm=at.tolist(), error_mm=error, signed_triple_mm3=float(normal @ r)))
    return result


def static_witness(x, a, b):
    for side, (face, edges) in enumerate([(a, b), (b, a)]):
        for p, q in zip(edges, np.roll(edges, -1), strict=True):
            points = roots(x[face], x[p], x[q])
            if points:
                return dict(
                    face_body="sheath" if not side else "flexor",
                    face_node_ids=(face + 1).tolist(),
                    segment_node_ids=[int(p + 1), int(q + 1)],
                    points=points,
                )
    return None


def witness(model, x, test):
    a = quads(model.deck.sheets["sheath"])[test["first_face_a"]]
    n = test["first_face_b"]
    if n < 0 or test["first_face_a"] < 0:
        raise ValueError("面の番号が必要です")
    for key in FLEXORS:
        b = quads(model.deck.sheets[key])
        if n < len(b):
            nodes = b[n]
            ref = model.x0
            return dict(
                flexor=key,
                sheath_initial_center_mm=ref[a].mean(0).tolist(),
                tendon_initial_center_mm=ref[nodes].mean(0).tolist(),
                sheath_current_vertices_mm=x[a].tolist(),
                tendon_current_vertices_mm=x[nodes].tolist(),
                crossing=static_witness(x, a, nodes),
            )
        n -= len(b)
    raise ValueError("面番号の範囲外です")


def check(out, library, report, limit):
    from barrier import build

    s = build(SimpleNamespace(**json.loads((out / "settings.json").read_bytes())))
    rows = [json.loads(line) for line in (out / "steps.jsonl").read_text().splitlines()][:limit]
    verify = read_library(library)
    prev = s.x0
    unresolved = []
    for i, row in enumerate(rows, 1):
        x = s.pose(np.load(out / f"{i:05d}.npy"))
        test = moving(verify, s.deck, prev, x)
        if not test["ok"]:
            record = witness(s, x, test)
            a, b = s.measured(x)
            unresolved.append(dict(state=i, time_s=row["time_s"], pip_deg=a, dip_deg=b, **test, **record))
            if record["crossing"] is not None:
                break
        prev = x
    result = dict(
        checked_intervals=i,
        first_unresolved=unresolved[0] if unresolved else None,
        confirmed=unresolved[-1] if unresolved and unresolved[-1]["crossing"] else None,
    )
    report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(i, result["confirmed"] and result["confirmed"]["time_s"], flush=True)
    return not unresolved


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--limit", type=int)
    raise SystemExit(0 if check(**vars(p.parse_args())) else 1)
