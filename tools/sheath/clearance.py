"""移動する双一次面を分割し、腱と鞘が区間を通して離れているか照合する。"""

import argparse
import csv
import ctypes as ct
import json
from pathlib import Path

import numpy as np

from fingersim.fem import worker
from fingersim.fem.pip.sheath import FLEXORS
from fingersim.fem.pip.surfaces import boundary


def quads(s):
    ids, q, *_ = boundary(s.nodes.shape)
    return s.nodes.ravel()[ids[q]] - 1


def read_library(lib):
    check = ct.CDLL(str(lib.resolve())).bounds
    check.argtypes = [ct.c_int, ct.c_int] + [ct.c_void_p] * 3 + [ct.c_double]
    check.restype = ct.c_int
    return check


def bound(check, a, b, margin=0.0):
    a, b = [np.ascontiguousarray(block, dtype=np.float64) for block in (a, b)]
    for p in (a, b):
        if p.ndim != 4 or p.shape[1:] != (2, 4, 3) or not p.shape[0] or not np.isfinite(p).all() or abs(p).max() > 1000:
            raise ValueError("面の座標が不正です")
    if not 0 <= margin < np.inf:
        raise ValueError("非負の有限な離隔を指定してください")
    out = np.zeros(11)
    count = check(len(a), len(b), a.ctypes.data, b.ctypes.data, out.ctypes.data, margin)
    # 座標丸め等に対して 10^-9 mm の余裕を引く。未確定の組では下限を返さない。
    return dict(
        ok=count == 0,
        lower_mm=float(out[0] - 1.0e-9) if count == 0 else None,
        candidates=int(out[1]),
        boxes=int(out[2]),
        depth=int(out[3]),
        unresolved_capped_at_10=count,
        first_face_a=int(out[4]),
        first_face_b=int(out[5]),
        parameters=out[6:].tolist() if count else None,
    )


def pair_points(x0, x1, ids):
    return np.stack([x0[ids], x1[ids]], axis=1)


def moving(check, d, x0, x1):
    a = quads(d.sheets["sheath"])
    b = np.vstack([quads(d.sheets[k]) for k in FLEXORS])
    u, v = pair_points(x0, x1, a), pair_points(x0, x1, b)
    # 分離軸を早期に見つけた場合の極端に保守的な下限を避ける。
    # 全区間で正の下限を要求し、求められなければ未確定とする。
    for margin in (1e-4, 1e-5, 0.0):
        result = bound(check, u, v, margin)
        if result["ok"]:
            return result
    return result


def validate(check):
    base = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    flat = np.stack([base, base])[None]
    cross = flat.copy()
    cross[0, 0, :, 2] = -1
    cross[0, 1, :, 2] = 1
    # 始点と終点が離れていても中間で通過する。
    if bound(check, flat, cross)["ok"] or bound(check, flat, flat)["ok"]:
        raise ValueError("平面の交差を検出できません")
    a = flat.copy()
    a[0, :, 1::2, 2] = 0.1
    a[0, 1, :, 2] += 0.18
    if not bound(check, a, a + [0, 0, 0.001])["ok"]:
        raise ValueError("曲面の分離検査に失敗しました")
    if (
        bound(check, flat, flat + [0, 0, 0.001], 0.002)["ok"]
        or not bound(check, flat, flat + [0, 0, 0.001], 0.0009)["ok"]
    ):
        raise ValueError("離隔判定が指定値に対応していません")
    # 細い近接域と、辺の中間に限った交差。
    other = flat.copy()
    other[0, :, 0:2, 2] = -0.2
    other[0, :, 2:4, 2] = 0.2
    if bound(check, flat, other)["ok"]:
        raise ValueError("辺の内部の交差を検出できません")


def verify(src, library, dest):
    from types import SimpleNamespace

    from barrier import build

    check = read_library(library)
    validate(check)
    summary = json.loads((src / "summary.json").read_bytes())
    if worker.digest(src / "states.npz") != summary["states_sha256"]:
        raise ValueError("保存記録不一致")
    s = build(SimpleNamespace(**summary["settings"]))
    with np.load(src / "states.npz") as f:
        q = f["unknowns"]
        t = f["time_s"]
    if len(q) != len(t) or len(t) != summary["states"] or not np.all(np.diff(t) > 0) or np.any(q[0]):
        raise ValueError("時刻または初期状態が不正です")
    prev = s.x0
    rows = []
    for i in range(1, len(t)):
        x = s.pose(q[i])
        test = moving(check, s.deck, prev, x)
        rows.append(dict(index=i, start_s=t[i - 1], end_s=t[i], **test))
        if not test["ok"] or i % 100 == 0:
            print(i, test, flush=True)
        prev = x
    with dest.open("w", encoding="utf8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    unresolved = [r["index"] for r in rows if not r["ok"]]
    result = dict(
        states_sha256=summary["states_sha256"],
        algorithm_sha256=worker.digest(library),
        intervals=len(rows),
        unresolved=unresolved,
        lower_bound_mm=None if unresolved else min(r["lower_mm"] for r in rows),
    )
    dest.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(result)
    return not unresolved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("library", type=Path)
    parser.add_argument("dest", type=Path)
    raise SystemExit(0 if verify(**vars(parser.parse_args())) else 1)
