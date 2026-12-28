"""非対称な接触接線。面内と移動する接触縁の寄与を、節点力の中心差分と別々に照合。"""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import os
import runpy
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from fingersim.fem import worker, xplt
from fingersim.fem.pip.model import PipCase, make_pip
from fingersim.fem.pip.pressure import pressure_interval

pair = runpy.run_path(str(Path(__file__).with_name("check-pip-paired.py")))
quad = pair["quad"]


@lru_cache
def kernel():
    src = Path(__file__).with_name("pip-check-variation.cpp")
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "variation.so"
        subprocess.run(
            [os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-shared", "-fPIC", str(src), "-o", str(exe)],
            check=True,
        )
        fn = ctypes.CDLL(str(exe)).variations
    ptr = np.ctypeslib.ndpointer("float64", flags="C_CONTIGUOUS")
    index = np.ctypeslib.ndpointer("int32", flags="C_CONTIGUOUS")
    integer = ctypes.c_int
    fn.argtypes = [
        integer,
        index,
        integer,
        index,
        ptr,
        ptr,
        ptr,
        integer,
        *[ctypes.c_double] * 4,
        ptr,
        ptr,
        ptr,
        integer,
    ]
    fn.restype = integer
    return fn


def variation(x, prev, dx, left, right, order, kn, mu, reg, radius=1.2, *, turns=False):
    a, b = (np.ascontiguousarray(m, dtype=np.int32) for m in (left, right))
    x, prev, dx = (np.ascontiguousarray(p, dtype=float) for p in (x, prev, dx))
    if (
        x.ndim != 2
        or x.shape[1:] != (3,)
        or x.shape != prev.shape
        or x.shape != dx.shape
        or not np.isfinite([x, prev, dx]).all()
        or not np.isfinite([kn, mu, reg, radius]).all()
        or min(kn, reg, radius) <= 0
        or mu < 0
        or not np.array_equal(a, left)
        or not np.array_equal(b, right)
        or any(m.shape[1:] != (4,) or not len(m) or m.min() < 0 or m.max() >= len(x) for m in (a, b))
        or order not in (2, 4, 8)
    ):
        raise ValueError("四角形 2 面と有効な配置・接触条件が必要です")
    bulk, edge = np.zeros_like(x), np.zeros_like(x)
    stats = np.zeros(3)
    count = kernel()(len(a), a, len(b), b, x, prev, dx, order, radius, kn, mu, reg, bulk, edge, stats, int(turns))
    if not np.isfinite([bulk, edge]).all() or not np.isfinite(stats).all():
        raise ValueError("接触力の微分が有限ではありません")
    return bulk, edge, stats, count


def residual(x, prev, left, right, order, kn, mu, reg, radius=1.2, *, turns=False):
    out = np.zeros_like(x)
    points = quad["sections"](x[left], x[right], order, radius, mapping=True, turns=turns)
    pair["project"](x, x - prev, left, right, mu, reg, kn, points, 1.0, (None, None), out)
    return out


def probe(x, prev, dx, left, right, order, kn, mu, reg, steps, *, turns=False):
    bulk, edge, stats, count = variation(x, prev, dx, left, right, order, kn, mu, reg, turns=turns)
    size = np.linalg.norm
    tangent = bulk + edge
    if not size(tangent):
        raise ValueError("指定した摂動では節点力が変わりません")
    for h in steps:
        r1, r2 = (residual(x + k * h * dx, prev, left, right, order, kn, mu, reg, turns=turns) for k in (-1, 1))
        fd = (r1 - r2) / (2 * h)
        norm = size(fd)
        yield dict(
            order=order,
            step_mm=h,
            turns=turns,
            edge_points=count,
            edge_mm=stats[0],
            edge_integral_N_per_mm=stats[1],
            edge_peak_MPa=stats[2],
            fd_N_per_mm=norm,
            bulk_N_per_mm=size(bulk),
            edge_N_per_mm=size(edge),
            bulk_error=size(fd - bulk) / norm,
            full_error=size(fd - tangent) / norm,
            net_N_per_mm=size(tangent.sum(axis=0)),
            max_error_N_per_mm=np.max(abs(fd - tangent)),
        )


def panel(kind):
    # 主面に対し、相手面は逆向き。共有縁を含む連続 2 面。外縁の荷重は 0 とは限らない。
    a = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    low, high = (-0.45, 1.35) if kind == "inside" else (0.17, 0.79)
    x0, x1 = (-0.2, 1.3) if kind == "inside" else (-0.3, 0.84)
    b = np.array([[x, y, -0.012] for y in (low, high) for x in (x0, 0.38, x1)])
    vertices = np.vstack((a, b))
    if kind in ("inside", "curved"):
        vertices[:4, 2] += [0.0, 0.013, 0.026, -0.008]
        vertices[4:, 2] += [-0.02, 0.005, 0.046, -0.014, -0.005, 0.034]
        vertices[6, :2] += [0.055, -0.04]
        vertices[3, 0] = -0.041
    elif kind != "flat":
        raise ValueError("平面または曲面を指定してください")
    prev = vertices.copy()
    prev[:4] += [[0.005, -0.002, 0.0], [0.013, 0.002, 0.008], [0.01, 0.004, 0.02], [0.007, -0.008, 0.003]]
    prev[4:, 0] -= 0.002 * np.arange(6)
    return vertices, prev, np.array([[0, 1, 2, 3]]), np.array([[4, 7, 8, 5], [5, 8, 9, 6]])


def manufacture(*, turns=False):
    for kind in ("flat", "inside", "curved"):
        x, prev, a, b = panel(kind)
        for mu in (0.0, 0.04):
            for side, (left, right) in enumerate(((a, b), (b, a))):
                for order in (2, 4, 8):
                    for k in range(3):
                        dx = np.random.default_rng(240 + k).normal(size=x.shape)
                        dx /= np.linalg.norm(dx, axis=1).max()
                        for row in probe(
                            x, prev, dx, left, right, order, 108.0, mu, 0.0012, (2.0e-5, 2.0e-6, 2.0e-7), turns=turns
                        ):
                            yield dict(panel=kind, mu=mu, direction=k, side=side, **row)


def positions(ref, fields, low, index):
    """FEBio の節点位置を、倍精度の基準点と高位変位を足した後で補正する。"""
    pos = np.asarray(ref, dtype=np.float64) + fields["displacement", 0][index]
    if low is not None:
        pos += low[index]
    return pos


def pose(job, path, index, orders, *, turns=False):
    info = json.loads((job / "case.json").read_text())
    case = PipCase(**info["case"])
    deck = make_pip(case)
    if (
        not case.paired_contact
        or deck.xml() != (job / "input/model.feb").read_bytes()
        or worker.digest(job / "input/model.feb") != info["input_sha256"]
    ):
        raise ValueError("両面積分の入力と一致しません")
    times = xplt.saved_times(path)
    if index < 0:
        index += len(times)
    if not 1 <= index < len(times):
        raise ValueError("前時刻のある姿勢を指定してください")
    fields = xplt.read(path, times, deck=deck)
    ref = np.concatenate([p[0] for p in deck.pieces.values()])
    correction = pair["position_residual"](deck, fields)
    prev, x = positions(ref, fields, correction, slice(index - 1, index + 1))
    reg = case.regularization * float(times[index] - times[index - 1])
    digest = worker.digest(path)
    for j, (name, ((a, _), (b, _))) in enumerate(deck.contacts.items()):
        if name == "fds_p2":
            continue
        record = deck.contact[j]
        kn, mu = float(record.findtext("penalty")), float(record.findtext("fric_coeff"))
        a, b = a.reshape(-1, 4) - 1, b.reshape(-1, 4) - 1
        for side, (left, right) in enumerate(((a, b), (b, a))):
            if not len(quad["sections"](x[left], x[right], 2, mapping=True)):
                continue
            for order in orders:
                for k in range(2):
                    dx = np.random.default_rng(240).normal(size=x.shape) if k else x - prev
                    dx /= np.linalg.norm(dx[np.unique(np.r_[a, b])], axis=1).max()
                    for row in probe(
                        x, prev, dx, left, right, order, kn, mu, reg, (2.0e-6, 2.0e-7, 2.0e-8), turns=turns
                    ):
                        yield dict(
                            id=case.key,
                            sha256=digest,
                            correction=correction is not None,
                            step=index,
                            time=times[index],
                            contact=name,
                            side=side,
                            mu=mu,
                            direction=k,
                            **row,
                        )


def face_loads(x, a, b, eps, radius, order, paired, turns):
    """主面を保ったまま、区間の分割点だけを変える。両面化の場合は相手側の寄与も元の面に戻す。"""
    base = quad["sections"](x[a], x[b], order, radius, turns=turns)
    if paired:
        add = quad["sections"](x[b], x[a], order, radius, turns=turns, mapping=True)
        if len(add):
            j = add[:, 5].astype(int)
            for i, val in enumerate((add[:, 2], add[:, 2] * add[:, 3])):
                base[:, i] += np.bincount(j, weights=val, minlength=len(a))
            base[:, 3] += np.bincount(j, minlength=len(a))
        base[:, :2] *= 0.5
    base[:, 1] *= eps
    return base


def compare_turns(job, orders):
    """往復の全保存姿勢。再平衡や P02 の代用にはしない。"""
    model = quad["Frozen"](job, allow_reverse=True, allow_paired=True)
    c = model.d.case
    if not c.section_order:
        raise ValueError("区間積分を用いた試行を指定してください")
    if c.paired_contact:
        pair["check_hash"](model.info, c.contact_tangent != "standard")
    correction = pair["coordinates"](model)
    for label, i in model.frames(None):
        x = positions(model.x, model.f, correction, i)
        for name, (_, a, b, eps, radius) in model.par.items():
            ref = model.calc(name, i, 0)
            solver = pressure_interval(ref[:, 0], ref[:, 1])
            for n in orders:
                left, right = [
                    face_loads(x, a, b, eps, radius, n, c.paired_contact and name != "fds_p2", turn)
                    for turn in (False, True)
                ]
                before, after = [pressure_interval(w[:, 0], w[:, 1]) for w in (left, right)]
                r = dict(
                    id=c.key,
                    xplt_sha256=model.info["files"]["solve.xplt"],
                    correction=correction is not None,
                    pose=label,
                    contact=name,
                    order=n,
                    changed_points=int(np.sum(left[:, 3] != right[:, 3])),
                    left_points=int(left[:, 3].sum()),
                    right_points=int(right[:, 3].sum()),
                    area_abs_mm2=np.abs(right[:, 0] - left[:, 0]).sum(),
                    load_abs_N=np.abs(right[:, 1] - left[:, 1]).sum(),
                    area_change_mm2=right[:, 0].sum() - left[:, 0].sum(),
                    load_change_N=right[:, 1].sum() - left[:, 1].sum(),
                    active_change=(before is None) != (after is None),
                    p95_change_MPa=after["p95_MPa"] - before["p95_MPa"] if after and before else None,
                )
                for tag, data in (("solver", solver), ("left", before), ("right", after)):
                    for k in ("face_id", "p95_MPa", "area_mm2", "normal_N"):
                        r[tag + "_" + k] = data[k] if data else None
                yield r


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--turns", action="store_true", help="投影する縁と接触境界の折返しで区切る")
    p.add_argument("--compare-turns", action="store_true", help="全指定姿勢で折り返しの分割による面圧差を確認")
    p.add_argument("--job", type=Path)
    p.add_argument("--xplt", type=Path, help="途中停止の診断にも使用。判定対象には含めない")
    p.add_argument("--step", type=int, default=-1)
    p.add_argument("--orders", type=int, nargs="+", choices=(2, 4, 8), default=(4, 8))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.xplt and not args.job:
        p.error("--xplt には --job が必要です")
    if args.compare_turns and (not args.job or args.xplt or args.turns or args.step != -1):
        p.error("--compare-turns は --job の完走結果を用います")
    rows = list(
        compare_turns(args.job, args.orders)
        if args.compare_turns
        else pose(args.job, args.xplt or args.job / "raw/solve.xplt", args.step, args.orders, turns=args.turns)
        if args.job
        else manufacture(turns=args.turns)
    )
    if not rows:
        raise ValueError("荷重が生じた面がありません")
    with args.out.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    if args.compare_turns:
        print(
            len(rows),
            sum(r["changed_points"] > 0 for r in rows),
            sum(r["active_change"] for r in rows),
            max(abs(r["p95_change_MPa"] or 0) for r in rows),
        )
        return
    print(
        len(rows),
        max(r["net_N_per_mm"] for r in rows),
        max(r["full_error"] for r in rows if r["order"] == max(z["order"] for z in rows)),
    )


if __name__ == "__main__":
    main()
