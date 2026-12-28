"""支持層の圧縮則。中央節点が自由な立方体の圧縮・せん断・回転を解析解で検査する。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from fingersim.fem import jobs, worker, xplt
from fingersim.fem.model import tag
from fingersim.fem.pip.model import COMPRESSION, DENSITY, DISTORTION, PipDeck

TOOLS = Path(__file__).resolve().parent
MODULUS = 6.0
NU = 0.30


def path(mixed):
    """正の J を与えて戻す。単純圧縮と、せん断および左からの回転を重ねる試験。"""
    stretch = np.array(
        [1, 1.08, 1.16, 1.08, 1, 0.999, 1, 0.95, 0.9, 0.85, 0.8, 0.75, 0.70, 0.65, 0.6, 0.55, 0.5, 0.45, 0.4, 0.35, 0.3]
    )
    stretch = np.r_[stretch, stretch[-2::-1]]
    F = np.tile(np.eye(3), (len(stretch), 1, 1))
    F[:, 2, 2] = stretch
    if mixed:
        rotation = np.zeros_like(F)
        theta = np.deg2rad(47) * np.sin(np.pi * np.arange(len(F)) / (len(F) - 1))
        theta[-1] = 0
        rotation[:, 0, 0] = rotation[:, 1, 1] = np.cos(theta)
        rotation[:, 0, 1] = -np.sin(theta)
        rotation[:, 1, 0] = np.sin(theta)
        rotation[:, 2, 2] = 1
        F[:, 0, 2] = 0.39 * np.sin(theta)
        F[:, 1, 2] = 0.26 * np.sin(theta)
        F = rotation @ F
    return F


def specs():
    for a in COMPRESSION:
        for mixed in (False, True):
            yield f"pressure-{int(2 * a)}-{int(mixed)}", a, mixed


def cases(distortion):
    for name, a, mixed in specs():
        yield name, a, mixed, 0.0
    if distortion:
        for a in (0.0, 2.0, 4.0):
            for b in DISTORTION[1:]:
                for mixed in (False, True):
                    yield f"strain-{int(2 * a)}-{int(16 * b)}-{int(mixed)}", a, mixed, b


def setting(a, mixed, b):
    case = dict(test="compression", exponent=a, mixed=mixed)
    if b:
        case.update(test="distortion", distortion=b)
    return case


def coupon(a, mixed, b=0.0):
    if b not in DISTORTION:
        raise ValueError("等容変形の未登録の係数です")
    if a not in COMPRESSION:
        raise ValueError("圧縮則に未登録の指数です")
    F = path(mixed)
    t = np.arange(len(F), dtype=float)
    d = PipDeck(SimpleNamespace(times=t, contact=True, dynamic=False, forces=0 * t, angles=t * 0))
    zz, yy, xx = np.indices((3, 3, 3))
    X = np.stack([xx, yy, zz], axis=-1) / 2
    ids = np.arange(1, 28).reshape(3, 3, 3)
    face = np.stack([ids[:, :-1, :-1], ids[:, :-1, 1:], ids[:, 1:, 1:], ids[:, 1:, :-1]], axis=-1)
    cells = np.concatenate([face[:-1], face[1:]], axis=-1).reshape(-1, 8)
    mat = tag(d.mat, "material", type="neo-Hookean", id=1, name="interface")
    tag(mat, "density", DENSITY)
    tag(mat, "E", MODULUS)
    tag(mat, "v", NU)
    if a:
        tag(mat, "fs_compression", a)
    if b:
        tag(mat, "fs_distortion", b)
    d.mesh_part("interface", X, ids, cells, face.reshape(3, -1, 4), "hex8", None)
    for i, x in enumerate(X.reshape(-1, 3), 1):
        if i == 14:
            continue
        displacement = F @ x - x
        for j, dof in enumerate("xyz"):
            d.move([i], dof, 1, lc=d.curve(t, displacement[:, j]))
    for section in (d.rigid, d.loads, d.contact):
        d.root.remove(section)
    plot = tag(d.output, "plotfile", type="febio")
    for key in ("displacement", "reaction forces", "stress", "element strain energy"):
        tag(plot, "var", type=key)
    tag(plot, "compression", 0)
    return d


def exact(F, a, b=0.0):
    """一様変形。基準面に P を掛け、1/4 mm² の各面の 4 隅に等分配する。"""
    J = np.linalg.det(F)
    L = np.log(J)
    mu = MODULUS / (2 * (1 + NU))
    lam = MODULUS * NU / ((1 + NU) * (1 - 2 * NU))
    if a and J < 1:
        p = lam * (1 - J ** (-a)) / a
        U = lam * ((J ** (-a) - 1) / a + L) / a
    else:
        p = lam * L
        U = lam * L**2 / 2
    W = mu * ((np.sum(F**2) - 3) / 2 - L) + U
    P = mu * F + (p - mu) * np.linalg.inv(F).T
    if b:
        scale = np.cbrt(J) ** -2
        trace = np.vdot(F, F)
        z = trace * scale - 3
        W += mu * b * z**2 / 4
        P += mu * b * z * scale * (F - trace / 3 * np.linalg.inv(F).T)
    s = P @ F.T / J
    # 節点積分重みは面ごとに 1:2:1 のテンソル積。
    f = np.zeros((3, 3, 3, 3))
    weights = np.outer([1, 2, 1], [1, 2, 1]) / 16.0
    for axis in range(3):
        side = f.swapaxes(0, 2 - axis)
        for sign in (-1, 1):
            side[1 + sign] += sign * weights[..., None] * P[:, axis]
    return W, s, f.reshape(-1, 3)


def prepare(root, distortion=False):
    root.mkdir(parents=True)
    names = []
    for name, a, mixed, b in cases(distortion):
        job = root / name
        (job / "input").mkdir(parents=True)
        xml = job / "input/model.feb"
        xml.write_bytes(coupon(a, mixed, b).xml())
        names.append(name)
        jobs.save(
            job / "case.json",
            dict(format=1, case=setting(a, mixed, b), input_sha256=worker.digest(xml)),
        )
    jobs.save(root / "batch.json", dict(format=1, jobs=names))


def check(root, distortion=False):
    if json.loads((root / "batch.json").read_text()) != {"format": 1, "jobs": [n for n, _, _, _ in cases(distortion)]}:
        raise ValueError("材料の試験片が欠落または重複しています")
    for name, a, mixed, b in cases(distortion):
        job = root / name
        raw = job / "raw"
        meta = json.loads((job / "case.json").read_text())
        info = json.loads((job / "worker.json").read_text())
        d = coupon(a, mixed, b)
        xml = job / "input/model.feb"
        if (
            meta
            != {
                "format": 1,
                "case": setting(a, mixed, b),
                "input_sha256": worker.digest(xml),
            }
            or xml.read_bytes() != d.xml()
            or info["returncode"]
            or info["linear_solver"] != "pardiso"
            or (
                distortion
                and info.get("distortion_patch_sha256") != worker.digest(TOOLS / "febio-4.13-distortion.patch")
            )
            or info.get("compression_patch_sha256") != worker.digest(TOOLS / "febio-4.13-compression.patch")
            or any(worker.digest(raw / k) != info["files"][k] for k in ("console.txt", "solve.log", "solve.xplt"))
        ):
            raise ValueError(f"圧縮試験の入力、実行ファイル、出力の不一致 {name}")
        times, _ = xplt.state_times(raw / "solve.xplt", d.times)
        residual = jobs.equilibrium_residual((raw / "solve.log").read_text(errors="replace"), times)
        if not np.array_equal(times, d.times) or not residual["ok"]:
            raise ValueError(f"時刻または釣り合いの不一致 {name}")
        data = xplt.read(raw / "solve.xplt", times, deck=d)
        X = d.pieces["interface"][0]
        for i, F in enumerate(path(mixed)):
            W, s, f = exact(F, a, b)
            fields = [
                ("u_mm", data["displacement", 0][i], X @ F.T - X, 2e-7),
                ("reaction_N", -data["reaction forces", 0][i], f, 1e-6),
                ("stress_MPa", data["stress", 1][i], np.tile(s[[0, 1, 2, 0, 1, 0], [0, 1, 2, 1, 2, 2]], (8, 1)), 2e-6),
                ("energy_N_mm", data["element strain energy", 1][i, :, 0], np.full(8, W / 8), 1e-7),
            ]
            row = dict(
                test=name,
                exponent=a,
                **({"distortion": b} if distortion else {}),
                mixed=mixed,
                step=i,
                J=np.linalg.det(F),
                stress_zz_MPa=s[2, 2],
                energy_N_mm=W,
                max_residual_N=residual["max_norm_N"],
                xplt_sha256=info["files"]["solve.xplt"],
            )
            for k, actual, target, atol in fields:
                error = abs(actual.astype(float) - target).max()
                if actual.shape != target.shape or not np.allclose(actual, target, atol=atol, rtol=2e-6):
                    raise ValueError(f"均一変形の解析解との差が大きすぎます {name} {i} {k} {error}")
                row["max_error_" + k] = error
            yield row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("batch", type=Path)
    p.add_argument("--distortion", action="store_true", help="等容変形の追加項と体積圧縮を組み合わせる")
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.prepare:
        prepare(args.batch, args.distortion)
        return
    rows = list(check(args.batch, args.distortion))
    with args.out.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "states")


if __name__ == "__main__":
    main()
