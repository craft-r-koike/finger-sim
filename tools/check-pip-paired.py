"""掌側の両面積分。傾斜面での厳密解と、PIP の保存変位から復元した両側の節点力を照合。"""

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
from types import SimpleNamespace

import numpy as np

from fingersim.fem import jobs, worker, xplt
from fingersim.fem.pip import CONTACT_TANGENTS
from fingersim.fem.pip.edge_contact import dot, norm, quad_weights
from fingersim.fem.pip.metrics import percentile95
from fingersim.fem.pip.model import PipDeck, face, rotate
from fingersim.fem.pip.pressure import verify_rules

quad = runpy.run_path(str(Path(__file__).with_name("check-pip-quadrature.py")))
# 予備時刻で傾きを設定して離しておく。以後の圧縮・離隔・再接触中は傾きは一定。
CUT = np.array([1.2, 1.2, -0.1, 0.37, 0.95, 0.95, 0.37, 1.1, 0.05])
SHIFT = np.array([0, 0, 0, 0.06, 0.18, -0.06, -0.06, 0.12, 0])
MU = 0.04
VREG = 0.12
SLOPE = 0.04
COEFFICIENT = 108.0
KEYS = (
    "contact area",
    "normal load",
    "peak overlap",
    "peak pressure",
    "shear load",
    "normal slip",
    "normal slip x",
    "friction loss",
)


def specs():
    for angle in (0, 45, 80):
        for order in (2, 4, 8):
            for reverse in (False, True):
                yield f"paired-{angle}-{order}-{int(reverse)}", (angle, order, reverse)


def common_shift():
    """両側の既知の剛体並進を重ねる。各軸で単精度丸めの残差が必ず生じる。"""
    return np.arange(len(CUT))[:, None] * np.array([0.123456789, -0.037654321, 0.078912345])


def coupon(angle, order, reverse, *, tangent="standard", precision=False):
    """静止面 1 枚、相手は継ぎ目をまたぐ 2 枚。接触面以外の節点は自由。"""
    times = np.arange(len(CUT), dtype=float)
    case = SimpleNamespace(
        contact=True,
        extensor_profile="surface",
        dynamic=False,
        forces=times,
        angles=np.zeros_like(times),
        times=times,
        layers=2,
        volar_grid="native",
        layer_spacing="uniform",
        volar=True,
        reverse=reverse,
        slip_x=True,
        nominal_penalty=True,
        paired_contact=True,
        closed_bone=False,
        position_correction=precision,
        contact_tangent=tangent,
        penalty=1.0,
        max_augmentations=40,
        requires_patch=True,
        regularization=VREG,
        contact_points=4,
        section_order=order,
        tensor_penalty=False,
    )
    d = PipDeck(case)
    u, v = np.meshgrid([0.0, 1.0], [0.0, 1.0])
    flat = d.sheet("flat", rotate(np.stack([u, v, u * 0 + 1], -1), angle), 1.0)
    for k, axis in enumerate("xyz"):
        if precision:
            d.move(flat.nodes[0].ravel(), axis, 1, lc=d.curve(times, common_shift()[:, k]))
        else:
            d.move(flat.nodes[0].ravel(), axis, 0)
    u, v = np.meshgrid([-0.5, 0.5, 1.5], [-0.5, 1.5])
    xy = np.stack([u, v, u * 0 - 0.08], -1)
    tilt = d.sheet("tilt", rotate(xy, angle), 1.0)
    for node, (x, _, z) in zip(tilt.nodes[-1].ravel(), xy.reshape(-1, 3), strict=True):
        dz = SLOPE * (x + SHIFT - CUT) - z
        dz[0] = 0
        disp = rotate(np.stack([SHIFT, 0 * SHIFT, dz], -1), angle)
        if precision:
            disp += common_shift()
        for k, axis in enumerate("xyz"):
            d.move([node], axis, 1, lc=d.curve(times, disp[:, k]))
    d.pair("pair", face(flat, True), face(tilt), mu=MU, reverse=reverse)
    if float(d.contact[0].findtext("penalty")) != COEFFICIENT:
        raise ValueError("平面試験の係数が異なります")
    return d


def prepare(folder, *, tangent="standard", precision=False):
    folder.mkdir(parents=True)
    names = []
    for name, args in specs():
        path = folder / name
        (path / "input").mkdir(parents=True)
        xml = path / "input/model.feb"
        xml.write_bytes(coupon(*args, tangent=tangent, precision=precision).xml())
        jobs.save(
            path / "case.json",
            dict(
                format=1,
                case=dict(
                    test="paired",
                    args=args,
                    **({"precision": True} if precision else {}),
                    **({"tangent": tangent} if tangent != "standard" else {}),
                ),
                input_sha256=worker.digest(xml),
            ),
        )
        names.append(name)
    jobs.save(folder / "batch.json", dict(format=1, jobs=names))


def exact(angle, step):
    """平面 x=t を基準に積分。傾斜面からの投影では x₂=c+(t−c)/s², dA₂=dt dy/s。"""
    if not 1 <= step < len(CUT):
        raise ValueError("検査時刻が範囲外です")
    c, dx = CUT[step], SHIFT[step] - SHIFT[step - 1]
    m, s = SLOPE, np.hypot(1, SLOPE)
    dz = m * (dx - c + CUT[step - 1])
    # 静止面上での積分。P は移動面が静止面に伝える力の大きさの係数。
    start = float(np.clip(c, 0, 1))
    length = 1 - start
    p = COEFFICIENT * m * length * ((1 + start) / 2 - c)
    first = COEFFICIENT * m * ((1 - start**3) / 3 - c * (1 - start**2) / 2)
    result = dict.fromkeys(KEYS, 0.0)
    linear = np.zeros(3)
    # 両方で主面の相手に対する移動を使う。記録値の向きは静止面にそろえる。
    for scale, n, tangent, ds, sign in (
        (1, [0, 0, 1], [1, 0, 0], -dx, 1),
        (s, [-m / s, 0, 1 / s], [1 / s, 0, m / s], (dx + m * dz) / s, -1),
    ):
        force = p / (2 * scale**2)
        speed = MU * ds / np.hypot(ds, VREG)
        linear += (np.array(n) - sign * np.array(tangent) * speed) / (2 * scale**2)
        result["contact area"] += length / (2 * scale)
        result["normal load"] += force
        result["shear load"] += force * abs(speed)
        result["normal slip"] += force * abs(ds)
        result["normal slip x"] += force * ds * sign * rotate(tangent, angle)[0]
        result["friction loss"] += force * speed * ds
    result["peak overlap"] = max(0, m * (1 - c))
    result["peak pressure"] = result["peak overlap"] * COEFFICIENT
    nodal = rotate(np.array([p - first, first] * 2)[:, None] * linear * 0.5, angle)
    return result, nodal


def prescribed_errors(deck, f, info):
    """照合するのは既知の変位を持つ節点。相対運動の検査だけでは共通の誤差が消える。"""
    residual = coordinates(SimpleNamespace(d=deck, f=f, info=info))
    ids = deck.sheets["flat"].nodes[0].ravel() - 1
    u = f["displacement", 0][:, ids].astype(float)
    err = np.abs(u - common_shift()[:, None, :]).max(axis=1)
    recovered = np.abs(u + residual[:, ids] - common_shift()[:, None, :]).max(axis=1)
    if np.any(err.max(axis=0) < 1e-10) or np.any(recovered > 2e-13):
        raise ValueError("既知変位を各軸で復元できません")
    return [
        {
            f"{key}_{axis}_mm": r[k]
            for key, r in (("rounded_error", a), ("recovered_error", b))
            for k, axis in enumerate("xyz")
        }
        for a, b in zip(err, recovered, strict=True)
    ]


def read_coupon(job, angle, order, reverse, *, tangent="standard", precision=False):
    deck = coupon(angle, order, reverse, tangent=tangent, precision=precision)
    info = json.loads((job / "worker.json").read_text())
    raw = job / "raw"
    check_hash(info, tangent != "standard")
    if info["returncode"] or deck.xml() != (job / "input/model.feb").read_bytes() or info["linear_solver"] != "pardiso":
        raise ValueError("既知変位の試験の入力またはソルバが異なります")
    for path in ("solve.log", "solve.xplt", "console.txt"):
        if worker.digest(raw / path) != info["files"][path]:
            raise ValueError("一次出力が一致しません")
    log = (raw / "solve.log").read_text(errors="replace")
    verify_rules(deck, log)
    t, _ = xplt.state_times(raw / "solve.xplt", deck.times)
    if not np.array_equal(t, deck.times) or not jobs.equilibrium_residual(log, t)["ok"]:
        raise ValueError("指定した時刻または平衡検査が不一致です")
    f = xplt.read(raw / "solve.xplt", t, deck=deck)
    restored = prescribed_errors(deck, f, info) if precision else None
    for step in range(1, len(t)):
        expected, nodal = exact(angle, step)
        x = f["fs front contact", 0][step]
        flat = x[deck.sheets["flat"].nodes[0].ravel() - 1]
        tilt = x[deck.sheets["tilt"].nodes[-1].ravel() - 1]
        if not np.allclose(flat, nodal, atol=1e-8, rtol=2e-6) or norm(flat.sum(0) + tilt.sum(0)) > 1.0e-6:
            raise ValueError(f"既知変位の節点力と不一致 {job} {step}")
        row = dict(
            name=job.name,
            **({"tangent": tangent} if tangent != "standard" else {}),
            angle=angle,
            order=order,
            reverse=reverse,
            step=step,
            peak_nodal_error_N=abs(nodal - flat).max(),
            net_error_N=norm(flat.sum(0) + tilt.sum(0)),
        )
        if restored is not None:
            row.update(restored[step])
        for side in (1, 2):
            fixed = (side == 1) != reverse
            a = f["fs contact area", side][step, :, 0].astype(float)
            load = f["fs normal load", side][step, :, 0].astype(float)
            for key in KEYS:
                # Gauss 点での最大値は接触域境界の真の最大とは別に検証する。
                if key.startswith("peak"):
                    continue
                value = f["fs " + key, side][step, :, 0].sum(dtype=float)
                if key == "normal slip x" and not fixed:
                    value = -value
                if not np.isclose(value, expected[key], rtol=2e-6, atol=1e-8):
                    raise ValueError(f"積分量の不一致 {job.name} {side} {step} {key} {value} {expected[key]}")
                label = key.replace(" ", "_")
                row["exact_" + label] = expected[key]
                row[("flat_" if fixed else "tilt_") + label] = value
            p95 = percentile95(load[None], a[None])[0]
            row["flat_p95_MPa" if fixed else "tilt_p95_MPa"] = p95 if np.isfinite(p95) else None
        yield row


def check_hash(info, variation=False):
    if variation:
        for ext, kind in (("hpp", "header"), ("patch", "patch")):
            if info.get("variation_" + kind + "_sha256") != worker.digest(
                Path(__file__).with_name("febio-4.13-variation." + ext)
            ):
                raise ValueError("接触接線のパッチまたはヘッダが一致しません")
    for k in ("contact", "quadrature", "lattice", "section", "paired"):
        if info.get(k + "_patch_sha256") != worker.digest(Path(__file__).with_name("febio-4.13-" + k + ".patch")):
            raise ValueError(f"ソルバに同じ {k} パッチが必要です")
    if info.get("section_header_sha256") != worker.digest(Path(__file__).with_name("febio-4.13-section.hpp")):
        raise ValueError("区間積分のヘッダが一致しません")


def accumulate(side, index, area, pressure, gap, slip, fraction, sign):
    """向きを持つ値だけ符号を換える。両側とも同じ面積重みを使う。"""
    mag = norm(slip)
    load = area * pressure
    for k, values in [
        (0, area),
        (1, load),
        (4, load * fraction),
        (5, load * mag),
        (6, load * slip[:, 0] * sign),
        (7, load * mag * fraction),
    ]:
        side[:, k] += np.bincount(index, weights=values, minlength=len(side))
    np.maximum.at(side[:, 2], index, gap)
    np.maximum.at(side[:, 3], index, pressure)


def tangents(position, u, v):
    a, b, c, d = position.transpose(1, 0, 2)
    mixed = a - b + c - d
    return b - a + v[:, None] * mixed, d - a + u[:, None] * mixed


def project(x, delta, source, target, mu, regularization, stiffness, points, weight, fields, forces):
    """二つの材料位置と主面法線の変化率から正則化摩擦を再計算。全節点の合力に加える。"""
    if not len(points):
        return 0.0
    if points.shape[1:] != (8,) or not np.isfinite(points).all():
        raise ValueError("接触区間の座標が不正です")
    u, v, a, gap, i, j, r, s = points.T
    ii, jj = i.astype(int), j.astype(int)
    A, B = quad_weights(u, v), quad_weights(r, s) if target.shape[1] == 4 else np.column_stack([1 - r - s, r, s])
    if (
        not np.array_equal(ii, i)
        or not np.array_equal(jj, j)
        or min(ii.min(), jj.min()) < 0
        or ii.max() >= len(source)
        or jj.max() >= len(target)
        or min(A.min(), B.min()) < -1e-10
        or min(gap.min(), a.min(), stiffness, regularization) <= 0
    ):
        raise ValueError("法線貫入、面積、剛性、摩擦正則化または面番号の範囲が不正です")
    f, h = source[ii], target[jj]
    gu, gv = tangents(x[f], u, v)
    du, dv = tangents(delta[f], u, v)
    normal = np.cross(gu, gv)
    det = norm(normal)
    if np.any(det <= 0):
        raise ValueError("主面の向きが定まりません")
    normal /= det[:, None]

    def relative(p):
        return np.einsum("ij,ijk->ik", A, p[f]) - np.einsum("ij,ijk->ik", B, p[h])

    distance = relative(x)
    error = norm(distance - gap[:, None] * normal).max()
    if error > 1.0e-8 or not np.isfinite(error):
        raise ValueError("二面の接触位置が一致しません")
    # 法線回転の接線成分を補正する。両端の相対変位だけでは剛体の回転で誤差が出る。
    corr = (np.cross(du, gv) + np.cross(gu, dv)) / det[:, None]
    slip = relative(delta) - gap[:, None] * corr
    slip -= dot(normal, slip)[:, None] * normal
    speed = norm(slip)
    scale = mu / np.hypot(speed, regularization)
    area = a * weight
    pressure = stiffness * gap
    impulse = -(area * pressure)[:, None] * (normal + scale[:, None] * slip)
    for side, indices, ids, shape, sign in ((fields[0], ii, f, A, 1), (fields[1], jj, h, B, -1)):
        if side is not None:
            accumulate(side, indices, area, pressure, gap, slip, scale * speed, sign)
        for k in range(ids.shape[1]):
            np.add.at(forces, ids[:, k], (sign * shape[:, k])[:, None] * impulse)
    return error


def integrate(x, delta, a, b, mu, reg, stiffness, radius, order, *, paired=True):
    if a.shape[1] != 4 or b.shape[1] not in ((4,) if paired else (3, 4)):
        raise ValueError("両面積分には二つの四角形面が必要です")
    values = (np.zeros((len(a), len(KEYS))), np.zeros((len(b), len(KEYS))) if paired else None)
    force = np.zeros_like(x, dtype=float)
    err = 0.0
    counts = []
    for side in range(2 if paired else 1):
        left, right = (b, a) if side else (a, b)
        pts = quad["sections"](x[left], x[right], order, radius, mapping=True)
        counts.append(len(pts))
        err = max(
            err,
            project(
                x,
                delta,
                left,
                right,
                mu,
                reg,
                stiffness,
                pts,
                0.5 if paired else 1.0,
                values[::-1] if side else values,
                force,
            ),
        )
    return values, force, counts, err


@lru_cache
def audit_kernel():
    src = Path(__file__).with_name("pip-check-paired.cpp")
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "audit.so"
        subprocess.run(
            [os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-shared", "-fPIC", str(src), "-o", str(exe)],
            check=True,
        )
        f = ctypes.CDLL(str(exe)).paired_audit
    ptr = np.ctypeslib.ndpointer("float64", flags="C_CONTIGUOUS")
    f.argtypes = [ctypes.c_int] * 5 + [ctypes.c_double] * 4 + [ptr] * 9
    f.restype = ctypes.c_int64
    return f


def stream(x, delta, a, b, mu, reg, stiffness, radius, order, *, paired=True):
    """薄い立体・外縁細分で全投影点を記憶できない場合の、同一積分則の再検算。

    面ごとの値を両面に加算し、節点力だけは各面の四隅から全体に戻す。
    全投影点を取る integrate と同じ位置・隙間の検査を行う。
    """
    if (
        x.ndim != 2
        or x.shape[1] != 3
        or delta.shape != x.shape
        or not np.isfinite(x).all()
        or not np.isfinite(delta).all()
        or a.ndim != 2
        or a.shape[1] != 4
        or b.ndim != 2
        or b.shape[1] not in ((4,) if paired else (3, 4))
        or any(q.dtype.kind not in "iu" or np.any(q < 0) or np.any(q >= len(x)) or q.size >= 2**29 for q in (a, b))
        or order not in (2, 4, 8)
        or not np.isfinite([stiffness, reg, mu, radius]).all()
        or not min(stiffness, reg, radius) > 0
        or mu < 0
    ):
        raise ValueError("節点、面の対応または接触条件が不正です")
    force = np.zeros_like(x, dtype=float)
    values = (np.zeros((len(a), 8)), np.zeros((len(b), 8)))
    counts = []
    error = np.zeros(1)
    for side in range(2 if paired else 1):
        source, target = (b, a) if side else (a, b)
        if not len(source) or not len(target):
            counts.append(0)
            continue
        xyz = [np.ascontiguousarray(u[q], dtype=np.float64) for u in (x, delta) for q in (source, target)]
        forces = [np.zeros_like(t) for t in xyz[:2]]
        n = audit_kernel()(
            len(source),
            len(target),
            target.shape[1],
            order,
            int(paired),
            radius,
            mu,
            reg,
            stiffness,
            *xyz,
            values[side],
            values[1 - side],
            *forces,
            error,
        )
        if n < 0:
            raise ValueError(f"両面への投影、接触点、法線または積分の検査に失敗しました ({n})")
        counts.append(n)
        for ids, loads in zip((source, target), forces, strict=True):
            np.add.at(force, ids, loads)
    if not all(np.isfinite(q).all() for q in (*values, force, error)):
        raise FloatingPointError("投影点での力または面積が不正です")
    return (values[0], values[1] if paired else None), force, counts, float(error[0])


def p95(side):
    return float(percentile95(side[None, :, 1], side[None, :, 0])[0]) if side[:, 0].sum() else None


def coordinates(m, *, rounded=False):
    """追加変数だけを切り替え、同じ試行から単精度と残差併用の両方を得る。"""
    if m.d.case.position_correction and m.info.get("precision_patch_sha256") != worker.digest(
        Path(__file__).with_name("febio-4.13-precision.patch")
    ):
        raise ValueError("座標出力のパッチが一致しません")
    return position_residual(m.d, m.f, rounded=rounded)


def position_residual(deck, fields, *, rounded=False):
    """元の変位を変えずに残差だけを返す。途中停止の診断でも同じ範囲を検査する。"""
    key = "fs position correction", 0
    d = fields["displacement", 0]
    if not deck.case.position_correction:
        if key in fields or rounded:
            raise ValueError("座標の丸め残差を含む試行が必要です")
        return None
    low = fields.get(key)
    if low is None or low.shape != d.shape or low.dtype != np.float32 or d.dtype != np.float32:
        raise ValueError("座標の丸め残差を確認できません")
    # 軟部組織では半 ULP と FEBio で節点位置を計算するときの double の丸めに限定。
    ids = np.concatenate([s.nodes.ravel() - 1 for s in deck.sheets.values()])
    tol = 0.500001 * np.spacing(np.abs(d[:, ids])) + 2e-12
    if not np.isfinite(low).all() or np.any(np.abs(low[:, ids]) > tol):
        raise ValueError("座標の丸め残差が単精度の範囲を超えています")
    # この PIP 試行では全軸に変位がある。軸ごとの残差を失った出力は認めない。
    if any(not np.any(low[:, ids, i]) for i in range(3)):
        raise ValueError("座標の丸め残差を三軸とも確認できません")
    return None if rounded else low


def audit(m, orders=None, steps=None, *, rounded=False, streaming=False):
    """指定がなければ予荷重、自動細分と全ての保存時刻。P02 はここでの再計算値を使わない。"""
    d = m.d
    c = d.case
    if not c.paired_contact:
        raise ValueError("両面積分の PIP 試行を指定してください")
    check_hash(m.info, c.contact_tangent != "standard")
    integrator = stream if streaming else integrate
    correction = coordinates(m, rounded=rounded)
    orders = tuple(orders or [c.section_order])
    if c.section_order not in orders or len(set(orders)) != len(orders):
        raise ValueError("求解と同じ積分次数を含め、重複を除いてください")
    frames = m.frames(steps) if steps else [(str(i), i) for i in range(len(d.times))]

    def position(i):
        pos = m.x + m.f["displacement", 0][i]
        return pos if correction is None else pos + correction[i]

    for label, i in frames:
        x = position(i)
        dx = x - position(i - 1) if i else x - m.x
        dt = float(d.times[i] - d.times[i - 1]) if i else 1.0
        for order in orders:
            assembled = np.zeros_like(x)
            base = dict(
                id=c.key,
                xplt_sha256=m.info["files"]["solve.xplt"],
                step=int(i),
                time=d.times[i],
                branch=(
                    "preload" if i < d.base_indices[c.preload] else "flexion" if i <= d.angles.argmax() else "extension"
                ),
                angle_deg=d.angles[i],
                mandatory=bool(i in d.base_indices),
                order=order,
                solver_order=c.section_order,
                correction=correction is not None,
            )
            rows = []
            for key, (j, a, b, eps, radius) in m.par.items():
                if np.ptp(eps):
                    raise ValueError("公称係数だけが対象です")
                mu = float(d.contact[j].findtext("fric_coeff"))
                v, forces, n, err = integrator(
                    x, dx, a, b, mu, c.regularization * dt, eps[0], radius, order, paired=key != "fds_p2"
                )
                assembled += forces
                for offset, side in enumerate(v):
                    if side is None:
                        continue
                    g = 2 * j + 1 + offset
                    raw = np.column_stack(
                        [m.f["fs " + k, g][i, :, 0].astype(float) for k in KEYS if k != "normal slip x" or c.slip_x]
                    )
                    ix = [k for k, name in enumerate(KEYS) if name != "normal slip x" or c.slip_x]
                    dif = abs(side[:, ix] - raw).max(0)
                    check = dict(zip((KEYS[j] for j in ix), dif, strict=True))
                    # 単精度の出力を読むため、力・滑走・面積の差は単独でも残す。
                    r = dict(
                        **base,
                        contact=key,
                        side=("secondary" if offset else "primary"),
                        points_first=n[0],
                        points_second=n[1] if len(n) == 2 else 0,
                        projection_error_mm=err,
                        p95_MPa=p95(side),
                        solver_p95_MPa=p95(raw),
                        normal_N=side[:, 1].sum(),
                        area_mm2=side[:, 0].sum(),
                        friction_N_mm=side[:, 7].sum(),
                        **{"max_" + k.replace(" ", "_") + "_error": v for k, v in check.items()},
                    )
                    rows.append(r)
            diff = assembled - m.f["fs front contact", 0][i]
            for r in rows:
                r.update(nodal_max_N=norm(diff).max(), nodal_sum_N=norm(diff).sum(), net_N=norm(assembled.sum(0)))
                if order == c.section_order:
                    p, q = r["p95_MPa"], r["solver_p95_MPa"]
                    r["matches"] = bool(
                        (p is None and q is None or p is not None and q is not None and abs(p - q) <= 0.001)
                        and r["nodal_max_N"] <= 0.001
                        and r["net_N"] <= 1.0e-8
                        and max(v for k, v in r.items() if k.startswith("max_")) <= 0.001
                    )
                else:
                    r["matches"] = None
                yield r
        if i % 20 == 0:
            print(label, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true", help="既知変位の入力 18 条件を作成")
    mode.add_argument("--coupons", action="store_true", help="既知変位の入力 18 条件の照合")
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--orders", nargs="+", choices=[2, 4, 8], type=int)
    p.add_argument("--steps", nargs="+")
    p.add_argument("--stream", action="store_true", help="全投影点の保存を省き、同じ区間積分で面ごとに力を足す")
    p.add_argument("--rounded", action="store_true", help="同じ高精度出力で単精度変位だけから再積分")
    p.add_argument("--tangent", choices=CONTACT_TANGENTS, default="standard", help="既知変位の試験の接線")
    p.add_argument("--precision", action="store_true", help="既知の三軸並進を重ねて丸めの復元を照合")
    args = p.parse_args()
    if args.precision and not (args.prepare or args.coupons):
        p.error("--precision は既知変位の試験で使用します")
    if (args.stream or args.rounded) and (args.prepare or args.coupons):
        p.error("--stream と --rounded は PIP の照合で使用します")
    if args.tangent != "standard" and not (args.prepare or args.coupons):
        p.error("通常の試行の接線は入力から読み取ります")
    if args.prepare:
        prepare(args.root, tangent=args.tangent, precision=args.precision)
        return
    if not args.out:
        p.error("--out が必要です")
    if args.coupons:
        rows = [
            row
            for name, opts in specs()
            for row in read_coupon(args.root / name, *opts, tangent=args.tangent, precision=args.precision)
        ]
    else:
        m = quad["Frozen"](args.root, allow_reverse=True, allow_paired=True)
        rows = list(audit(m, args.orders, args.steps, rounded=args.rounded, streaming=args.stream))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    bad = sum(r.get("matches") is False for r in rows)
    print(len(rows), "rows", bad, "differences")
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
