"""保存済み HEX8 の配置を固定し、主面の積分だけを変える。P02 には代入しない。

--steps f6,e48 は屈曲 6° と伸展 48°。未指定で予荷重直後から全指定角を照合する。
--rules 0,native,16384 は出力そのもの、同じ点での再構成、高密度の独立再積分。
--sections は出力そのものと、接触域の出入りを分割した 2・4・8 点積分。
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import math
import os
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker, xplt
from fingersim.fem.pip.mechanics import reference_volume
from fingersim.fem.pip.metrics import percentile95
from fingersim.fem.pip.model import PipCase, make_pip
from fingersim.fem.pip.normal import ACCURACY_MM, kernel
from fingersim.fem.pip.normal import envelope as measure_gaps
from fingersim.fem.pip.pressure import pressure_interval, verify_rules
from fingersim.fem.solid import Solid

LATTICE = {89: 55, 233: 89, 625: 443, 1597: 987}


@lru_cache
def section_kernel():
    src = Path(__file__).with_name("pip-check-sections.cpp")
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "section.so"
        subprocess.run(
            [os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-shared", "-fPIC", str(src), "-o", str(exe)],
            check=True,
        )
        fn = ctypes.CDLL(str(exe)).section_integrals
    ptr = np.ctypeslib.ndpointer("float64", flags="C_CONTIGUOUS")
    integer = ctypes.c_int
    fn.argtypes = [integer, ptr, integer, ptr, integer, integer, ctypes.c_double, ptr, integer, integer, ptr, integer]
    fn.restype = None
    return fn


def sections(primary, secondary, order, radius=1.2, *, samples=False, mapping=False, turns=False):
    """面ごとの積分。mapping は u,v,面積重み,貫入,主面,相手面,r,s（番号は 0 始まり）。"""
    a, b = (np.ascontiguousarray(x, dtype=float) for x in (primary, secondary))
    if (
        a.shape[1:] != (4, 3)
        or b.shape[1:] not in ((3, 3), (4, 3))
        or order not in (2, 4, 8)
        or not 0 < radius < math.inf
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("接触区間の積分には四角形主面と三角形・四角形の投影先が必要です")
    out = np.zeros((len(a), 8))
    if samples and (mapping or len(a) != 1):
        raise ValueError("求積点の記録は主面一つに限定します")
    cols = 8 if mapping else 4
    locations = np.empty((65536 if mapping else 1024 if samples else 0, cols))
    while True:
        out.fill(0)
        section_kernel()(
            len(a), a, len(b), b, b.shape[1], order, radius, out, len(locations), cols, locations, int(turns)
        )
        count = int(out[:, 3].sum())
        if not (samples or mapping) or count <= len(locations):
            break
        locations = np.empty((count, cols))
    if not np.isfinite(out).all() or np.any(out < 0):
        raise ValueError("接触区間の積分値が不正です")
    if samples or mapping:
        if not np.isfinite(locations[:count]).all():
            raise ValueError("接触区間の座標が不正です")
        return locations[:count]
    return out


@lru_cache
def rule(n: int):
    """単位正方形上の (u,v,重み)。16 は FEBio 4.13 の丸め済み Gauss 点。"""
    if n in LATTICE:
        a = LATTICE[n]
        i = np.arange(n)
        j = (a * i + (a - 1) // 2) % n
        u = (i + 0.5 - n / 2) / math.sqrt(n * n - 1) + 0.5
        return np.c_[u, u[j], np.full(n, 1 / n)]
    if n == 16:
        a, b = 0.339981, 0.861136
        u = (np.array([-b, -a, a, b]) + 1) / 2
        w = np.array([0.347855, 0.652145, 0.652145, 0.347855]) / 2
    else:
        k = math.isqrt(n) // 2
        if k == 0 or k * k * 4 != n:
            raise ValueError(f"未知の積分則 {n}")
        u = (np.arange(k)[:, None] + (1 + np.array([-1, 1]) / math.sqrt(3)) / 2).ravel() / k
        w = np.full(2 * k, 1 / (2 * k))
    return np.c_[np.tile(u, len(u)), np.repeat(u, len(u)), np.outer(w, w).ravel()]


def integrate(primary, secondary, n, radius=1.2, *, profile=False, tolerance=0.0001):
    """面積、めり込みの面積積分、最大めり込み、正の点数を主面ごとに返す。"""
    a, b = (np.ascontiguousarray(p, np.float64) for p in (primary, secondary))
    if a.shape[1:] != (4, 3) or b.shape[1:] not in ((3, 3), (4, 3)) or not (0 < radius < np.inf):
        raise ValueError("主面 quad4、相手面 quad4 または tri3、正の探索半径が必要です")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("非有限の座標")
    if not 0 <= tolerance <= 0.0001:
        raise ValueError("投影先の探索許容幅は 0 から P01 の 0.0001 までです")
    result = np.zeros((len(a), 4))
    points = rule(n)
    if points.shape != (n, 3) or points.dtype != np.float64 or not points.flags.c_contiguous:
        raise ValueError("不正な積分則")
    if profile and len(a) != 1:
        raise ValueError("詳細な点分布の取得は四角形 1 面が対象です")
    output = np.zeros(n) if profile else None
    kernel().integrate(
        len(a), a, len(b), b, b.shape[1], n, points, radius, tolerance, result, output.ctypes.data if profile else None
    )
    return (result[0], output) if profile else result


def stiffness(q, n, ratio, volume, tensor):
    """参照状態の E A/V に XML の倍率を掛ける。ratio は E × 倍率。"""
    a, b, c, d = q.transpose(1, 0, 2)
    t = a - b + c - d
    area = sum(np.linalg.norm(np.cross(b - a + v * t, d - a + u * t), axis=1) * w for u, v, w in rule(n))
    eps = ratio * area / volume
    if not tensor:
        m = np.cross(b - a + c - d, d - a + c - b)
        normal = m / np.linalg.norm(m, axis=1)[:, None]
        # 旧版は 6×6 コンプライアンスのせん断項を四度数える。基質の ν は 0.30。
        eps /= 1 + 6 * 1.3 * np.sum(normal**2 * np.roll(normal, 1, axis=1) ** 2, axis=1)
    return eps


class Frozen:
    def __init__(self, job, *, allow_reverse=False, allow_paired=False):
        meta = json.loads((job / "case.json").read_text())
        c = PipCase(**meta["case"])
        if c.paired_contact and not allow_paired:
            raise ValueError("両面の区間積分は check-pip-paired.py で照合してください")
        if not c.layers or (c.reverse and not (allow_reverse and c.volar)):
            raise ValueError("HEX8 の通常向きまたは許可した掌側の逆向きの接触が対象です")
        jobs.verify_registration(job, meta)
        self.d = d = make_pip(c)
        self.info = info = json.loads((job / "worker.json").read_text())
        path = job / "input/model.feb"
        raw = job / "raw"
        if info["returncode"] or info["linear_solver"] != "pardiso":
            raise ValueError(f"{job} は未完了です")
        if d.xml() != path.read_bytes() or worker.digest(path) != meta["input_sha256"]:
            raise ValueError("モデルと保存入力の不一致")
        for item in ("solve.log", "solve.xplt", "console.txt"):
            if worker.digest(raw / item) != info["files"][item]:
                raise ValueError(f"{item} のハッシュ不一致")
        verify_rules(d, (raw / "solve.log").read_text(errors="replace"))
        file = raw / "solve.xplt"
        d.set_steps(*xplt.state_times(file, c.times))
        self.f = xplt.read(file, d.times, deck=d)
        self.x = np.concatenate([part[0] for part in d.pieces.values()])
        vol = {k: reference_volume(Solid(s.reference[None], None)) for k, s in d.sheets.items()}
        parts = ("fds_radial", "fds_ulnar")
        parent = (
            {
                "fds_radial_fdp": vol["fds_radial"][0].ravel(),
                "fds_ulnar_fdp": vol["fds_ulnar"][0].ravel(),
                "fdp_a3": vol["a3"][-1].ravel(),
                "fds_p2": np.concatenate([vol[k][-1, :, :-1].ravel() for k in parts]),
            }
            if c.volar
            else {}
        )
        if not c.volar:
            vols = np.concatenate([vol[k][0].ravel() for k in d.sheets])
            modulus = np.concatenate(
                [np.full(vol[k][0].size, float(d.mat.find(f"material[@name='{k}']/solid/E").text)) for k in d.sheets]
            )
            parent = {key: vols for key in d.contacts}
        self.par = {}
        for i, (key, ((a, _), (b, _))) in enumerate(d.contacts.items()):
            a = a.reshape(-1, 4) - 1
            b = b.reshape(-1, b.shape[-1]) - 1
            e = (12 * c.sheath_scale if key == "fdp_a3" else 6) if c.volar else modulus
            scale = float(d.contact[i].findtext("penalty"))
            if d.contact[i].findtext("auto_penalty") == "0":
                eps = np.full(len(a), scale)
            else:
                eps = stiffness(self.x[a], c.contact_points, e * scale, parent[key], c.tensor_penalty)
            self.par[key] = i, a, b, eps, float(d.contact[i].findtext("search_radius"))

    def calc(self, key, frame, n):
        i, a, b, eps, radius = self.par[key]
        if not n:
            return np.column_stack(
                [
                    self.f["fs " + s, 2 * i + 1][frame, :, 0].astype(float)
                    for s in ("contact area", "normal load", "peak overlap")
                ]
                + [np.full(len(a), np.nan)]
            )
        x = self.x + self.f["displacement", 0][frame]
        res = integrate(x[a], x[b], n, radius)
        res[:, 1] *= eps
        return res

    def section(self, key, frame, order):
        x = self.x + self.f["displacement", 0][frame]
        _, a, b, eps, radius = self.par[key]
        values = sections(x[a], x[b], order, radius)
        values[:, 1] *= eps
        return values

    def frames(self, steps):
        d = self.d
        ix = d.base_indices[d.case.preload :]
        angles = d.case.angles[d.case.preload :]
        top = angles.argmax()
        by_name = {
            ("f" if j <= top else "e") + f"{angle:g}": i for j, (angle, i) in enumerate(zip(angles, ix, strict=True))
        }
        if len(by_name) != len(ix):
            raise ValueError("指定角度の重複")
        return [(k, by_name[k]) for k in steps or by_name]

    def profile(self, key, frame, face_id, n):
        """1 始まりの主面番号から点別の法線圧を再構成。面積は変形後の面積。"""
        _, a, b, eps, radius = self.par[key]
        if not 1 <= face_id <= len(a):
            raise ValueError("主面の番号が範囲外です")
        x = self.x + self.f["displacement", 0][frame]
        j = face_id - 1
        agg, gaps = integrate(x[a[[j]]], x[b], n, radius, profile=True)
        agg[1] *= eps[j]
        return agg, gaps * eps[j]


def summary(arr, ref):
    p = percentile95(arr[:, 1][None], arr[:, 0][None])[0]
    row = dict(
        area_mm2=arr[:, 0].sum(),
        normal_N=arr[:, 1].sum(),
        gap_mm=arr[:, 2].max(),
        area_l1_mm2=abs(arr[:, 0] - ref[:, 0]).sum(),
        normal_l1_N=abs(arr[:, 1] - ref[:, 1]).sum(),
        p95_MPa=None,
        face_id=None,
        face_area_mm2=None,
        face_normal_N=None,
        face_gap_mm=None,
        face_points=None,
    )
    if np.isfinite(p):
        stress = arr[:, 1] / np.where(arr[:, 0] > 0, arr[:, 0], np.nan)
        j = np.nanargmin(abs(stress - p))
        row.update(
            p95_MPa=p,
            face_id=int(j + 1),
            face_area_mm2=arr[j, 0],
            face_normal_N=arr[j, 1],
            face_gap_mm=arr[j, 2],
            face_points=int(arr[j, 3]) if np.isfinite(arr[j, 3]) else None,
        )
    return row


def rows(model, rules, steps, pairs):
    if model.d.case.section_order:
        raise ValueError("接触区間ごとに積分した試行の再構成には --sections を使います")
    native = model.d.case.contact_points
    ns = list(dict.fromkeys(native if n == "native" else int(n) for n in rules))
    for name, i in model.frames(steps):
        for key in pairs or model.par:
            ref = model.calc(key, i, 0)
            for n in ns:
                yield dict(
                    id=model.d.case.key,
                    xplt_sha256=model.info["files"]["solve.xplt"],
                    contact=key,
                    step=i,
                    phase="flexion" if name[0] == "f" else "extension",
                    angle_deg=float(name[1:]),
                    solver_points=native,
                    points=n,
                    **summary(model.calc(key, i, n), ref),
                )


def section_rows(model, steps, pairs):
    """同じ接触則を XPLT の単精度変位から再計算。独立な固定点積分とは区別。"""
    c = model.d.case
    for name, i in model.frames(steps):
        for key in pairs or model.par:
            ref = model.calc(key, i, 0)
            for order in (0, 2, 4, 8):
                calc = model.section(key, i, order) if order else ref
                yield dict(
                    id=c.key,
                    xplt_sha256=model.info["files"]["solve.xplt"],
                    contact=key,
                    step=i,
                    phase="flexion" if name[0] == "f" else "extension",
                    angle_deg=float(name[1:]),
                    solver_points=None if c.section_order else c.contact_points,
                    solver_order=c.section_order,
                    order=order,
                    active_points=calc[:, 3].sum() if order else None,
                    **summary(calc, ref),
                )


def split_quads(q, nv, nu):
    """変形した双一次要素を正確に細分。節点順は元と同じ向きに保つ。"""
    if q.shape[1:] != (4, 3) or min(nv, nu) < 1:
        raise ValueError("正の分割数と四角形が必要です")
    a, b, c, d = q.transpose(1, 0, 2)[:, :, None, None]
    u = np.linspace(0, 1, nu + 1)[None, None, :, None]
    v = np.linspace(0, 1, nv + 1)[None, :, None, None]
    points = a + (b - a) * u + (d - a) * v + (a + c - b - d) * u * v
    return np.stack([points[:, :-1, :-1], points[:, :-1, 1:], points[:, 1:, 1:], points[:, 1:, :-1]], axis=3).reshape(
        -1, 4, 3
    )


def envelope(model, steps, pairs, accuracy):
    """未指定なら立上げや自動分割を含む全保存点。探索幅は接触計算の設定を使う。"""
    d = model.d
    ix = [i for _, i in model.frames(steps)] if steps else range(len(d.times))
    yield from measure_gaps(d, model.f, model.info["files"]["solve.xplt"], indices=ix, pairs=pairs, accuracy=accuracy)


def binned(samples, count):
    """4×4 個の積分結果を同じ元面の 1×1, 2×2, 4×4 の区画ごとに積算。"""
    if count not in (1, 2, 4) or len(samples) % 16:
        raise ValueError("4 × 4 の面積と荷重を指定してください")
    return samples[:, :2].reshape(-1, count, 4 // count, count, 4 // count, 2).sum((2, 4)).reshape(-1, 2)


def subdivision(model, steps, pairs):
    """全く同じ積分点群で面圧の平均範囲を変えた影響と、投影先の面数の影響を分離する。"""
    if model.d.case.section_order or not model.d.case.volar:
        raise ValueError("投影先の幅分割は、固定積分則の掌側立体だけが対象です")
    native = model.d.case.contact_points
    for label, i in model.frames(steps):
        x = model.x + model.f["displacement", 0][i]
        for key in pairs or ("fds_radial_fdp", "fds_ulnar_fdp", "fdp_a3"):
            _, a, b, eps, radius = model.par[key]
            # 主面の 64 × 64 点は共通。各積分点の係数も元の面のまま。
            child = integrate(split_quads(x[a], 4, 4), x[b], 256, radius)
            child[:, 1] *= np.repeat(eps, 16)
            total = binned(child, 1)
            direct = model.calc(key, i, 4096)
            ref = model.calc(key, i, native)
            exact = integrate(x[a], x[b], native, radius, tolerance=1e-12)
            exact[:, 1] *= eps
            for count in (1, 2, 4):
                group = binned(child, count)
                if not np.allclose(group.sum(0), total.sum(0), rtol=1e-12, atol=1e-12):
                    raise ValueError("面の対応付けで面積または法線荷重が変化しました")
                # 逆に主面の積分点は固定し、FDP の投影先の幅分割だけを変更する。
                facets = split_quads(x[b], count, 1)
                target = integrate(x[a], facets, native, radius)
                target[:, 1] *= eps
                sharp = integrate(x[a], facets, native, radius, tolerance=1e-12)
                sharp[:, 1] *= eps
                yield dict(
                    id=model.d.case.key,
                    xplt_sha256=model.info["files"]["solve.xplt"],
                    contact=key,
                    phase="flexion" if label[0] == "f" else "extension",
                    angle_deg=float(label[1:]),
                    factor=count,
                    common_points=4096,
                    area_mm2=total[:, 0].sum(),
                    normal_N=total[:, 1].sum(),
                    binned_p95_MPa=percentile95(group[:, 1][None], group[:, 0][None])[0],
                    direct_area_L1_mm2=abs(direct[:, 0] - total[:, 0]).sum(),
                    direct_normal_L1_N=abs(direct[:, 1] - total[:, 1]).sum(),
                    solver_points=native,
                    target_p95_MPa=percentile95(target[:, 1][None], target[:, 0][None])[0],
                    target_area_L1_mm2=abs(ref[:, 0] - target[:, 0]).sum(),
                    target_normal_L1_N=abs(ref[:, 1] - target[:, 1]).sum(),
                    sharp_p95_MPa=percentile95(sharp[:, 1][None], sharp[:, 0][None])[0],
                    sharp_area_L1_mm2=abs(exact[:, 0] - sharp[:, 0]).sum(),
                    sharp_normal_L1_N=abs(exact[:, 1] - sharp[:, 1]).sum(),
                )


def margins(model, steps, pairs, densities):
    """P95 の上下で順位面が入れ替わるまでの累積面積。密な固定点と区間積分を同じ形に適用。"""
    if not steps or not pairs:
        raise ValueError("順位面の精査には --steps と --pairs を指定してください")
    for label, frame in model.frames(steps):
        for key in pairs:
            for method, n in [("solver", 0), ("section", 4), ("section", 8), *(("fixed", k) for k in densities)]:
                values = model.section(key, frame, n) if method == "section" else model.calc(key, frame, n)
                data = pressure_interval(*values[:, :2].T)
                if data is None:
                    raise ValueError(f"{key} の {label}、{method} {n} に接触域がありません")
                yield dict(
                    id=model.d.case.key,
                    xplt_sha256=model.info["files"]["solve.xplt"],
                    contact=key,
                    phase="flexion" if label[0] == "f" else "extension",
                    angle_deg=model.d.angles[frame],
                    method=method,
                    points=n if method == "fixed" else None,
                    order=n if method == "section" else None,
                    **data,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=lambda x: x.split(","))
    parser.add_argument("--pairs", type=lambda x: x.split(","))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rules", type=lambda x: x.split(","), default="0,native,89,625,4096")
    mode.add_argument("--subdivision", action="store_true", help="固定配置・同一積分点での面の分割対照")
    mode.add_argument("--sections", action="store_true", help="接触区間で 2・4・8 点ずつ再積分")
    mode.add_argument("--envelope", action="store_true", help="主面法線方向の最大貫入の上限と下限")
    mode.add_argument("--margins", type=lambda x: list(map(int, x.split(","))), help="P95 の順位面を精査する固定点数")
    parser.add_argument("--accuracy", type=float, default=ACCURACY_MM, help="最大貫入の上下限の目標幅（mm）")
    args = parser.parse_args()
    with args.out.open("x", newline="") as f:
        writer = None
        for job in args.job:
            model = Frozen(job)
            if args.envelope:
                stream = envelope(model, args.steps, args.pairs, args.accuracy)
            elif args.subdivision:
                stream = subdivision(model, args.steps, args.pairs)
            elif args.sections:
                stream = section_rows(model, args.steps, args.pairs)
            elif args.margins:
                stream = margins(model, args.steps, args.pairs, args.margins)
            else:
                stream = rows(model, args.rules, args.steps, args.pairs)
            for row in stream:
                if writer is None:
                    writer = csv.DictWriter(f, list(row))
                    writer.writeheader()
                writer.writerow(row)
            f.flush()
            print("再積分を終了", job.name, flush=True)


if __name__ == "__main__":
    main()
