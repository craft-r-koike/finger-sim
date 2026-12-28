"""同じ切断面を持つ支持層の圧縮分布を検査。固定変位と再平衡のエネルギー差を分ける。"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from fingersim.fem import worker
from fingersim.fem.pip import bond_stress, junction


def partition(values, weight, fractions):
    """小さい値を示す積分点から基準体積をちょうど指定割合だけ取り、平均を求める。"""
    x, w = np.asarray(values), np.asarray(weight)
    if (
        x.size == 0
        or x.shape != w.shape
        or not np.isfinite(x).all()
        or not np.isfinite(w).all()
        or w.min() <= 0
        or not all(0 < f <= 1 for f in fractions)
    ):
        raise ValueError("体積、標本、割合の範囲を確認してください")
    idx = np.argsort(x, axis=None)
    x, w = x.ravel()[idx], w.ravel()[idx]
    V = np.cumsum(w)
    return np.interp(V[-1] * np.asarray(fractions), np.r_[0.0, V], np.r_[0.0, np.cumsum(w * x)]) / (
        V[-1] * np.asarray(fractions)
    )


def energy_at(J, first, modulus, power, distortion=0.0):
    """支持層 ν=0.3。C++ 残差に使った W を I1 と J から別に復元する。"""
    if power not in junction.COMPRESSION or np.min(J) <= 0:
        raise ValueError("指数・体積比を確認してください")
    z = np.log(J)
    u = z * z / 2
    if power:
        idx = z < 0
        t = -power * z[idx]
        u[idx] = (np.expm1(t) - t) / power**2
    if distortion not in junction.DISTORTION:
        raise ValueError("等容特性の係数が不正です")
    extra = distortion * (first / np.cbrt(J) ** 2 - 3) ** 2 / 4 if distortion else 0
    return (modulus / 2.6) * ((first - 3) / 2 - z + extra) + modulus * (0.30 / (1.3 * 0.4)) * u


def profile(x, g, modulus, factor="compression"):
    delta = x[g.cells] - g.reference
    F = np.eye(3) + (delta - delta[:, :1]).transpose(0, 2, 1)[:, None] @ g.grad
    J = np.linalg.det(F)
    first = np.einsum("...ij,...ij->...", F, F)
    w = g.volume
    W = energy_at(J, first, modulus, g.compression, g.distortion)
    dW = w * W
    E = dW.sum()
    if E <= 0 or W.min() < -1e-10 or not np.isfinite(W).all():
        raise ValueError("荷重時の蓄積エネルギーが不正です")
    lower = partition(J, w, [0.001, 0.01, 0.05, 0.10, 1.0])
    summary = dict(
        reference_mm3=w.sum(),
        mean_J=lower[-1],
        min_J=J.min(),
        mean_worst_0p1pct_J=lower[0],
        mean_worst_1pct_J=lower[1],
        mean_worst_5pct_J=lower[2],
        mean_worst_10pct_J=lower[3],
        volume_below_0p5_mm3=w[J < 0.5].sum(),
        fraction_below_0p5=w[J < 0.5].sum() / w.sum(),
        energy_below_0p5_fraction=dW[J < 0.5].sum() / E,
        effective_volume_mm3=E**2 / (W * dW).sum(),
        energy_N_mm=E,
        peak_W_MPa=W.max(),
    )
    if factor == "compression":
        energies = {p: (energy_at(J, first, modulus, p, g.distortion) * w).sum() for p in junction.COMPRESSION}
    elif factor == "distortion":
        energies = {p: (energy_at(J, first, modulus, g.compression, p) * w).sum() for p in junction.DISTORTION}
    else:
        raise ValueError("構成則の指定が不正です")
    return summary, energies


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def choose(folder, verified, *, identify_rejected=False):
    data = json.loads((folder / "source.json").read_text())
    for k in ("positions.npy", "fields.npz", "responses.csv"):
        if worker.digest(folder / k) != data["hashes"][k]:
            raise ValueError(f"再検査後に {k} が変化しました")
    uid = data["hashes"]["responses.csv"]
    if uid not in verified:
        raise ValueError("元の試験の照合が必要です")
    chk = verified[uid]
    tested = (
        "parent_fields",
        "layers",
        "support",
        "width",
        "length",
        "interior",
        "order",
        "profile",
        "grade",
        "rule",
        "p2_order",
        "penalty",
        "recess",
        "full_cycle",
        "compression",
        "distortion",
        "wall_layers",
    )
    if data.get("matrix_depth") or data.get("fiber_depth"):
        raise ValueError("圧縮の比較には遷移域を加えない等方性支持層を指定してください")
    info = {k: data.get(k, 0 if k == "wall_layers" else 0.0) for k in tested}
    if (
        any(str(info[k]) != chk.get(k, "0" if k == "wall_layers" else "0.0") for k in tested)
        or chk["positions_sha256"] != data["hashes"]["positions.npy"]
        or chk["accepted"] != str(not data["violations"])
    ):
        raise ValueError("試験条件と照合済みの記録に差があります")
    # 反転や接触条件の違反を含む試験はエネルギーの比較に使わない。
    if data["violations"] and not identify_rejected:
        print("棄却済み", folder, data["violations"])
        return None
    rows = table(folder / "responses.csv")
    ids = [i for i, r in enumerate(rows) if r["phase"] == "flexion" and float(r["angle_deg"]) == 90]
    if len(ids) != 1:
        raise ValueError("90° を一意に特定できません")
    i = ids[0]
    x = np.load(folder / "positions.npy", mmap_mode="r", allow_pickle=False)
    if len(x) != len(rows) or int(rows[i]["step"]) != data["indices"][i]:
        raise ValueError("指定姿勢が一致しません")
    return info, i, x[i], rows[i], uid


def compare(inputs, verified, parent, factor="compression"):
    groups = {}
    for folder in inputs:
        selected = choose(folder, verified)
        if selected is None:
            continue
        info, _, x, row, uid = selected
        power = info[factor]
        key = tuple((k, v) for k, v in info.items() if k != factor)
        group = groups.setdefault(key, {})
        if power in group:
            raise ValueError("同一条件の重複です")
        if info["parent_fields"] != worker.digest(parent / "fields.npz"):
            raise ValueError("親の指定が異なります")
        group[power] = (folder, x, row, uid)
    if not groups:
        raise ValueError("比較可能な組がありません")
    material = json.loads((parent / "source.json").read_text())
    E = float(material["case"]["modulus"])
    all_rows = []
    effects = []
    for ident, group in sorted(groups.items()):
        info = dict(ident)
        results = {}
        for power, (folder, x, row, uid) in sorted(group.items()):
            with np.load(folder / "fields.npz", allow_pickle=False) as data:
                X, grid, mount = (data[k] for k in ("reference", "grid", "mount"))
            if not results:
                X0, ids0, base0 = X, grid, mount
                cut = x[grid[:, :, 0]]
                bone = x[mount[0]]
            if not all(
                np.array_equal(a, b)
                for a, b in ((X0, X), (ids0, grid), (base0, mount), (cut, x[grid[:, :, 0]]), (bone, x[mount[0]]))
            ):
                raise ValueError("基準配置・端面運動・支持底面が一致しません")
            g = junction.Geometry(
                X,
                bond_stress.elements(mount).reshape(-1, 8),
                mount,
                rule=info["rule"],
                grade=info["grade"],
                compression=power if factor == "compression" else info["compression"],
                distortion=power if factor == "distortion" else info["distortion"],
            )
            data, energies = profile(x, g, E * g.profile(info["profile"]), factor)
            for k in ("mean_J", "min_J", "energy_N_mm"):
                if not np.isclose(float(row["support_" + k]), data[k], atol=1e-11, rtol=1e-9):
                    raise ValueError("支持層の体積比またはエネルギーの再積分に差があります")
            carry = (
                "support_max_shear_MPa",
                "bond_min_lower_J",
                "rim_max_shear_MPa",
                "trace_rms_MPa",
                "site_force_x_N",
                "site_force_z_N",
                "p2_load_N",
                "p2_p95_MPa",
                "p2_area_mm2",
            )
            entry = dict(**info, **{factor: power}, responses_sha256=uid, **{k: row.get(k) for k in carry}, **data)
            all_rows.append(entry)
            results[power] = (entry, energies)
            del g
        for a, b in itertools.combinations(results, 2):
            (left, low), (right, high) = results[a], results[b]
            # 前後どちらで運動を固定するかに依存するため、各順序も残す。
            da = low[b] - low[a]
            db = high[b] - high[a]
            ua = high[a] - low[a]
            ub = high[b] - low[b]
            de = right["energy_N_mm"] - left["energy_N_mm"]
            if not np.allclose([da + ub, db + ua], de, atol=1e-12, rtol=1e-10):
                raise ValueError("エネルギー差と内訳が一致しません")
            effects.append(
                dict(
                    **info,
                    factor=factor,
                    before=a,
                    after=b,
                    delta_N_mm=de,
                    material_before_N_mm=da,
                    material_after_N_mm=db,
                    motion_before_N_mm=ua,
                    motion_after_N_mm=ub,
                    material_N_mm=(da + db) / 2,
                    motion_N_mm=(ua + ub) / 2,
                )
            )
    if not effects:
        raise ValueError("指定された構成則の項だけを変えた組がありません")
    return all_rows, effects


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--verified", nargs="+", type=Path, required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--factor", choices=("compression", "distortion"), default="compression")
    a = p.parse_args()
    verified = {r["responses_sha256"]: r for f in a.verified for r in table(f / "bond-trials.csv")}
    rows, effects = compare(a.inputs, verified, a.parent, a.factor)
    a.out.mkdir(parents=True, exist_ok=False)
    for name, items in (("compression", rows), ("compression-energy", effects)):
        with (a.out / (name + ".csv")).open("x", newline="") as f:
            out = csv.DictWriter(f, list(items[0]), lineterminator="\n")
            out.writeheader()
            out.writerows(items)
        print(name, len(items))


if __name__ == "__main__":
    main()
