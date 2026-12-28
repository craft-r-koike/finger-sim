"""PIP 立体の領域平均ひずみと、共通の区画で接触荷重・面積の分布を検算する。

P02 の判定から独立した追加集計。材料座標の x = ±3 mm で体積を切り分け、
接触面は粗分割と同じ区画へ戻し、総和をとる前後で差を測る。
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from fingersim.fem import worker, xplt
from fingersim.fem.pip.model import make_pip
from fingersim.fem.pip.study import plan

# 幅・厚さの組ごとに、長手方向の始点と終点を並べる。
CORNERS = np.array([[x, y, z] for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)])
TENDONS = ("fds_radial", "fds_ulnar", "fdp")
NAMES = ("volar", "volar_medium", "volar_fine")
DEPTHS = ("volar", "volar_four", "volar_eight")


def integration_lines(ref, order, limits):
    """各横断積分点で材料線を x の範囲で切り、長手方向の体積積分の結果を返す。"""
    lower, upper = limits
    if not lower < upper:
        raise ValueError("領域の幅が正ではありません")
    c, d, e = CORNERS.T
    pts, wts = np.polynomial.legendre.leggauss(order)
    for y, wy in zip(pts, wts, strict=True):
        for z, wz in zip(pts, wts, strict=True):
            # 六面体の三重線形写像で幅・厚さの自然座標を固定すると、x は長手座標の一次関数。
            basis = (1 + y * d) * (1 + z * e) / 8
            origin = ref[:, :, 0] @ basis
            slope = ref[:, :, 0] @ (c * basis)
            if not np.all(slope > 0):
                raise ValueError("材料線の長手方向の x 成分が正ではありません")
            lo = np.clip((lower - origin) / slope, -1.0, 1.0)
            hi = np.clip((upper - origin) / slope, -1.0, 1.0)
            dx = np.einsum("eai,a->ei", ref, c * basis)
            volume = np.zeros(len(ref))
            # 長手方向に det J は高々二次で、材料線の接ベクトルは一定。二点積分で足りる。
            for sign in (-1, 1):
                point = 0.5 * (lo + hi) + sign * (hi - lo) / (2 * np.sqrt(3.0))
                phi = (1 + point[:, None] * c[None, :]) / 8
                dy = np.einsum("eai,ea->ei", ref, phi * d * (1 + z * e))
                dz = np.einsum("eai,ea->ei", ref, phi * e * (1 + y * d))
                det = np.einsum("ei,ei->e", dx, np.cross(dy, dz))
                if not np.all(det > 0):
                    raise ValueError("参照六面体が退化または反転しています")
                volume += 0.5 * (hi - lo) * det * wy * wz
            yield 2 * basis[::2], volume


def strain(edges, weight):
    # 局所的な材料線の工学ひずみ。荷重前が先頭。
    line = np.einsum("teij,i->tej", edges, weight)
    length = np.sqrt(np.einsum("tej,tej->te", line, line))
    if not np.all(length > 0):
        raise ValueError("材料線が縮退しています")
    return length / length[0] - 1


def integrate(ref, edges, order, limits):
    weights = np.zeros(len(ref))
    value = np.zeros(len(edges))
    for shape, dv in integration_lines(ref, order, limits):
        weights += dv
        value += np.einsum("te,e->t", strain(edges, shape), dv)
    if not weights.sum() > 0:
        raise ValueError("評価する体積がありません")
    return weights, value / weights.sum()


def compare_window(grid, limits=(-3.0, 3.0), orders=(4, 8, 16)):
    """時刻、層、幅、長手、xyz の順に配置した節点。原法・部分体積・材料線積分を比較。"""
    if not limits[0] < limits[1]:
        raise ValueError("領域の幅が正ではありません")
    if not orders:
        raise ValueError("積分次数を指定してください")
    nt, nz, ny, nx, _ = grid.shape
    if nz != 3:
        raise ValueError("2 層立体専用です")
    ids = np.arange(nz * ny * nx).reshape(nz, ny, nx)
    idx = np.stack(
        [ids[z : z + nz - 1, y : y + ny - 1, x : x + nx - 1] for x, y, z in (CORNERS + 1) // 2], axis=-1
    ).reshape(-1, 8)
    nodes = grid.reshape(nt, -1, 3)
    ref = nodes[0, idx]
    # 元の照合に合わせ、厚さ中央の要素中心位置で各層に同じ印を付ける。
    x = ref.reshape(2, -1, 8, 3)[0, :, 4:, 0].mean(1)
    mask = np.tile((limits[0] <= x) & (x <= limits[1]), 2)
    touches = (ref[:, :, 0].min(1) < limits[1]) & (ref[:, :, 0].max(1) > limits[0])
    if not np.any(mask) or np.any(mask & ~touches):
        raise ValueError("要素中心による領域が空または不正です")
    ref, idx = ref[touches], idx[touches]
    full = sum(v for _, v in integration_lines(ref, 2, (-np.inf, np.inf)))
    center = full * mask[touches]
    edges = nodes[:, idx[:, 1::2]] - nodes[:, idx[:, ::2]]
    mean = strain(edges, np.full(4, 0.25))
    result = {"center_strain": np.einsum("te,e->t", mean, center) / center.sum()}
    for n in orders:
        cut, field = integrate(ref, edges, n, limits)
        if np.any(cut > full + 1e-10) or np.any(cut < 0):
            raise ValueError("部分体積が要素の体積の範囲外です")
        result[f"cut_strain_{n}"] = np.einsum("te,e->t", mean, cut) / cut.sum()
        result[f"integrated_strain_{n}"] = field
    return center.sum(), cut.sum(), result


def read_case(root, name, c):
    job = root / c.key
    deck = make_pip(c)
    p = job / "raw/solve.xplt"
    record = json.loads((job / "worker.json").read_bytes())
    checks = json.loads((job / "results/checks.json").read_bytes())
    if record["returncode"] or not checks or not all(v["ok"] for v in checks.values()):
        raise ValueError(f"{name} の単独検査に問題があります")
    if (job / "input/model.feb").read_bytes() != deck.xml() or record["files"][p.name] != worker.digest(p):
        raise ValueError(f"{name} の入力・一次出力が一致しません")
    t, indices = xplt.state_times(p, c.times)
    fields = xplt.read(p, t, deck=deck)
    with (job / "results/series.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    frames = indices[c.preload :]
    if len(rows) != len(t) or not np.array_equal([float(rows[i]["angle_deg"]) for i in frames], c.angles[c.preload :]):
        raise ValueError(f"{name} の保存角度が一致しません")
    return deck, fields, frames, rows


def strains(name, deck, fields, frames, rows):
    for tissue in TENDONS:
        part = deck.sheets[tissue]
        x = part.reference + fields["displacement", 0][np.r_[0, frames][:, None, None, None], part.nodes - 1]
        whole, cut, series = compare_window(x)
        baseline = np.array([float(rows[i][tissue + "_fiber_strain"]) for i in frames])
        if not np.allclose(series["center_strain"][1:], baseline, atol=1e-10, rtol=0):
            raise ValueError(f"{name} の {tissue} の基準値が一致しません")
        for j, i in enumerate(frames, 1):
            yield dict(
                name=name,
                tissue=tissue,
                angle_deg=float(rows[i]["angle_deg"]),
                phase="extension" if int(rows[i]["phase"]) == 2 else "flexion",
                center_volume_mm3=whole,
                cut_volume_mm3=cut,
                **{key: value[j] for key, value in series.items()},
            )


def aggregate(field, shape, factor):
    """各主面の積分値を、幅と長手で factor 枚ずつ足す。平均圧力は足さない。"""
    m, n = shape
    if m % factor or n % factor or field.shape != (len(field), m * n):
        raise ValueError("主面の並びが粗分割に対応しません")
    return field.reshape(len(field), m // factor, factor, n // factor, factor).sum((2, 4))


def contact_patches(name, deck, fields, frames, rows):
    samples = {}
    for j, (pair, (primary, _)) in enumerate(deck.contacts.items()):
        if pair == "fds_p2":
            continue
        tissue = "a3" if pair == "fdp_a3" else pair.removesuffix("_fdp")
        sheet = deck.sheets[tissue]
        lower = tissue != "a3"
        k = 2**deck.case.level * (1 if lower else deck.case.a3_refinement)
        if not np.array_equal(primary[0], sheet.surface(bottom=lower)):
            raise ValueError(f"{name} の {pair} の主面が不一致です")
        ref = sheet.reference[:, ::k, ::k]
        patches = dict(top=ref[-1].copy(), face=ref[0 if lower else -1].copy())
        for var, col in (("normal load", "normal_N"), ("contact area", "area_mm2")):
            raw = fields["fs " + var, 2 * j + 1][frames, :, 0].astype(float)
            patches[col] = aggregate(raw, primary[0].shape[:2], k)
            total = np.array([float(rows[i][pair + "_" + col]) for i in frames])
            if not np.allclose(patches[col].sum((1, 2)), total, atol=1e-11, rtol=0):
                raise ValueError(f"{name} の {pair} の {col} が時系列と一致しません")
        samples[pair] = patches
    return samples


def patch_difference(a, b):
    """面ごとに差を取ってから絶対値を足す。分布が動くと、全体の総和が等しくても正。"""
    if not np.array_equal(a["top"], b["top"]):
        raise ValueError("材料区画の境界を決める上面節点の対応が不一致です")
    result = {}
    for key in ("normal_N", "area_mm2"):
        left, right = a[key], b[key]
        if left.shape != right.shape:
            raise ValueError("対応する区画または姿勢の数が異なります")
        result["first_" + key] = left.sum((1, 2))
        result["second_" + key] = right.sum((1, 2))
        result["sum_abs_diff_" + key] = abs(left - right).sum((1, 2))
    return float(np.linalg.norm(a["face"] - b["face"], axis=-1).max()), result


def contact_rows(groups, cases):
    for left, right in (NAMES[:2], NAMES[1:], DEPTHS[:2], DEPTHS[1:]):
        a, b = cases[left], cases[right]
        angles = a.angles[a.preload :]
        if not np.array_equal(angles, b.angles[b.preload :]):
            raise ValueError("角度列が一致しません")
        for pair, group in groups[left].items():
            distance, values = patch_difference(group, groups[right][pair])
            for i, angle in enumerate(angles):
                yield dict(
                    first=left,
                    second=right,
                    contact=pair,
                    phase="extension" if i > angles.argmax() else "flexion",
                    angle_deg=angle,
                    max_corner_shift_mm=distance,
                    **{key: col[i] for key, col in values.items()},
                )


def save(path, rows):
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(path, len(rows), "samples")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("batch", type=Path)
    cli.add_argument("--out", type=Path, help="領域平均ひずみの CSV")
    cli.add_argument("--contact-out", type=Path, help="区画ごとの接触荷重・面積の差の CSV")
    args = cli.parse_args()
    targets = [p.resolve() for p in (args.out, args.contact_out) if p]
    if not targets or len(set(targets)) != len(targets) or any(p.exists() for p in targets):
        cli.error("出力は新規ファイルを一つ以上、重複なしで指定してください")
    cases = plan("full")
    samples, groups = [], {}
    for name in NAMES + (DEPTHS[1:] if args.contact_out else ()):
        trial = read_case(args.batch, name, cases[name])
        if args.out and name in NAMES:
            samples.extend(strains(name, *trial))
        if args.contact_out:
            groups[name] = contact_patches(name, *trial)
        del trial
    contacts = list(contact_rows(groups, cases)) if groups else []
    if args.out:
        save(args.out, samples)
    if args.contact_out:
        save(args.contact_out, contacts)


if __name__ == "__main__":
    main()
