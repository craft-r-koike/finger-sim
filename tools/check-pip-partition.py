"""連成解の変形と積分値を固定し、面圧を集計する区画だけを入れ替える。"""

from __future__ import annotations

import argparse
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem.pip import edge_spacing
from fingersim.fem.pip.comparison import curve
from fingersim.fem.pip.pressure import pressure_interval

cp = runpy.run_path(str(Path(__file__).with_name("check-pip-coupled-pressure.py")))
quad = cp["pulley"]["quad"]
audit = cp["audit"]
same = cp["same"]


def mesh_order(values, shape, sub, reverse):
    """親面、局所 v、局所 u の順から、組織全体の幅行、長手列の順へ戻す。"""
    ny, nx = shape
    nv, nu = sub
    z = values.reshape(ny, nx, nv, nu, *values.shape[1:])
    if reverse:  # 裏面では頂点の並びが d,c,b,a となり v だけ逆。
        z = z[:, :, ::-1]
    return z.swapaxes(1, 2).reshape(ny * nv, nx * nu, *values.shape[1:])


def bins(field, shape):
    """同一の積分から面積・法線荷重を加算。圧力、面の総面積や離隔領域は加算しない。"""
    ny, nx = shape
    if min(shape) < 1 or field.shape[0] % ny or field.shape[1] % nx or field.shape[2:] != (2,):
        raise ValueError("区画を入れ子にできません")
    z = field.reshape(ny, field.shape[0] // ny, nx, field.shape[1] // nx, 2)
    grouped = z.sum(axis=(1, 3)).reshape(-1, 2)
    same(grouped.sum(axis=0), field.sum(axis=(0, 1)), "全区画の面積と荷重")
    return grouped


def steps(n):
    if n <= 0 or n & (n - 1):
        raise ValueError("2 のべき乗の倍率が必要です")
    return [1 << i for i in range(n.bit_length())]


def shape_at(shape, dim, ratio):
    s = list(shape)
    if s[dim] % ratio:
        raise ValueError("区画の分割数が不正です")
    s[dim] //= ratio
    return tuple(s)


def stripe_counts(ny, n, top, bones):
    """三次分割の各主面に入る等幅の小区画数。骨側は橈・尺の二組。"""
    arms = 2 if bones else 1
    if top % n**3 or ny % (arms * n):
        raise ValueError("共通区画には幅倍率の三乗の倍数が必要です")
    knots = edge_spacing.knots(ny // (arms * n), n) * top
    counts = np.diff(knots).astype(int)
    if not np.array_equal(np.diff(knots), counts) or np.any(counts < 1):
        raise ValueError("元の主面の縁と区画が一致しません")
    return np.tile(counts, arms)


def dyadic_counts(ny, n, top, key):
    """元の両枝と同じ幅座標で等分割する。外側は橈側の末尾、尺側の先頭。"""
    sides = {"fds_radial_fdp": (-1,), "fds_ulnar_fdp": (0,), "fds_p2": (-1, 0)}[key]
    width, rem = divmod(ny, len(sides) * n)
    if rem or width < 9 or top <= 0 or top % (128 * n):
        raise ValueError("外縁の二倍刻みには 128n の倍数の区画が必要です")
    counts = np.concatenate([np.diff(edge_spacing.knots(width - 7, n, s) * top) for s in sides])
    if len(counts) != ny or not np.all(counts == np.floor(counts)) or np.any(counts < 1):
        raise ValueError("格子の区画の境界が一致しません")
    return counts.astype(int)


def native_steps(maximum, spacing):
    ns = steps(maximum)
    return ns[1:] if spacing in ("dyadic", "registered") else ns


def stripes(q, counts, reverse):
    """各親面で任意数に v 分割。裏面では低い幅行から出力し、各子面の向きは保つ。"""
    if q.ndim != 4 or q.shape[2:] != (4, 3) or counts.shape != (len(q),) or np.any(counts < 1):
        raise ValueError("幅分割と接触面の大きさが不正です")
    j = np.repeat(np.arange(len(q)), counts)
    start = (np.arange(len(j)) - np.repeat(np.cumsum(counts) - counts, counts))[:, None, None]
    size = counts[j, None, None]
    low, high = start / size, (start + 1) / size
    if reverse:
        low, high = 1 - high, 1 - low
    out = np.empty((len(j), *q.shape[1:]), dtype=float)
    for a, b in ((0, 3), (1, 2)):
        u = q[j, :, a]
        diff = q[j, :, b] - u
        out[:, :, a] = u + low * diff
        out[:, :, b] = u + high * diff
    return out.reshape(-1, 4, 3)


def ranks(field, dim, n, top, original, counts=None, *, dyadic=False):
    """元の区画に戻したときの積分差と、同じ積分で区画を変えたときの順位差を分ける。"""
    shape = field.shape[:2]
    native = shape_at(shape, dim, top // n)
    if dyadic:
        if counts is None or dim or native[0] % n:
            raise ValueError("外縁の幅格子の主面が不明です")
        # 枝ごとに追加した七つの区間を含む実際の主面数。
        extra = len(counts) - native[0]
        if extra not in (7 * n, 14 * n) or native[0] % (n * (extra // (7 * n))):
            raise ValueError("追加した区画数が枝と一致しません")
        native = (len(counts), native[1])
    if counts is None:
        new = bins(field, native)
    else:
        if dim != 0 or len(counts) != native[0] or sum(counts) != shape[0] or min(counts) < 1:
            raise ValueError("幅方向の主面の集計に不一致があります")
        new = np.add.reduceat(field, np.cumsum(counts) - counts, axis=0).reshape(-1, 2)
        same(new.sum(axis=0), field.sum(axis=(0, 1)), "元の不等間隔の区画の面積と荷重")
    if new.shape != original.shape:
        raise ValueError("保存した面の数が異なります")
    area_err, load_err = np.abs(new - original).sum(axis=0)
    anchor = pressure_interval(*new.T)
    previous = None
    for k in steps(top):
        spec = shape_at(shape, dim, top // k)
        values = bins(field, spec)
        rank = pressure_interval(*values.T)
        row = dict(
            partition=k,
            rows=spec[0],
            columns=spec[1],
            active=int(np.count_nonzero(values[:, 0])),
            native_integral_MPa=None if anchor is None else anchor["p95_MPa"],
            integral_area_l1_mm2=area_err,
            integral_load_l1_N=load_err,
            area_mm2=0.0,
            normal_N=0.0,
            p95_MPa=None,
            face_id=None,
            delta_MPa=None,
        )
        if (rank is None) != (anchor is None):
            raise ValueError("集計で接触有無が異なります")
        if rank is not None:
            row.update(rank)
            i, j = divmod(rank["face_id"] - 1, spec[1])
            row.update(
                y=i,
                x=j,
                max_MPa=np.max(
                    np.divide(values[:, 1], values[:, 0], where=values[:, 0] > 0, out=np.zeros(len(values)))
                ),
                rank_margin_fraction=min(rank["distance_to_low_mm2"], rank["distance_to_high_mm2"]) / rank["area_mm2"],
            )
            if previous is not None:
                row["delta_MPa"] = rank["p95_MPa"] - previous
            previous = rank["p95_MPa"]
        yield row


def integrate(trial, i, key, axis, top, order):
    model = trial.model
    body = {"fds_p2": "fds_radial", "fdp_a3": "a3"}.get(key, key.removesuffix("_fdp"))
    ny, nx = np.subtract(model.grid[body].shape[1:], 1)
    if key == "fds_p2":
        ny *= 2
        nx -= model.factors[body][2]
    reverse = key in ("fds_radial_fdp", "fds_ulnar_fdp")
    dim = int(axis.endswith("_l"))
    n = trial.params[axis]
    if n not in steps(top) or model.factors[body][1 + dim] != n:
        raise ValueError("主面に対応する細分倍率が必要です")
    sub = (1, top // n) if dim else (top // n, 1)
    ids, other, radius, kn = model.surfaces[key]
    xyz = trial.xyz[i]
    counts = None
    dyadic = model.outer(body) is not None
    if model.graded(body) or dyadic:
        counts = dyadic_counts(ny, n, top, key) if dyadic else stripe_counts(ny, n, top, key == "fds_p2")
        m = stripes(xyz[ids].reshape(ny, nx, 4, 3), counts, reverse)
        result = quad["sections"](m, xyz[other], order, radius)
        result[:, 1] *= np.repeat(kn.reshape(ny, nx) * trial.params["scale"], counts, axis=0).ravel()
        field = result[:, :2].reshape(-1, nx, 2)
    else:
        m = quad["split_quads"](xyz[ids], *sub)
        result = quad["sections"](m, xyz[other], order, radius)
        result[:, 1] *= np.repeat(kn * trial.params["scale"], top // n)
        field = mesh_order(result[:, :2], (ny, nx), sub, reverse)
    saved = trial.original(i, key)
    meta = dict(
        trial=trial.name,
        source=trial.proof,
        axis=axis,
        native=n,
        spacing=trial.params["fds_spacing"],
        top=top,
        order=order,
        contact=key,
        step=i,
        phase=trial.steps[i]["phase"],
        angle_deg=float(trial.steps[i]["angle_deg"]),
        original_MPa=None if saved is None else saved["p95_MPa"],
        original_face=None if saved is None else saved["face_id"],
        sampled_gap_mm=result[:, 2].max(),
        limit_mm=model.limit[key],
        sampled_gap_ok=result[:, 2].max() <= model.limit[key],
    )
    for row in ranks(field, dim, n, top, trial.area[key][i], counts, dyadic=dyadic):
        yield dict(**meta, **row)


def analyze(source, paths, verified, selected, top, order):
    trial, eps, _, _ = source
    series = [cp["Trial"](p, trial, eps, verified) for p in paths]
    spacing = series[-1].params["fds_spacing"]
    if (spacing in ("dyadic", "registered")) != (series[0].params["fds_spacing"] in ("dyadic", "registered")):
        raise ValueError("外縁の二倍刻みと等間隔の解は混ぜられません")
    if spacing in ("dyadic", "registered") and (
        top % (128 * series[-1].params["fds_w"]) or any(m.params["fds_spacing"] != spacing for m in series)
    ):
        raise ValueError("外縁を二倍刻みにした系列には 128n の倍数の区画が必要です")
    if len({m.params["fds_spacing"] for m in series[1:]}) > 1:
        raise ValueError("等間隔と外縁細分の系列を混ぜないでください")
    if series[-1].params["fds_spacing"] == "edge3" and top % series[-1].params["fds_w"] ** 3:
        raise ValueError("共通区画には幅倍率の三乗の倍数が必要です")
    a = series[0]
    axis = cp["native_axis"](a, series[1])
    if axis not in ("fds_w", "fds_l", "a3_c", "a3_l"):
        raise ValueError("主面の幅、周または長手を細分してください")
    contacts = cp["keys"][1:] if axis.startswith("fds_") else cp["keys"][:1]
    if [m.params[axis] for m in series] != native_steps(series[-1].params[axis], spacing) or series[-1].params[
        axis
    ] > top:
        raise ValueError("元の格子から最大区画以下まで順に 2 倍ずつ細分した解が必要です")
    ix = cp["poses"](a, selected)
    for b in series[1:]:
        if axis != cp["native_axis"](a, b) or cp["poses"](b, selected) != ix:
            raise ValueError("系列の軸または指定姿勢が異なります")
        for key in contacts:
            cp["native_mapping"](a, b, key)
        for i in ix:
            if any(a.steps[i][k] != b.steps[i][k] for k in ("index", "phase", "time_s", "angle_deg", "prescribed")):
                raise ValueError("指定姿勢が対応しません")
            same(a.xyz[i][a.model.bone], b.xyz[i][b.model.bone], "骨")
    for m in series:
        for j, i in enumerate(ix):
            for key in contacts:
                yield from integrate(m, i, key, axis, top, order)
            if j % 20 == 0:
                print(m.name, j, i, flush=True)


def curves(rows):
    """姿勢の対を保ち、実際の解、積分則、区画、変形の各効果を同じ物差しで比べる。"""
    (axis,) = {r["axis"] for r in rows}
    (order,) = {int(r["order"]) for r in rows}
    (top,) = {int(r["top"]) for r in rows}
    family = {r.get("spacing", "uniform") for r in rows if int(r["native"]) > 1}
    if len(family) != 1:
        raise ValueError("同じ幅格子の系列を指定してください")
    ns = native_steps(max(int(r["native"]) for r in rows), family.pop())
    levels = steps(top)
    groups = {}
    poses = {}
    sources = {}
    for r in rows:
        n, k, i = (int(r[key]) for key in ("native", "partition", "step"))
        pose = (r["phase"], float(r["angle_deg"]))
        if poses.setdefault(i, pose) != pose or pose[0] not in ("extension", "flexion"):
            raise ValueError("同時刻の位相・角度が一致しません")
        if sources.setdefault(n, r["source"]) != r["source"]:
            raise ValueError("同じ格子の解が複数あります")
        data = groups.setdefault((r["contact"], n, k), {})
        if i in data or k not in levels or n not in ns:
            raise ValueError("同じ区画を複数回記録したか、倍率が不正です")
        data[i] = r
    index = sorted(poses)
    if len(set(poses.values())) != len(index):
        raise ValueError("指定姿勢が重複しています")
    points = [(int(poses[i][0] == "extension"), poses[i][1]) for i in index]
    for key in sorted({r["contact"] for r in rows}):

        def sample(n, k, native=False, key=key):
            data = groups.get((key, n, k or n), {})
            if sorted(data) != index:
                raise ValueError("比較する区画または保存状態が欠落しています")
            field = "native_integral_MPa" if native else "p95_MPa" if k else "original_MPa"
            return [v if (v := data[i][field]) is not None and v != "" else np.nan for i in index]

        def compare(name, a, b, key=key):
            x, y = sample(*a), sample(*b, native=name == "quadrature")
            values = curve(x, y, 0.05, 0.001, "pressure", points)
            # 元の解だけが既存判定の対象。区画比較と積分検査は診断値。
            ok = values.pop("ok")
            return dict(
                axis=axis,
                contact=key,
                order=order,
                top=top,
                kind=name,
                first_native=a[0],
                second_native=b[0],
                first_partition=a[1] or a[0],
                second_partition=b[1] or b[0],
                first_source=sources[a[0]],
                second_source=sources[b[0]],
                poses=len(index),
                common=int(np.count_nonzero(np.isfinite(np.asarray([x, y], dtype=float)).all(axis=0))),
                original_ok=ok if name == "original" else None,
                **values,
            )

        for n in ns:
            if n > ns[0]:
                yield compare("original", (n // 2, 0), (n, 0))
            yield compare("quadrature", (n, 0), (n, n))
            for k in levels:
                if k > 1:
                    yield compare("partition", (n, k // 2), (n, k))
                if n > ns[0]:
                    yield compare("motion", (n // 2, k), (n, k))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("--series", type=Path, nargs="+", required=True)
    parser.add_argument("--verified", type=Path, required=True, help="loop-trials.csv")
    parser.add_argument("--poses", nargs="+")
    parser.add_argument("--top", type=int, default=64)
    parser.add_argument("--order", choices=(2, 4, 8), type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--curves", type=Path, help="全指定姿勢での比較を別表に出す")
    args = parser.parse_args()
    if args.curves and (args.curves.exists() or args.curves.resolve() == args.out.resolve()):
        parser.error("比較表には別の新しい出力先を指定してください")
    if len(args.series) < 2 or args.out.exists():
        parser.error("少なくとも 2 試行と新しい出力先を指定してください")
    steps(args.top)
    rows = audit["records"](args.verified)
    verified = {(r["trial"], r["source"]): r["accepted"] for r in rows}
    if len(rows) != len(verified):
        parser.error("照合済みの判定が重複しています")
    source = cp["pulley"]["reference"](args.parent)
    values = list(analyze(source, args.series, verified, args.poses, args.top, args.order))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    if args.curves:
        args.curves.parent.mkdir(exist_ok=True, parents=True)
        audit["write"](args.curves, list(curves(values)))
    audit["write"](args.out, values)
    print(len(values), "rows", sum(not r["sampled_gap_ok"] for r in values), "gap violations")


if __name__ == "__main__":
    main()
