"""連成した A3、FDP、左右 FDS の面圧差を共通節点・面の形・集計区画に分解する。"""

from __future__ import annotations

import argparse
import json
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import worker
from fingersim.fem.pip import pressure_split as split
from fingersim.fem.pip.pressure import pressure_interval

audit = runpy.run_path(str(Path(__file__).with_name("summarize-pip-coupled.py")))
paired = runpy.run_path(str(Path(__file__).with_name("check-pip-paired-rank.py")))
api = audit["api"]
pulley = audit["pulley"]
keys = (*api["contact_keys"], "fds_p2")


def same(a, b, key):
    if np.shape(a) != np.shape(b) or not np.allclose(a, b, atol=1e-9, rtol=1e-8):
        raise ValueError(f"力・面積・材料点を復元できません {key}")


class Trial:
    def __init__(self, path, trial, eps, verified, *, selected=False):
        d = trial.deck
        self.name = path.name
        checks = json.loads((path / "audit.json").read_text())
        h = self.info = json.loads((path / "input.json").read_text())
        proof = self.proof = worker.digest(path / "audit.json")
        if (
            verified.get((self.name, proof)) != "True"
            or not checks["checks_ok"]
            or checks["violations"]
            or h["parent"] != d.case.key
            or h["input"] != trial.row["input_sha256"]
            or h["xplt"] != trial.row["xplt_sha256"]
            or not h["cycle"]
            or "release" in h
            or ("double_contact" in h and not selected)
            or h["anchor"] != "all"
            or h["steps"] != list(range(len(d.times)))
            or {k: worker.digest(path / k) for k in audit["hashes"]} != checks["hashes"]
        ):
            raise ValueError("全体の連成による同じ親の往復と照合済みの記録が必要です")
        self.params = audit["parameters"](h)
        self.model = api["Coupled"](
            d,
            eps,
            tuple(h["af"]),
            tuple(h["ff"]),
            sf=tuple(h.get("sf", api["one"])),
            anchor=h["anchor"],
            order=h["order"],
            fdp_axis=h.get("fdp_axis", "parent"),
            fds_spacing=h.get("fds_spacing", "uniform"),
            layer_axis=h.get("layer_axis", "parent"),
            curved=h.get("curved", "none"),
            tie_sections=h.get("tie_sections", "none"),
        )
        if selected:
            api["selected_stiffness"](self.model, h.get("double_contact"), h["cycle"], h["scale"])
        self.xyz = np.load(path / "motion.npy", mmap_mode="r", allow_pickle=False)
        self.pairs = {(int(r["index"]), r["contact"]): r for r in audit["records"](path / "pairs.csv")}
        self.steps = audit["records"](path / "history.csv")
        with np.load(path / "contact.npz", allow_pickle=False) as f:
            self.area = {k: f[k][:, :, :2] for k in keys}
        n = len(d.times)
        if (
            len(self.pairs) != 4 * n
            or self.xyz.shape != (n, *self.model.X.shape)
            or any(self.area[k].shape != (n, len(self.model.surfaces[k][0]), 2) for k in keys)
            or len(self.steps) != n
        ):
            raise ValueError("保存時刻または接触面の大きさが異なります")

    def interpolate(self, coarse, key, field, factors):
        if self.model.graded(key):
            return api["edge_spacing"].prolong(field, coarse.params["fds_w"], self.params["fds_w"])
        return api["refine"](field, factors)

    def lift(self, coarse, x):
        """解の運動も静止形状も同じ節点番号へ持ち上げる。親の面を厳密に保つ。"""
        y = np.empty_like(self.model.X)
        for key, ids in self.model.grid.items():
            factors = ratios(coarse, self, key)
            y[ids] = self.interpolate(coarse, key, x[coarse.model.grid[key]], factors)
        y[self.model.bone] = x[coarse.model.bone]
        return y

    def common(self, coarse, x):
        y = x.copy()
        for key, ids in self.model.grid.items():
            i, j, k = ratios(coarse, self, key)
            y[ids] = self.interpolate(coarse, key, x[ids[::i, ::j, ::k]], (i, j, k))
            same(x[ids[::i, ::j, ::k]], y[ids[::i, ::j, ::k]], "共通節点")
        return y

    def original(self, i, key):
        row = self.pairs[i, key]
        a, f = self.area[key][i].T
        same([float(row["area_mm2"]), float(row["load_N"])], [a.sum(), f.sum()], "保存した主面の合計")
        rank = pressure_interval(a, f)
        if rank is None:
            if row["p95_MPa"] or row["face_id"]:
                raise ValueError("非接触に面圧があります")
        else:
            same(rank["p95_MPa"], float(row["p95_MPa"]), "P95")
            if rank["face_id"] != int(row["face_id"]):
                raise ValueError("P95 面の番号が異なります")
        return rank


def ratios(a, b, key):
    f = a.model.factors[key]
    g = b.model.factors[key]
    if any(q % p for p, q in zip(f, g, strict=True)):
        raise ValueError("入れ子になっていない格子です")
    return tuple(q // p for p, q in zip(f, g, strict=True))


def variation(a, b):
    change = audit["changed_axes"](a.params, b.params)
    if len(change) != 1:
        raise ValueError("一軸だけを変えてください")
    (k,) = change
    if k not in (*audit["axes"][:9], "fdp_axis") or (k != "fdp_axis" and a.params[k] >= b.params[k]):
        raise ValueError("立体の一軸を細分するか、FDP 基準軸の取り方だけを変えてください")
    if k not in ("a3_c", "fdp_w") or b.params["curved"] == "none":
        same(b.lift(a, a.model.X), b.model.X, "初期形状")
    else:
        for name, g in a.model.grid.items():
            u, v, w = ratios(a, b, name)
            same(a.model.X[g], b.model.X[b.model.grid[name][::u, ::v, ::w]], "旧格子の節点")
    return k


def parents(a, b, key):
    body = {"fdp_a3": "a3", "fds_p2": "fds_radial"}.get(key, key.removesuffix("_fdp"))
    ny, nx = np.subtract(a.model.grid[body].shape[1:], 1)
    if key == "fds_p2":
        nx -= a.model.factors[body][2]
        ny *= 2
    idx = split.parent_faces((ny, nx), ratios(a, b, body)[1:])
    same(a.model.surfaces[key][3][idx], b.model.surfaces[key][3], "主面の法線剛性")
    if a.model.surfaces[key][2] != b.model.surfaces[key][2] or a.model.limit[key] != b.model.limit[key]:
        raise ValueError("探索半径または許容貫入が異なります")
    return idx


def section_reference(a, b):
    before, after = (audit["section_axes"](z.params["curved"]) for z in (a, b))
    if not before < after or audit["changed_axes"](a.params, b.params) != ["curved"]:
        raise ValueError("等分数で一つの断面だけを直線から三次補間へ変更してください")
    (axis,) = after - before
    name = {"fdp_w": "fdp", "a3_c": "a3"}[axis]
    if a.params[axis] <= 1:
        raise ValueError("変更する断面には補間節点が必要です")
    for k, g in a.model.grid.items():
        if not np.array_equal(g, b.model.grid[k]):
            raise ValueError("断面の補間だけを変えた同じ要素番号が必要です")
        n = a.model.factors[k][1] if k == name else 1
        if not np.array_equal(a.model.X[g[:, ::n]], b.model.X[g[:, ::n]]):
            raise ValueError("初期形状で元の節点の位置が違います")
        same(a.model.bodies[k][3], b.model.bodies[k][3], "共通の材料軸")
    same(a.model.X[a.model.bone], b.model.X[b.model.bone], "骨面")
    return name


def projected(a, key, x, y, radius, kn, order):
    if a.model.d.case.paired_contact:
        if np.ptp(kn) != 0:
            raise ValueError("両面投影では一定の剛性が必要です")
        fields, gap, error = paired["directed"](x, y, kn[0] * a.params["scale"], radius, order, two=key != "fds_p2")
        if error > 1e-8:
            raise ValueError("投影先の積分点の不一致")
        return (*fields[0].sum(axis=0).T, gap)
    result = pulley["quad"]["sections"](x, y, order, radius)
    return result[:, 0], result[:, 1] * kn * a.params["scale"], result[:, 2].max()


def native_axis(a, b):
    """各解で再計算した剛性を保持したまま、荷重と面積だけを足す場合に使う。"""
    if audit["changed_axes"](a.params, b.params) == ["curved"]:
        section_reference(a, b)
        return "curved"
    if a.params["fds_spacing"] != "registered":
        return variation(a, b)
    axis = "fds_w"
    if audit["changed_axes"](a.params, b.params) != [axis] or b.params[axis] <= a.params[axis]:
        raise ValueError("再登録した外縁の単方向細分が必要です")
    for k in a.model.grid:
        i, j, stride = ratios(a, b, k)
        same(a.model.X[a.model.grid[k]], b.model.X[b.model.grid[k][::i, ::j, ::stride]], "対応する停止点")
    return axis


def native_mapping(a, b, key):
    if a.params["fds_spacing"] != "registered":
        return parents(a, b, key)
    native_axis(a, b)
    body = {"fdp_a3": "a3", "fds_p2": "fds_radial"}.get(key, key.removesuffix("_fdp"))
    rows, cols = np.subtract(a.model.grid[body].shape[1:], 1)
    if key == "fds_p2":
        rows *= 2
        cols -= a.model.factors[body][2]
    ids = split.parent_faces((rows, cols), ratios(a, b, body)[1:])
    for trial, n in ((a, rows * cols), (b, len(ids))):
        side, _, radius, kn = trial.model.surfaces[key]
        if (
            len(side) != n
            or kn.shape != (n,)
            or not np.isfinite(kn).all()
            or (kn <= 0).any()
            or radius != a.model.surfaces[key][2]
            or trial.model.limit[key] != a.model.limit[key]
        ):
            raise ValueError("各解での主面の数、剛性、探索半径または許容貫入が不正です")
    return ids


def pressure(a, b, i, key, points, index):
    first, second = a.original(i, key), b.original(i, key)
    u, v, radius, kn = b.model.surfaces[key]
    primary, secondary = (split.split_motion(ids, *points) for ids in (u, v))
    side = b.model.limit[key]
    p = np.full((2, 2, 2, 2), np.nan)
    out = dict(
        contact=key,
        first=a.name,
        second=b.name,
        step=i,
        phase=a.steps[i]["phase"],
        angle_deg=float(a.steps[i]["angle_deg"]),
        first_sha256=a.proof,
        second_sha256=b.proof,
        limit_mm=side,
    )
    for k, rank in (("first", first), ("second", second)):
        out[k + "_MPa"] = None if rank is None else rank["p95_MPa"]
        out[k + "_face"] = None if rank is None else rank["face_id"]
    for name, surface in (("primary", primary), ("secondary", secondary)):
        for k, left, right in (("motion", (1, 0), (0, 0)), ("detail", (1, 1), (1, 0))):
            out[name + "_" + k + "_mm"] = np.linalg.norm(surface[left] - surface[right], axis=-1).max()
    group = np.arange(len(index)) if len(index) == index.max() + 1 else None
    cache = {}
    share = True
    cross = True
    for a_bit, b_bit, h_bit in np.ndindex(2, 2, 2):
        # 同一の面を、変化しない項のために二度積分しない。
        x = primary[a_bit, h_bit]
        y = secondary[b_bit, h_bit]
        signature = tuple(
            int(sel) * int(out[name + "_mm"] > 0)
            for sel, name in (
                (a_bit, "primary_motion"),
                (b_bit, "secondary_motion"),
                (h_bit, "primary_detail"),
                (h_bit, "secondary_detail"),
            )
        )
        if signature not in cache:
            cache[signature] = projected(a, key, x, y, radius, kn, a.params["order"])
        area, force, gap = cache[signature]
        if a_bit == b_bit == h_bit == 1:
            same(np.column_stack([area, force]), b.area[key][i], "細分後の主面")
        flag = f"{a_bit}{b_bit}{h_bit}"
        out["max_sample_gap_" + flag + "_mm"] = gap
        out["area_" + flag + "_mm2"] = area.sum()
        out["force_" + flag + "_N"] = force.sum()
        if gap > side:
            cross = False
            if a_bit == b_bit:
                share = False
        for fine in range(2):
            A, F = (
                (area, force)
                if fine or group is not None
                else tuple(np.bincount(index, weights=z) for z in (area, force))
            )
            rank = pressure_interval(A, F)
            code = flag + str(fine)
            if rank:
                p[a_bit, b_bit, h_bit, fine] = rank["p95_MPa"]
                out["p" + code + "_MPa"] = rank["p95_MPa"]
                out["face" + code] = rank["face_id"]
        if flag == "000":
            af = tuple(np.bincount(index, weights=z) for z in (area, force))
            old = a.area[key][i]
            out.update(
                partition_load_l1_N=np.abs(af[1] - old[:, 1]).sum(),
                partition_area_l1_mm2=np.abs(af[0] - old[:, 0]).sum(),
            )
        if flag == "111":
            out.update(
                redistributed_load_N=np.abs(force - cache[(0, 0, 0, 0)][1]).sum(),
                redistributed_area_mm2=np.abs(area - cache[(0, 0, 0, 0)][0]).sum(),
            )
    out.update(split.summarize(p, out["first_MPa"], out["second_MPa"]))
    out.update(aligned_sample_gaps_ok=share, crossed_sample_gaps_ok=cross)
    return out


def poses(t, selected):
    indices = []
    hit = set()
    for i, r in enumerate(t.steps):
        if r["prescribed"] != "True" or r["phase"] == "preload":
            continue
        if r["phase"] not in ("flexion", "extension"):
            raise ValueError("往復の姿勢が不正です")
        tag = ("e" if r["phase"] == "extension" else "f") + format(float(r["angle_deg"]), ".10g")
        if not selected or tag in selected:
            indices.append(i)
            hit.add(tag)
    if not indices or selected and (len(hit) != len(selected) or len(indices) != len(selected)):
        raise ValueError("指定した姿勢に重複または欠落があります")
    return indices


def analyze(source, left, right, verified, selected, contacts):
    trial, eps, _, _ = source
    a, b = (Trial(p, trial, eps, verified) for p in (left, right))
    axis = variation(a, b)
    mapping = {k: parents(a, b, k) for k in contacts}
    steps = poses(a, selected)
    if poses(b, selected) != steps:
        raise ValueError("比較する時刻が異なります")
    for step, i in enumerate(steps):
        if any(a.steps[i][k] != b.steps[i][k] for k in ("index", "phase", "time_s", "angle_deg", "prescribed")):
            raise ValueError("指定姿勢が対応しません")
        current = b.xyz[i]
        points = a0, common, y = (b.lift(a, a.xyz[i]), b.common(a, current), current)
        same(a0[b.model.bone], y[b.model.bone], "骨")
        for key, idx in mapping.items():
            row = pressure(a, b, i, key, points, idx)
            yield dict(axis=axis, low=a.params[axis], high=b.params[axis], **row)
        if step % 20 == 0:
            print(left.name, right.name, step, i, flush=True)


def section_fields(models, positions, name):
    """同じ自由度で、親の節点、断面の補間法、追加節点の補間からの変位を独立に入れ替える。"""
    ids = models[0].grid[name]
    n = models[0].factors[name][1]
    if (
        n <= 1
        or not np.array_equal(ids, models[1].grid[name])
        or any(x.shape != m.X.shape or not np.isfinite(x).all() for x, m in zip(positions, models, strict=True))
    ):
        raise ValueError("同じ幅分割と有限な座標が必要です")
    shared = [x[ids[:, ::n]] for x in positions]
    shape = [[m.mesh(name, v) for m in models] for v in shared]
    detail = [x[ids] - shape[h][h] for h, x in enumerate(positions)]
    fields = {}
    for motion, basis, free in np.ndindex(2, 2, 2):
        y = positions[motion].copy()
        new = shape[motion][basis] + detail[free]
        same(shared[motion], new[:, ::n], "共通節点の運動")
        if motion == basis == free:
            same(new, y[ids], "元の断面")
        else:
            y[ids] = new
        fields[motion, basis, free] = y
    return fields


def section_peak(a, b, body, key, i, order):
    """同じ面番号のまま両向きに投影し、16組の形状を検算する。"""
    fields = section_fields([a.model, b.model], [a.xyz[i], b.xyz[i]], body)
    u, v, radius, kn = a.model.surfaces[key]
    au, av = fields[0, 0, 0][u], fields[0, 0, 0][v]
    same(a.model.surfaces[key][0], b.model.surfaces[key][0], "主面")
    same(a.model.surfaces[key][1], b.model.surfaces[key][1], "相手面")
    limit = a.model.limit[key]
    cache = {}
    pressures = np.full((2,) * 4, np.nan)
    feasible = np.zeros_like(pressures, bool)
    out = dict(
        first=a.name,
        second=b.name,
        first_sha256=a.proof,
        second_sha256=b.proof,
        changed=body,
        contact=key,
        step=i,
        phase=a.steps[i]["phase"],
        angle_deg=float(a.steps[i]["angle_deg"]),
        order=order,
        limit_mm=limit,
    )

    def normals(p):
        e = np.roll(p, -1, axis=1) - p
        return np.cross(e, -np.roll(e, 1, axis=1))

    bases = [normals(surface).mean(1) for surface in (au, av)]
    for idx in np.ndindex(pressures.shape):
        p, q, shape, free = idx
        x, y = fields[p, shape, free][u], fields[q, shape, free][v]
        code = "".join(map(str, idx))
        # 静止骨面や、変更しなかった側の形が同じ場合だけ再利用する。
        k = (x.tobytes(), y.tobytes())
        if k not in cache:
            if any(np.any(np.einsum("ijk,ik->ij", normals(f), z) <= 0) for f, z in zip((x, y), bases, strict=True)):
                raise ValueError("断面を入れ替えたときに面の向きが反転しました")
            area, load, gap = projected(a, key, x, y, radius, kn, order)
            bounds = [api["normal"].bound_gap(x, y, limit, radius)]
            if key != "fds_p2":
                bounds.append(api["normal"].bound_gap(y, x, limit, radius))
            cap = max(v["upper_mm"] for v in bounds)
            if gap > cap + 1e-9:
                raise ValueError("積分点の貫入量が面内の上界を超えました")
            cache[k] = (area, load, cap, all(v["state"] == "within" for v in bounds), pressure_interval(area, load))
        area, load, cap, ok, rank = cache[k]
        feasible[idx] = ok
        out["gap_upper_" + code + "_mm"] = cap
        out["within_" + code] = ok
        out["area_" + code + "_mm2"] = area.sum()
        out["load_" + code + "_N"] = load.sum()
        if rank:
            pressures[idx] = rank["p95_MPa"]
            out["pressure_" + code + "_MPa"] = rank["p95_MPa"]
            out["face_" + code] = rank["face_id"]
        if p == q == shape == free and order == a.params["order"]:
            case = (a, b)[p]
            same(np.column_stack((area, load)), case.area[key][i], "求解時の全ての面")
            origin = case.original(i, key)
            if not ok or not origin or not rank or origin["face_id"] != rank["face_id"]:
                raise ValueError("圧力の最大差を取る姿勢で端点の検算に失敗しました")
            same(origin["p95_MPa"], rank["p95_MPa"], "求解時のP95")
    stats = split.path_statistics(pressures, ("primary", "secondary", "interpolation", "detail"), allowed=feasible)
    out.update(
        defined=stats["available"],
        within=stats["admissible"],
        **stats["all_terms"],
        **{"limited_" + k: v for k, v in stats["limited_terms"].items()},
    )
    if np.isfinite(pressures.flat[[0, -1]]).all():
        out["delta_MPa"] = pressures.flat[-1] - pressures.flat[0]
    return out


def section_peaks(source, left, right, verified, contacts, extra=None):
    trial, eps, _, _ = source
    a, b = (Trial(p, trial, eps, verified) for p in (left, right))
    body = section_reference(a, b)
    if not trial.deck.case.paired_contact:
        raise ValueError("両向きに積分した立体が必要です")
    indices = poses(a, None)
    if indices != poses(b, None) or any(
        a.steps[i][k] != b.steps[i][k]
        for i in range(len(a.steps))
        for k in ("time_s", "angle_deg", "phase", "index", "prescribed")
    ):
        raise ValueError("曲線の時刻または角度が異なります")
    selected = set(poses(a, extra)) if extra else set()
    for key in contacts:
        parents(a, b, key)
        scores = {}
        for i in indices:
            x, y = a.original(i, key), b.original(i, key)
            if x and y:
                scores[i] = abs(x["p95_MPa"] - y["p95_MPa"])
        if not scores:
            raise ValueError("共通の接触姿勢がありません")
        peak = max(scores, key=scores.get)
        if not selected.issubset(scores):
            raise ValueError("指定した姿勢で二つの解に共通の接触がありません")
        for i in sorted(selected | {peak}):
            for order in sorted({4, 8, a.params["order"]}):
                row = section_peak(a, b, body, key, i, order)
                if extra:
                    row.update(peak=i == peak, requested=i in selected)
                yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("--pair", nargs=2, type=Path, action="append", required=True)
    parser.add_argument(
        "--verified", type=Path, nargs="+", required=True, help="loop-trials.csv または coupled-trials.csv"
    )
    parser.add_argument("--poses", nargs="+")
    parser.add_argument("--section-poses", nargs="+", help="--section-peaks の最大差に加えて検算する姿勢。例 e65 f88")
    parser.add_argument(
        "--section-peaks", action="store_true", help="同じ格子の直線と三次断面で、接触ごとの最大差の姿勢を再積分"
    )
    parser.add_argument("--contacts", nargs="+", choices=keys, default=keys)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if len({(a.name, b.name) for a, b in args.pair}) != len(args.pair) or len(set(args.contacts)) != len(args.contacts):
        parser.error("試験対または接触の重複があります")
    if args.section_poses and not args.section_peaks:
        parser.error("--section-poses には --section-peaks が必要です")
    source = pulley["reference"](args.parent, coupled=True)
    verified = {}
    for path in args.verified:
        for row in audit["records"](path):
            key = row["trial"], row["source"]
            if key in verified and row["accepted"] != verified[key]:
                raise ValueError("照合済み試験の判定に不一致があります")
            verified[key] = row["accepted"]
    rows = []
    if args.section_peaks:
        if args.poses:
            parser.error("最大差を検出するためには全姿勢が必要です")
        for a, b in args.pair:
            rows.extend(section_peaks(source, a, b, verified, args.contacts, args.section_poses))
        args.out.parent.mkdir(exist_ok=True, parents=True)
        audit["write"](args.out, rows)
        print("checked", len(rows), "geometry comparisons")
        return
    for a, b in args.pair:
        steps = list(analyze(source, a, b, verified, args.poses, args.contacts))
        for key in args.contacts:
            active = [
                v for v in steps if v["contact"] == key and v["first_MPa"] is not None and v["second_MPa"] is not None
            ]
            if active:
                peak = max(active, key=lambda v: abs(v["second_MPa"] - v["first_MPa"]))
                for v in active:
                    v["peak"] = v is peak
        rows += steps
    args.out.parent.mkdir(exist_ok=True, parents=True)
    audit["write"](args.out, rows)
    print(
        len(rows),
        "rows",
        sum(r["aligned_defined"] for r in rows),
        "aligned",
        sum(r["crossed_defined"] for r in rows),
        "crossed",
    )


if __name__ == "__main__":
    main()
