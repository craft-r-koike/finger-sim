"""中央索の外縁と内側を独立に細分し、圧力の集中が一列目を追うかを調べる局所試験。"""

from __future__ import annotations

import argparse
import csv
import json
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem.pip.bone_control import check_intersections, control
from fingersim.fem.pip.constitutive import material
from fingersim.fem.pip.geometry import bones
from fingersim.fem.pip.pressure import pressure_interval

HERE = Path(__file__).parent
mixed = runpy.run_path(str(HERE / "check-pip-weighted.py"))
strip = mixed["strip"]
window = strip["window"]


def subdivisions(n, rim, center):
    if n < 4 or rim not in (1, 2, 4, 8, 16, 32, 64, 128) or center not in (1, 2, 4, 8, 16):
        raise ValueError("外縁と内部の分割が不正です")
    return (rim, *(center for _ in range(n - 2)), rim)


def bone_amount(parts, blend):
    if parts not in (1, 2, 4, 8):
        raise ValueError("基節骨の分割を確認してください")
    if blend is None:
        return float(parts > 1)
    if blend not in (0, 0.5, 1) or (parts == 1 and blend):
        raise ValueError("曲面補間には基節骨の細分が必要です")
    return float(blend)


def perturbation(coarse, height, uniform, length=1):
    """幅方向の肩だけと幅全体の移動を区別。厚みベクトルと両端面は保存する。"""
    if (
        not np.isfinite(height)
        or not 0 <= height <= 0.62 / 8
        or length not in (1, 2, 4, 8, 16)
        or coarse.shape[2] < 8 * length + 1
    ):
        raise ValueError("断面の摂動が試験範囲外です")
    if not height and uniform:
        raise ValueError("変位ゼロには元の断面を使ってください")
    z = np.zeros_like(coarse)
    if height:
        # 肩の幅と両端の移行距離（元の長手4区画）は細分しても変えない。
        y = coarse[-1, :, :, 1]
        margin = np.minimum(abs(y - y[0]), abs(y - y[-1]))
        lift = np.ones_like(y) if uniform else np.maximum(0.0, 1.0 - margin / (0.62 / 4)) ** 2
        j = np.arange(coarse.shape[2])
        t = np.minimum(np.minimum(j, j[::-1]) / (4 * length), 1.0)
        z[..., 2] = height * lift * (t * t * (3 - 2 * t))
    return z


def lifted(coarse, factors, height, uniform, analytic):
    """親の肩をそのまま分割した場合と、同一の二次曲線を細分点でも標本化した場合。"""
    if analytic:
        if not height or uniform:
            raise ValueError("細分点での肩の評価には両縁の移動を指定してください")
        smooth = strip["refine"](coarse, factors)
        return smooth + perturbation(smooth, height, False, factors[2])
    return strip["refine"](coarse + perturbation(coarse, height, uniform), factors)


def prolong(values, rim):
    """外側の親格子二列を半分ずつに割り、変位と圧力をともに線形補間する。"""
    values = np.asarray(values)
    if rim < 2 or rim % 2 or values.ndim < 2 or values.shape[1] <= rim:
        raise ValueError("一段粗い外縁の解が必要です")
    i = np.arange(values.shape[1] - 1)
    multiple = np.where((i < rim // 2) | (i >= len(i) - rim // 2), 2, 1)
    starts = np.r_[0, multiple.cumsum()]
    result = np.empty((len(values), starts[-1] + 1, *values.shape[2:]), dtype=float)
    result[:, starts] = values
    j = np.where(multiple == 2)[0]
    result[:, starts[j] + 1] = 0.5 * (values[:, j] + values[:, j + 1])
    return result


def coarse_seed(folder, reference, src):
    """この試験の一段前の格子に限る。入力を補間した後にも釣り合い・相補性を解き直す。"""
    data = json.loads((folder / "source.json").read_text())
    rim = src["factors"][1][0]
    old = data["factors"]
    if (
        "weighted" not in json.loads((folder / "audit.json").read_text())
        or rim != 2 * old[1][0]
        or old[1][-1] != old[1][0]
        or tuple(old[1][1:-1]) != src["factors"][1][1:-1]
        or old[0::2] != list(src["factors"][0::2])
        or any(
            data[k] != src[k] for k in ("parent", "steps", "order", "bone_parts", "constant_MPa_mm", "first", "stop")
        )
        or data.get("lift_mm", 0.0) != src["lift_mm"]
        or data.get("uniform_lift", False) != src["uniform_lift"]
        or data.get("analytic_lift", False) != src["analytic_lift"]
        or bone_amount(data["bone_parts"], data.get("bone_blend")) != src["bone_blend"]
    ):
        raise ValueError("外縁の細分以外の条件が異なる初期値です")
    coarse = np.load(folder / "reference.npy", allow_pickle=False)
    linear = prolong(coarse, rim)
    # 曲線を再評価したときは、新設した節点の基準位置は中点に限らない。
    old_nodes = np.ones(reference.shape[1], dtype=bool)
    if src["analytic_lift"]:
        old_nodes[1:rim:2] = old_nodes[-rim::2] = False
    if linear.shape != reference.shape or not np.allclose(
        linear[:, old_nodes], reference[:, old_nodes], atol=1e-13, rtol=0
    ):
        raise ValueError("一段粗い格子で形状が異なります")
    pos = np.load(folder / "positions-weighted.npy", mmap_mode="r", allow_pickle=False)
    if pos.shape != (len(data["steps"]), *coarse.shape):
        raise ValueError("一段粗い格子の位置履歴が異なります")

    def seed(index, i, prescribed):
        with np.load(folder / f"weighted-{i}.npz", allow_pickle=False) as state:
            p = state["traction"].reshape(1, *coarse.shape[1:3])
        x = reference + prolong(pos[index] - coarse, rim) if src["analytic_lift"] else prolong(pos[index], rim)
        x[:, :, [0, -1]] = prescribed[:, :, [0, -1]]
        return x, prolong(p, rim).ravel()

    return seed


def edge_summary(x, area, load, multiplier=None):
    """荷重を受ける両縁の最外列と固定した親の最外列を区別する。"""
    if area.shape != load.shape or area.shape != (x.shape[0] - 1, x.shape[1] - 1):
        raise ValueError("主面格子と荷重が不一致です")
    r = pressure_interval(area.ravel(), load.ravel())
    rows = load.sum(1)
    if r is None:
        return {}
    j, i = divmod(r["face_id"] - 1, load.shape[1])
    size = (np.linalg.norm(x[j + 1, i] - x[j, i]) + np.linalg.norm(x[j + 1, i + 1] - x[j, i + 1])) / 2
    data = dict(
        p95_row=j,
        column=i,
        p95_ref_width_mm=size,
        rows_from_rim=min(j, len(rows) - 1 - j),
        loaded_rows=int(np.count_nonzero(rows)),
        outer_load_N=rows[0] + rows[-1],
        outer_area_mm2=area[[0, -1]].sum(),
        outer_load_fraction=(rows[0] + rows[-1]) / rows.sum(),
        outer_area_fraction=area[[0, -1]].sum() / area.sum(),
    )
    if multiplier is not None:
        q = multiplier.reshape(x.shape[:2])
        data.update(active_rim_nodes=np.count_nonzero(q[[0, -1]]), active_interior_nodes=np.count_nonzero(q[1:-1]))
    return data


def solve(ref, patch, args, face, steps, first, stop, factors, mesh, restart=None):
    d, _ = window["build"](ref, "middle", ref.case.layers, "uniform")
    original = ref.grid[:, :, first : stop + 1]
    coarse = original if args.analytic_lift else original + perturbation(original, args.lift, args.uniform)
    shift = patch.X.reshape(patch.shape) - strip["refine"](original, factors) if args.analytic_lift else None
    rows = []
    positions = np.lib.format.open_memmap(
        args.out / f"positions-{face}.npy", mode="w+", dtype=np.float64, shape=(len(steps), *patch.shape)
    )
    reactions = []
    weak = face == "weighted"
    prior = None
    if weak and args.warm_start:
        prior = np.load(args.out / "positions-penalty.npy", mmap_mode="r", allow_pickle=False)
    for index, i in enumerate(steps):
        frame = coarse + ref.displacement[i, :, :, first : stop + 1]
        seed = strip["refine"](frame, factors)
        if shift is not None:
            seed += shift
        if weak:
            initial, p0 = (seed if prior is None else prior[index]), None
            if restart is not None:
                initial, p0 = restart(index, i, seed)
            s, path = patch.mixed_solve(initial, args.constant, p0=p0)
            r, force = mixed["result"](s, ref, patch, i, first, seed)
            data = s.body
            fields = dict(traction=s.traction, gap=s.gap, area=s.area, measures=s.measures)
        else:
            data, path = patch.solve(seed, args.penalty)
            r, force = strip["measure"](patch, data, ref, i, first, seed)
            fields = dict(stiffness=patch.stiffness * args.penalty)
        positions[index] = data.x.reshape(patch.shape)
        reactions.append(force)
        q = data.pressure.reshape(*(np.array(patch.shape[1:3]) - 1), 5)
        r.update(edge_summary(patch.X.reshape(patch.shape)[0], q[:, :, 0], q[:, :, 1], fields.get("traction")))
        if r["load_N"]:
            rim = args.rim
            r.update(
                parent_outer_fraction=(q[:rim, :, 1].sum() + q[-rim:, :, 1].sum()) / r["load_N"],
                parent_outer_area_mm2=q[:rim, :, 0].sum() + q[-rim:, :, 0].sum(),
            )
        r.update(
            parent=ref.case.key,
            parent_xplt_sha256=ref.source["xplt_sha256"],
            rim=args.rim,
            lift_mm=args.lift,
            uniform_lift=args.uniform,
            analytic_lift=args.analytic_lift,
            warm_start=prior is not None,
            coarse_start=weak and restart is not None,
            center=args.center,
            depth=args.depth,
            length=args.length,
            method=face,
            constant_MPa_mm=args.constant if weak else None,
            penalty=None if weak else args.penalty,
            bone_parts=args.parts,
            bone_blend=args.bone_blend,
            order=args.order,
            iterations=len(path),
        )
        rows.append(r)
        np.savez_compressed(args.out / f"{face}-{i}.npz", pressure=data.pressure, **fields)
        print(face, i, r["angle_deg"], r["p95_MPa"], r.get("outer_load_fraction"), flush=True)
    positions.flush()
    reactions = np.asarray(reactions)
    np.save(args.out / f"reactions-{face}.npy", reactions)
    if args.poses:
        for r in rows:
            r.update(accepted=False, violations="snapshots_only")
        audit = {}
    else:
        audit = strip["history"](d, mesh, positions, reactions, rows)
        print(face, audit["checks"], flush=True)
    with (args.out / f"{face}.csv").open("x", newline="") as fp:
        writer = csv.DictWriter(fp, list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return audit


def experiment(args):
    if args.from_coarse and (args.warm_start or "weighted" not in args.method):
        raise ValueError("外縁分割の初期値は混合接触に一通りだけ指定します")
    if args.warm_start and args.method != ["penalty", "weighted"]:
        raise ValueError("ペナルティ解を初期値にするときは --method penalty weighted を指定してください")
    ref = window["read_reference"](args.parent)
    c = ref.case
    d, _ = window["build"](ref, "middle", c.layers, "uniform")
    if (
        material(d.mat.find("material[@name='central']")) != (0, 1, (6, 0.3, 144))
        or c.mu != 0
        or c.layer_spacing != "uniform"
        or float(d.contact[0].findtext("penalty")) != 21 / c.layers
        or not c.tensor_penalty
        or c.contact_points != 4
    ):
        raise ValueError("材料・接触条件が一致しません")
    first, stop = window["span_indices"](ref, "middle")
    coarse = ref.grid[:, :, first : stop + 1]
    factors = (args.depth, subdivisions(coarse.shape[1] - 1, args.rim, args.center), args.length)
    steps = strip["locate"](c, args.poses)
    mesh = None
    a = bones()[0]
    args.bone_blend = bone_amount(args.parts, args.bone_blend)
    if args.parts > 1:
        a = control(args.parts, args.bone_blend).bone
        check_intersections(a)
        mesh = (a, bones()[1])
    cls = mixed["Weak"] if "weighted" in args.method else strip["Patch"]
    reference = lifted(coarse, factors, args.lift, args.uniform, args.analytic_lift)
    patch = cls(
        coarse,
        a.vertices[a.faces],
        factors,
        order=args.order,
        radius=float(d.contact[0].findtext("search_radius")),
        reference=reference,
    )
    if len(set(args.method)) != len(args.method):
        raise ValueError("試験方式の重複")
    args.out.mkdir(parents=True, exist_ok=False)
    src = dict(
        parent=ref.source,
        factors=factors,
        steps=steps,
        grid=patch.shape,
        method=args.method,
        order=args.order,
        bone_parts=args.parts,
        bone_blend=args.bone_blend,
        constant_MPa_mm=args.constant,
        penalty=args.penalty,
        lift_mm=args.lift,
        uniform_lift=args.uniform,
        analytic_lift=args.analytic_lift,
        warm_start=args.warm_start,
        coarse_start=args.from_coarse.name if args.from_coarse else None,
        first=first,
        stop=stop,
        columns=ref.area.shape[2],
    )
    restart = coarse_seed(args.from_coarse, patch.X.reshape(patch.shape), src) if args.from_coarse else None
    with (args.out / "source.json").open("x") as fp:
        json.dump(src, fp, indent=2)
    np.save(args.out / "reference.npy", patch.X.reshape(patch.shape))
    audits = {}
    for method in args.method:
        audits[method] = solve(ref, patch, args, method, steps, first, stop, factors, mesh, restart)
    with (args.out / "audit.json").open("x") as fp:
        json.dump(audits, fp, allow_nan=False, indent=2, default=lambda v: v.item())
    if not args.poses and any(not a["checks"]["accepted"] for a in audits.values()):
        raise SystemExit("局所検査で棄却例があります")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--rim", type=int, required=True, choices=(1, 2, 4, 8, 16, 32, 64, 128))
    for name in ("center", "depth", "length"):
        p.add_argument("--" + name, type=int, default=1, choices=(1, 2, 4, 8, 16))
    p.add_argument(
        "--bone-blend", type=float, choices=(0.0, 0.5, 1.0), help="細分点で基節骨の三次補間に加える重み。0 は平面を保つ"
    )
    p.add_argument("--parts", type=int, choices=(1, 2, 4, 8), default=1)
    p.add_argument("--order", type=int, choices=(2, 4, 8), default=4)
    p.add_argument("--lift", type=float, default=0.0, help="自由縁を背側に移す量（mm）。形状の感度試験")
    p.add_argument("--analytic-lift", action="store_true", help="両縁の二次曲線を細分点で再評価する")
    p.add_argument("--uniform", action="store_true", help="同じ背側への移動を全幅に与える対照")
    p.add_argument("--constant", type=float, choices=(100, 200, 400), default=200.0)
    p.add_argument("--penalty", type=float, choices=(0.5, 1, 2, 4, 8), default=1.0)
    p.add_argument("--method", nargs="+", choices=("weighted", "penalty"), default=["weighted", "penalty"])
    p.add_argument("--warm-start", action="store_true", help="同じ姿勢のペナルティ解から混合接触の反復を始める")
    p.add_argument("--from-coarse", type=Path, help="一段粗い外縁分割の変位と圧力を初期値にする")
    p.add_argument("--poses", nargs="+", help="屈伸の保存点だけに絞る。単独検査は行わない")
    experiment(p.parse_args())


if __name__ == "__main__":
    main()
