"""自由屈伸を全保存状態で検査する。閾値は求解後の評価でのみ使用する。"""

from dataclasses import replace
from itertools import combinations

import numpy as np

from .. import jobs
from ..contact_metrics import jacobian_minimum
from ..solid import Solid
from .drive import measured_angles, measured_dip, section_tension
from .geometry import bones
from .mechanics import bone_displacement, history
from .metrics import contact, overlap_limit
from .restraints import attachment_response
from .surfaces import closest_triangles, signed, surface
from .wide import WideCase


def excursion(angles, times):
    """最大屈曲後に伸展したことを一関節ずつ時刻付きで確かめる。"""
    i = int(np.argmax(angles))
    j = i + int(np.argmin(angles[i:]))
    return dict(
        ok=bool(i < j and angles[i] >= 80 and angles[j] <= -10),
        flexion_deg=float(angles[i]),
        flexion_s=float(times[i]),
        extension_deg=float(angles[j]),
        extension_s=float(times[j]),
        final_deg=float(angles[-1]),
    )


def corner_minimum(grid):
    """全 HEX8 の各隅で、同じ隅の基準ヤコビアンに対する比をとる。"""
    # 各隅における形状関数の微分は同じ頂点から出る 3 辺で厳密に求まる。
    minimum = np.full(len(grid), np.inf)
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                layer = slice(i, i + grid.shape[1] - 1)
                width = slice(j, j + grid.shape[2] - 1)
                length = slice(k, k + grid.shape[3] - 1)
                x = np.diff(grid[:, layer, width], axis=3)
                y = np.diff(grid[:, layer, :, length], axis=2)
                z = np.diff(grid[:, :, width, length], axis=1)
                det = np.einsum("...i,...i->...", np.cross(x, y), z)
                if not np.isfinite(det).all() or np.any(det[0] <= 0):
                    raise ValueError("HEX8 の隅の基準形状または履歴が不正です")
                minimum = np.minimum(minimum, (det / det[0]).min((1, 2, 3)))
    return minimum


def clearance(a, b, *, bound=False):
    """閉じた剛体二面の交差、内包、辺間距離を調べる。"""
    v, f, _ = a
    w, g, _ = b
    if bound:
        # 離れた P1 と P3 では分離軸の投影距離が正なら、それが隙間の下限。
        direction = w.mean(0) - v.mean(0)
        direction /= np.linalg.norm(direction)
        lower = max(
            (w @ direction).min() - (v @ direction).max(), (w.min(0) - v.max(0)).max(), (v.min(0) - w.max(0)).max()
        )
        if lower > 0:
            return float(lower)
    gap = min(signed(v, w, g).min(), signed(w, v, f).min())
    if gap > 0:
        gap, _ = closest_triangles(v[f], w[g], gap)
    return float(gap)


def intersections(mesh):
    """両方向。組織の表裏、側壁、辺中点と面中心、骨の頂点も検査する。"""
    for target, (v, f, _) in mesh.items():
        lo, hi = v.min(0), v.max(0)
        blocks = {}
        for name, (_, _, p) in mesh.items():
            if name == target or (name in ("p1", "p2", "p3") and target in ("p1", "p2", "p3")):
                continue
            q = p[((p >= lo) & (p <= hi)).all(1)]
            if len(q):
                blocks[name] = q
        if not blocks:
            continue
        points = np.vstack(list(blocks.values()))
        distance = signed(points, v, f)
        near = np.flatnonzero(distance < -1e-8)
        if len(near):
            # 薄い帯の鋭角な側壁では疑似法線による内外判定を巻き数で再検査。
            distance[near] = signed(points[near], v, f, check_winding=True)
        start = 0
        for name, block in blocks.items():
            gap = float(distance[start : start + len(block)].min())
            if gap < -1e-8:
                yield tuple(sorted((name, target))), -gap
            start += len(block)


def inspect_surfaces(d, displacements, positions, series, checks):
    registered = {tuple(sorted(pair)): k for k, pair in d.pairs.items()}
    depths = {}
    gaps = {pair: [] for pair in combinations(("p1", "p2", "p3"), 2)}
    for i, u in enumerate(displacements):
        mesh = {k: surface(grid[i]) for k, grid in positions.items()}
        for bone in bones(distal=True):
            v = bone.vertices + u[d.bone_ids[bone.name] - 1]
            mesh[bone.name] = v, bone.faces, v
        for (a, b), history_mm in gaps.items():
            history_mm.append(clearance(mesh[a], mesh[b], bound=(a, b) == ("p1", "p3")))
        for pair, depth in intersections(mesh):
            if pair not in depths:
                depths[pair] = np.zeros(len(displacements))
            depths[pair][i] = max(depths[pair][i], depth)
    for (a, b), values in gaps.items():
        key = a + "_" + b + ("_lower_bound" if (a, b) == ("p1", "p3") else "")
        series[key + "_clearance_mm"] = np.array(values)
        checks[key + "_clearance"] = dict(ok=min(values) > 1e-8, min_mm=min(values))
    for pair, depth in depths.items():
        # 共有節点と数値丸め以外は、接触を設定していない組に食い込みを認めない。
        key = registered.get(pair)
        limit = overlap_limit(d, key) if key else 1e-7
        name = (key or "_".join(pair)) + "_surface"
        series[name + "_overlap_mm"] = depth
        checks[name] = dict(
            ok=bool(depth[0] <= 1e-8 and max(depth) <= limit),
            limit_mm=limit,
            max_overlap_mm=float(max(depth)),
            time_s=float(d.times[depth.argmax()]),
        )


def analyse(d, fields):
    u = fields["displacement", 0]
    a = d.angles = measured_angles(d.pieces["p2"][0], u[:, d.bone_ids["p2"] - 1])
    b, d.dip_centers, gap = measured_dip(d.pieces["p3"][0], u[:, d.bone_ids["p3"] - 1], a, axis=d.dip_axis)
    d.dip_angles = b
    pos = history(d, fields)
    checks = dict(
        pip=excursion(a, d.times),
        dip=excursion(b, d.times),
        dip_axis=dict(ok=bool(gap.max() < 2e-5), max_error_mm=float(gap.max())),
        initial=dict(ok=bool(max(abs(a[0]), abs(b[0])) < 1e-5 and not d.applied[0].any())),
    )
    # 共に伸展した区間を測定。連動の比較に角度の目標軌道を用いない。
    falling = (np.diff(a) < 0) & (np.diff(b) < 0)
    metrics = dict(
        simultaneous_extension_s=float(np.diff(d.times)[falling].sum()),
        pip_simultaneous_extension_deg=float(-np.diff(a)[falling].sum()),
        dip_simultaneous_extension_deg=float(-np.diff(b)[falling].sum()),
        max_pip_step_deg=float(abs(np.diff(a)).max()),
        max_dip_step_deg=float(abs(np.diff(b)).max()),
        soft_elements=sum(int(np.prod(np.array(s.nodes.shape) - 1)) for s in d.sheets.values()),
    )
    series = dict(pip_deg=a, dip_deg=b, dip_axis_error_mm=gap)
    for key, values in zip(("fdp", "fds_each", "central", "lateral_total"), d.applied.T, strict=True):
        series[key + "_input_N"] = values
    reference = np.vstack([p[0] for p in d.pieces.values()])
    error = 0.0
    for name, ids in d.anchors.items():
        ix = np.concatenate(ids) - 1
        error = max(error, float(abs(u[:, ix] - bone_displacement(d, name, reference[ix])).max()))
    checks["attachments"] = dict(ok=error <= 8e-6, max_error_mm=error)
    minimum = np.full(len(a), np.inf)
    for name, grid in pos.items():
        corners = series[name + "_min_corner_ratio"] = corner_minimum(grid)
        checks[name + "_corners"] = dict(
            ok=bool(corners.min() > 0),
            minimum_ratio=float(corners.min()),
            time_s=float(d.times[corners.argmin()]),
        )
        ratios = np.minimum.reduce([jacobian_minimum(layer) for layer in Solid(grid, None).layers])
        minimum = np.minimum(minimum, ratios)
        series[name + "_min_jacobian_ratio"] = ratios
        metrics[name + "_min_jacobian_ratio"] = float(ratios.min())
        if name.startswith(("fd", "band_")) or name in ("central", "terminal"):
            domain = list(d.pieces).index(name) + 1
            stress = fields["stress", domain].reshape(len(a), *(n - 1 for n in grid.shape[1:4]), 6)
            station = d.dip_axis[0] if name == "terminal" else -8.0
            series[name + "_tension_N"] = section_tension(grid, stress, station)
        if name not in ("triangle", "a3", "a4"):
            distal = name.startswith("dip_") or name in ("terminal", "fdp")
            force, moment, stretch, error = attachment_response(
                d, fields, name, centers=d.dip_centers if distal else None
            )
            series[name + "_max_end_stretch"] = stretch
            series[name + "_end_force_N"] = np.linalg.norm(force, axis=1)
            if not name.startswith(("band_", "retinaculum_", "orl_")):
                series[name + "_moment_N_mm"] = moment
            checks[name + "_energy"] = dict(ok=error < 1e-5, max_error_N_mm=error)
    series["minimum_volume_ratio"] = minimum
    checks["jacobian"] = dict(ok=bool(minimum.min() > 0), minimum_ratio=float(minimum.min()))
    contact(d, fields, series, checks, metrics, pos)
    inspect_surfaces(d, u, pos, series, checks)
    return metrics, checks, series


def run(args):
    root = args.directory
    if args.collect_only and (args.loading or args.lateral is not None or args.central is not None):
        raise ValueError("再検査の荷重履歴は保存した試行から復元します")
    if not args.collect_only:
        case = WideCase(variant=args.loading) if args.loading else WideCase()
        if args.lateral is not None:
            case = replace(case, lateral=args.lateral)
        if args.central is not None:
            case = replace(case, central=args.central)
        jobs.prepare(root, [case])
        if args.prepare_only:
            print(root / "batch.json")
            return True
        jobs.execute(root, args.solver, args.threads, args.timeout)
    batch = list(jobs.batches(root))
    if len(batch) != 1 or not isinstance(batch[0][1], WideCase):
        raise ValueError("ip-rom で作成した 1 試行のフォルダを指定してください")
    job, case, meta = batch[0]
    trial = jobs.read_trial(job, case, meta)
    out = root / "analysis"
    out.mkdir(exist_ok=True)
    jobs.save(out / "summary.json", trial.row)
    if trial.fields is not None:
        jobs.export(job, trial.deck, trial.fields, trial.series, trial.checks, args.fields)
        print(trial.checks["pip"], trial.checks["dip"])
        from .wide_view import write_html

        write_html(out / "motion.html", trial)
    print(out / "summary.json", trial.row["status"])
    return trial.row["status"] == "completed"
