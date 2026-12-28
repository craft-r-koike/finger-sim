"""P01 の時系列と、ソルバの正常終了とは独立の力学的な棄却条件。"""

from __future__ import annotations

from copy import copy

import numpy as np

from .. import xplt
from ..contact_metrics import _volume_rule
from ..solid import Solid
from .mechanics import balance, history, norm, tissue, tissue_inertia, vector
from .surfaces import penetration, swept, validate_assembly


def last_distortion(positions):
    """最後に保存できた平衡姿勢で最も体積比が小さい要素を記録する。"""
    worst = {}
    for name, grid in positions.items():
        for k, layer in enumerate(Solid(grid, None).layers):
            for _, _, _, dv in _volume_rule(layer):
                ratio = dv[-1] / dv[0]
                j, i = np.unravel_index(ratio.argmin(), ratio.shape)
                if not worst or ratio[j, i] < worst["minimum_volume_ratio"]:
                    worst = dict(
                        minimum_volume_ratio=float(ratio[j, i]),
                        tissue=name,
                        layer_row_column=[k, int(j), int(i)],
                    )
    return worst


def winding_targets(case):
    """細分した閉曲面。符号の照合は貫入の判定前に行い、超過の有無で対象を変えない。"""
    if case.volar and (case.layer_spacing == "graded" or case.layers >= 16):
        return {name: [] for name in ("fdp", "fds_radial", "fds_ulnar", "a3")}
    if not case.volar and case.layers >= 16:
        names = ["central", "band_radial", "band_ulnar", "triangle", "retinaculum_radial", "retinaculum_ulnar"]
        if case.support_layers:
            names.append("interface")
        return {name: [] for name in names}
    if case.fds_edge_factor > 1:
        return {"fds_radial": [], "fds_ulnar": []}
    return None


def interrupted(deck, path, converged):
    """未完了でも、最後の収束姿勢と最初の貫入超過は別に記録する。比較系列を作らない。"""
    times = xplt.saved_times(path)
    if len(times) != len(converged) + 1 or not np.allclose(times, [0, *converged], rtol=5e-6, atol=1e-10):
        raise ValueError("最終収束状態とログが不一致")
    if len(times) < 2 or times[-1] > deck.case.times[-1] + 1e-6:
        raise ValueError("収束状態の時刻が範囲外です")
    fields = xplt.read(path, times, deck=deck)
    subset = copy(deck)
    # XPLT の時刻は単精度。指定された増分と一致するものだけ入力の時刻に戻す。
    exact = {float(np.float32(v)): v for v in deck.case.times}
    subset.set_steps(np.array([exact.get(v, v) for v in times]), np.arange(len(times)))
    positions = history(subset, fields, with_support=True)
    proof = winding_targets(deck.case)
    result, _, overlap = penetration(subset, positions, interrupted=True, winding=proof)
    worst = max(result["last_pairs"].items(), key=lambda p: p[1]["mm"] / p[1]["limit_mm"], default=(None, {}))
    return dict(
        converged_steps=len(converged),
        angle_deg=float(subset.angles[-1]),
        overlap_fraction=float(overlap[-1]),
        pair=worst[0],
        overlap_mm=worst[1].get("mm"),
        limit_mm=worst[1].get("limit_mm"),
        xyz_mm=worst[1].get("xyz_mm"),
        first_excess=result["first_excess"],
        **({"winding": proof} if proof is not None else {}),
        **last_distortion({k: v[[0, -1]] for k, v in positions.items()}),
    )


def percentile95(load, area):
    """接触した面の平均圧を現在接触面積で重み付け。離隔時は未定義。"""
    pressure = np.divide(load, area, out=np.zeros_like(load, dtype=float), where=area > 0)
    result = np.full(len(area), np.nan)
    for i in range(len(result)):
        active = area[i] > 0
        if active.any():
            p, w = pressure[i, active], area[i, active]
            order = p.argsort()
            c = np.cumsum(w[order])
            result[i] = p[order[np.searchsorted(c, 0.95 * c[-1])]]
    return result


def onset(angle, force):
    """続く二状態で 1 mN を超える最初の区間。接触なしと、始めから接触中を区別。"""
    active = force > 0.001
    starts = np.flatnonzero(active[1:] & active[:-1])
    if not len(starts):
        return None
    i = int(starts[0])
    return [float(angle[max(0, i - 1)]), float(angle[i])]


def overlap_limit(d, name):
    if getattr(d, "pairs", None) and name in d.pairs:
        return 0.05 * min(1.0, *(d.sheets[k].h for k in d.pairs[name] if k in d.sheets))
    if name.startswith("orl_"):
        return 0.05 * d.sheets["retinaculum_radial"].h
    if name.startswith("dip_plate_"):
        return 0.05 * d.sheets["dip_plate"].h
    if name.startswith("dip_collateral_"):
        return 0.05 * d.sheets["dip_collateral_radial"].h
    if name in ("fdp_p2", "fdp_p3", "terminal_p3"):
        return min(0.05, 0.05 * d.sheets[name.split("_")[0]].h)
    if name.startswith("plate_"):
        return 0.05 * d.sheets["volar_plate"].h
    if name.startswith("collateral_"):
        h = d.sheets["collateral_radial"].h
        return 0.05 * (min(h, d.sheets["retinaculum_radial"].h) if name == "collateral_retinaculum" else h)
    if name == "fdp_a3":
        return 0.05 * d.sheets["a3"].h
    if name.startswith("fds"):
        return 0.05 * d.sheets["fds_radial"].h
    if d.case.reverse:
        return 0.05 * min(s.h for s in d.sheets.values())
    dorsal = getattr(d, "dorsal_sheets", d.sheets)
    return np.concatenate([np.full(s.surface().size // 4, min(0.05, 0.05 * s.h)) for s in dorsal.values()])


def through_forces(sheet, fields, grid):
    """FDP の対応する両面節点で、厚み方向に押す力を正に揃える。単位は N。

    シェルでは独立した表裏の接触出力、立体では同じ材料列の両端を使う。
    摩擦を含む節点力の投影で、積分点の面圧とは異なる。
    """
    t = grid[:, -1] - grid[:, 0]
    h = norm(t, axis=-1, keepdims=True)
    if not np.isfinite(h).all() or np.any(h <= 0):
        raise ValueError("FDP の表裏の対応が失われました")
    t /= h
    top = fields["fs front contact", 0][:, sheet.nodes[-1] - 1]
    bottom = fields["fs front contact" if sheet.solid else "fs back contact", 0][:, sheet.nodes[0] - 1]
    return np.stack([-np.sum(t * top, axis=-1), np.sum(t * bottom, axis=-1)], axis=1)


def weighted_slip(weighted_steps, total, start):
    """増分ごとに接触中の法線荷重で平均。予荷重中は累積値を表示しない。"""
    ds = np.divide(weighted_steps.sum(1), total, out=np.zeros_like(total, dtype=float), where=total > 0)
    distance = ds.cumsum()
    return ds, distance - distance[np.minimum(np.arange(len(total)), start)]


def paired_totals(first, second, mu, limit):
    """両側に記録した同一の標本。反対向きの x 成分と、載せ替えで不変の総量を検査。"""
    if first.keys() != second.keys():
        raise ValueError("両面の積分量が揃っていません")
    for key, x in first.items():
        y = second[key]
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            return False
        if key in ("peak overlap", "peak pressure"):
            a, b = x.max(1), y.max(1)
        else:
            a, b = x.sum(1), y.sum(1)
            if key == "normal slip x":
                b = -b
        if not np.allclose(a, b, rtol=2e-6, atol=1e-8):
            return False
    f, a, p, g, t, s, w = (
        second[k]
        for k in (
            "normal load",
            "contact area",
            "peak pressure",
            "peak overlap",
            "shear load",
            "normal slip",
            "friction loss",
        )
    )
    return bool(
        all(x.min() >= -1e-10 for x in (f, a, p, g, t, s, w))
        and g.max() <= limit
        and np.max(t - mu * f) <= 1e-7
        and np.max(w - mu * s) <= 1e-8
        and not np.any((t == 0) & (w > 1e-10))
        and not np.any((f == 0) & (s > 0))
        and np.max(f - a * p) <= 1e-7
        and ("normal slip x" not in second or np.all(abs(second["normal slip x"]) <= s * (1 + 2e-6) + 1e-10))
    )


def contact(d, f, s, checks, metrics, positions):
    count = len(d.times)
    start = d.base_indices[d.case.preload]
    tip = d.angles.argmax()
    free = d.case.test in {"PIP-free", "IP-ROM"}
    # 自由運動では最大角を境に一度だけ反転するとは限らない。
    branches = {"motion": slice(None)} if free else {"flexion": slice(start, tip + 1), "extension": slice(tip, None)}
    loss_total = []
    for j, name in enumerate(d.contacts):
        group = 2 * j + 1
        size = len(d.mesh.findall("Surface")[2 * j])
        mu = float(d.contact[j].findtext("fric_coeff"))

        def values(key, domain=group, size=size):
            arr = f["fs " + key, domain]
            if arr.shape != (count, size, 1):
                raise ValueError(f"{key} の接触要素数が不正です")
            return arr[:, :, 0].astype(float)

        load = values("normal load")
        shear = values("shear load")
        gap = values("peak overlap")
        slip = values("normal slip")
        loss = values("friction loss")
        area = values("contact area")
        pressure = values("peak pressure")
        primary = f["contact force", group][:, 0].astype(float)
        other = f["contact force", group + 1][:, 0].astype(float)
        ratio = float((gap / overlap_limit(d, name)).max())
        residual = float(norm(primary + other, axis=1).max())
        limits = {
            "action_reaction": residual <= 1e-6,
            "overlap": ratio <= 1,
            "nonnegative": all(x.min() >= -1e-10 for x in (load, shear, gap, slip, loss, area, pressure)),
            "friction": np.max(shear - mu * load) <= 1e-7,
            "dissipation": np.max(loss - mu * slip) <= 1e-8 and not np.any((shear == 0) & (loss > 1e-10)),
            "support": not np.any((load == 0) & (slip > 0)) and np.max(load - area * pressure) <= 1e-7,
            "resultant": np.all(norm(primary, axis=1) <= np.hypot(1, mu) * load.sum(1) + 1e-6),
        }
        if d.case.paired_contact and name != "fds_p2":
            first = {
                "normal load": load,
                "shear load": shear,
                "peak overlap": gap,
                "normal slip": slip,
                "friction loss": loss,
                "contact area": area,
                "peak pressure": pressure,
            }
            if d.case.slip_x:
                first["normal slip x"] = values("normal slip x")
            side = len(d.mesh.findall("Surface")[2 * j + 1])
            second = {k: values(k, group + 1, side) for k in first}
            limits["paired_totals"] = paired_totals(first, second, mu, overlap_limit(d, name))
            # 二組を足し合わせない。元の P95 は引き続き主面の現在面積から求める。
            s[name + "_secondary_p95_MPa"] = percentile95(second["normal load"], second["contact area"])
        resultant = norm(primary, axis=1)
        s[name + "_resultant_N"] = resultant
        vector(s, name + "_force", other if d.case.reverse and name != "fds_p2" else primary, "N")
        total = load.sum(1)
        ds, path = weighted_slip(slip, total, start)
        s[name + "_slip_step_mm"] = ds
        s[name + "_slip_mm"] = path
        if d.case.slip_x and name != "fds_p2":
            # R5 の m_fsSlip は主面から相手面の移動を引いた相対接線変位。
            # 基準では FDS と A3 が主面。出力は常に FDP の相手に対する移動に揃える。
            signed = values("normal slip x") * (1 if d.case.reverse else -1)
            component, displacement = weighted_slip(signed, total, start)
            limits["x_component"] = bool(
                np.all(abs(signed) <= slip * (1 + 2e-6) + 1e-10) and np.all(abs(component) <= ds * (1 + 2e-6) + 1e-8)
            )
            s[name + "_slip_x_step_mm"] = component
            s[name + "_slip_x_mm"] = displacement
            metrics[name + "_slip_x_flexion_mm"] = float(displacement[tip])
            metrics[name + "_slip_x_extension_mm"] = float(displacement[-1] - displacement[tip])
        checks[name + "_contact"] = dict(
            ok=all(limits.values()),
            failed=[k for k, v in limits.items() if not v],
            residual_N=residual,
            gap_fraction=ratio,
            peak_overlap_mm=float(gap.max()),
            onset_deg={k: onset(d.angles[mask], resultant[mask]) for k, mask in branches.items()},
        )
        s[name + "_normal_N"] = total
        s[name + "_shear_N"] = shear.sum(1)
        s[name + "_area_mm2"] = area.sum(1)
        s[name + "_p95_MPa"] = percentile95(load, area)
        s[name + "_gp_peak_MPa"] = pressure.max(1)
        s[name + "_gp_overlap_mm"] = gap.max(1)
        s[name + "_friction_N_mm"] = np.cumsum(loss.sum(1))
        loss_total.append(loss.sum())
        metrics[name + "_peak_load_N"] = float(total.max())
        metrics[name + "_cycle_slip_mm"] = float(path[-1])
        if free:
            delta = np.diff(d.angles, prepend=d.angles[0])
            metrics[name + "_flexion_slip_mm"] = float(ds[delta > 0].sum())
            metrics[name + "_extension_slip_mm"] = float(ds[delta < 0].sum())
        else:
            metrics[name + "_flexion_slip_mm"] = float(path[tip])
            metrics[name + "_extension_slip_mm"] = float(path[-1] - path[tip])
        metrics[name + "_peak_area_mm2"] = float(area.sum(1).max())
        metrics[name + "_peak_pressure_MPa"] = float(pressure.max())
        if name.endswith("_dorsal") and not d.case.reverse:
            offset = 0
            for k, sheet in getattr(d, "dorsal_sheets", d.sheets).items():
                n = sheet.surface().size // 4
                s[k + "_" + name[:2] + "_normal_N"] = load[:, offset : offset + n].sum(1)
                s[k + "_" + name[:2] + "_area_mm2"] = area[:, offset : offset + n].sum(1)
                offset += n
    metrics["friction_N_mm"] = float(sum(loss_total))
    if "fdp" in d.sheets:
        push = through_forces(d.sheets["fdp"], f, positions["fdp"])
        shared = (push[:, :, 1:-1, 1:-1] > 1e-6).all(axis=1)
        count = s["fdp_double_contact_nodes"] = shared.sum((1, 2))
        metrics["peak_double_contact_nodes"] = int(count.max())
        metrics["double_contact_cycle_states"] = int(np.count_nonzero(count[d.base_indices[d.case.preload :]]))


def analyse(deck, fields):
    c = deck.case
    first = deck.base_indices[c.preload]
    peak = int(np.argmax(deck.angles))
    state = np.arange(len(deck.times))
    series = {
        "angle_deg": deck.angles,
        "phase": np.where(state < first, 0, np.where(state <= peak, 1, 2)),
        "mandatory": np.isin(state, deck.base_indices).astype(int),
        "applied_N": deck.forces,
    }
    checks = {"assembly": {"ok": True, "min_distances_mm": validate_assembly(deck)}}
    metrics = {}
    positions = history(deck, fields, with_support=True)
    inertias = {k: tissue_inertia(x, deck.times) for k, x in positions.items()} if c.dynamic else {}
    tissue(deck, fields, positions, series, checks, inertias)
    contact(deck, fields, series, checks, metrics, positions)
    balance(deck, fields, positions, series, checks, inertias)
    proof = winding_targets(c)
    result, mm, fraction = penetration(deck, positions, winding=proof)
    checks["surface_overlap"] = result
    checks["between_steps"] = swept(deck, positions, winding=proof)
    if proof is not None:
        # 保存点と増分内の判定に対して巻き数と 3 方向の半直線の根拠を残す。
        checks["surface_overlap"]["winding"] = proof
    series["surface_overlap_mm"] = mm
    series["surface_overlap_fraction"] = fraction
    metrics.update(
        minimum_volume_ratio=checks["jacobian"]["minimum_ratio"],
        max_overlap_mm=float(mm.max()),
        max_overlap_fraction=float(fraction.max()),
        force_residual_N=float(series["force_residual_N"].max()),
        moment_residual_N_mm=float(series["moment_residual_N_mm"].max()),
        max_work_error_N_mm=checks["work_balance"]["peak_N_mm"],
        work_variation_N_mm=checks["work_balance"]["variation_N_mm"],
    )
    for key, values in series.items():
        if len(values) != len(deck.times) or np.isinf(values).any():
            raise ValueError(f"不正な時系列 {key}")
        if key.endswith(("_tension_N", "_fiber_strain", "_holding_N_mm")) or key == "holding_N_mm":
            if np.isfinite(values).any():
                metrics["peak_abs_" + key] = float(np.nanmax(abs(values)))
    if c.volar:
        for key in (
            "a3_strain",
            "a3_inside_strain",
            "a3_outside_strain",
            "a3_extension_mm",
            "a3_centerline_extension_mm",
            "a3_centerline_strain",
            "a3_index_mean_extension_mm",
        ):
            x = series[key]
            at = first + int(np.argmax(x[first:]))
            metrics[key + "_peak"] = float(x[at])
            metrics[key + "_peak_angle_deg"] = float(deck.angles[at])
            metrics[key + "_peak_phase"] = int(series["phase"][at])
            metrics[key + "_at_max_angle"] = float(x[peak])
            metrics[key + "_change"] = float(x[peak] - x[first])
    else:
        for side in ("radial", "ulnar"):
            for axis in "yz":
                k = f"band_{side}_section_{axis}_mm"
                if np.isfinite(series[k][[first, peak]]).all():
                    metrics[k + "_change"] = float(series[k][peak] - series[k][first])
    return metrics, checks, series
