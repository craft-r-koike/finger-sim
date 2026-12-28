"""支持層を分割したときの変位の寄与と、同じ位置での応力の変化を再検査する。"""

from __future__ import annotations

import argparse
import json
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip import fold, rim_depth, rim_subcells

jump = runpy.run_path(str(Path(__file__).with_name("check-pip-rim-jump.py")))
path, io = jump["path"], jump["io"]


def verified_pressure(row, bounds):
    """非接触姿勢に面圧ゼロを補わない。荷重と面積は厳密なゼロが必要。"""
    value = bounds["p2_p95_MPa"]
    pressure = dict(
        p2_load_N=float(bounds["p2_load_N"]),
        p2_area_mm2=float(row["p2_area_mm2"]),
        p2_p95_MPa=None if value in ("", None) else float(value),
    )
    path["common"]["bounds"]["verify_pressure"](row, pressure)
    if pressure["p2_p95_MPa"] is not None and not 0 < pressure["p2_p95_MPa"] < np.inf:
        raise ValueError("接触中の面圧は正の有限値が必要です")
    return pressure["p2_p95_MPa"]


def match(root, history_hash, cfg, origins):
    head = json.loads((root / "diagnostic.json").read_text())
    src = json.loads((root / "input.json").read_text())
    if (
        head.get("diagnostic_only") is not True
        or any(head[k] != v for k, v in src.items())
        or head["configuration"] != cfg
        or head["source"] != history_hash
        or head["step"] not in origins
        or head["origin"] != origins[head["step"]][0]
        or head["plan"] != worker.digest(root / "plan.npz")
        or type(head["factor"]) is not int
        or head["factor"] not in (2, 4, 8)
        or head.get("split_side") != src.get("split_side")
        or head.get("full_order") != src.get("full_order")
        or rim_depth.plan_factor(head) != rim_depth.plan_factor(src)
        or head["fine_layers"] != head["coarse_layers"] + sum(rim_depth.counts(head)) - 2
        or not all(0 <= v <= 2.0e-8 for v in src["agreement"].values())
    ):
        raise ValueError("支持層の細分前後の設定と照合記録が一致しません")
    return head, src


def verify(root, sha, info, study, m, plan, opts, eq, *, ties=None):
    src = root / "diagnostic.json"
    head = json.loads(src.read_text())
    i = info["step"]
    state = f"state-{i:03}.npz"
    files = head["files"]
    if (
        head["diagnostic_only"] is not True
        or worker.digest(src) != sha
        or any(head[k] != v for k, v in info.items())
        or head["violations"]
        or head["plan"] != plan.signature()
        or set(files) != {state, "responses.csv", "bounds.csv", "witnesses.csv", "contacts.csv", "field.json"}
        or any(worker.digest(root / f) != v for f, v in files.items())
    ):
        raise ValueError("細分時の保存ファイルまたは積分区画に不一致があります")
    (row,) = io["read"](root / "responses.csv")
    (bounds,) = io["read"](root / "bounds.csv")
    peak = head["peak"]
    field = json.loads((root / "field.json").read_text())
    n = int(row["contact_constraints"])
    x, mu, its = path["saved"](root / state, files[state], m.X, n)
    cuts = m.interpolate(study.parent[5][i])
    lower = float(bounds["envelope_lower_MPa"])
    upper = float(bounds["envelope_upper_MPa"])
    if (
        its != head["steps"]
        or int(row["step"]) != i
        or row["violations"]
        or not np.array_equal(x[m.bottom], m.X[m.bottom])
        or not np.array_equal(x[m.cut], cuts[m.cut])
        or int(row["active_constraints"]) != np.count_nonzero(mu)
        or not 0 <= float(row["residual_N"]) < 1.0e-9
        or not float(bounds["bond_min_lower_J"]) > 0
        or not lower <= upper <= lower + 0.00010001
        or not np.isclose(lower, peak["shear_MPa"], rtol=1.0e-9, atol=1.0e-8)
        or int(bounds["element"]) != peak["element"]
        or peak != field["witness"]
    ):
        raise ValueError("細分後の平衡、位置または応力と不一致があります")
    p2 = verified_pressure(row, bounds)
    metrics = dict(
        peak_MPa=peak["shear_MPa"],
        upper_MPa=upper,
        mean_MPa=float(bounds["support_mean_shear_MPa"]),
        p2_MPa=p2,
        support_energy_N_mm=float(bounds["support_energy_N_mm"]),
        min_lower_J=float(bounds["bond_min_lower_J"]),
        gp_MPa=float(bounds["support_max_shear_MPa"]),
        load_N=float(bounds["p2_load_N"]),
        energy_N_mm=float(bounds["energy_N_mm"]),
        iterations=its,
    )
    jumps = [q for f in field["faces"] for q in f["quadrature"] if q["mapping"] == "cubic" and q["order"] == 64]
    if len(jumps) != len(field["faces"]):
        raise ValueError("共有面を検査した記録が欠けています")
    metrics.update(
        max_jump_MPa=max((v["mean_MPa"] for v in jumps), default=None),
        max_net_N=max((v["net_N"] for v in jumps), default=None),
    )
    if eq:
        mount = m.mount if ties is None else ties.mount
        opt = opts | dict(layers=len(mount) - 1)
        opt.pop("audit")
        h = fold.wall_contacts(m.X, m.grid, mount, **opt)
        if ties is not None:
            ties.check_wall(h)
        if n != len(h.ids):
            raise ValueError("接触候補の数が不一致です")
        if bool(info.get("lateral_edges")) != hasattr(getattr(h, "free", h), "lateral"):
            raise ValueError("幅端同士の接触条件が異なります")
        if bool(info.get("tendon_vertices")) != hasattr(getattr(h, "free", h), "vertices"):
            raise ValueError("中央索の節点からの接触条件が違います")
        if bool(info.get("bonded_fan")) != h.bonded_fan:
            raise ValueError("厚さ辺の向きの検査条件が違います")
        if bool(info.get("transverse_support")) != h.transverse_support:
            raise ValueError("双一次面の接線方向の検査設定に不一致があります")
        if bool(info.get("shared_normals")) != (h.shared_normals is not None):
            raise ValueError("横辺を共有する面の検査設定に不一致があります")
        if bool(info.get("finite_edges")) != h.finite_edges:
            raise ValueError("横辺の検査設定に不一致があります")
        if bool(info.get("finite_ridges")) != h.finite_ridges or h.finite_ridges != ("ridge_check" in head):
            raise ValueError("有限な稜の条件が一致しません")
        if h.finite_ridges and head["ridge_check"] != fold.audit_ridges(h, x, mu):
            raise ValueError("稜と有限面での法線方向と離隔が再現できません")
        state = rim_subcells.expanded(m, plan).evaluate(x, tangent=False)
        path["common"]["bounds"]["verify_pressure"](row, m.check_contact(state))
        if ties is not None:
            metrics.update(ties.reactions(state))
            state = ties.condense(state)
        f, r = fold.errors(state, h, mu)
        use = h.eligible(x)
        gaps = h.gaps(x)
        if (
            not fold.balanced_contact(f, use, gaps, mu)
            or h.locked(x, mu)
            or not np.isclose(f, float(bounds["force_residual_N"]), atol=1.0e-11, rtol=1e-5)
            or not np.isclose(r, float(bounds["complement"]), atol=1.0e-11, rtol=1.0e-5)
        ):
            raise ValueError("反力を含めて再構成した釣り合いが不一致です")
        predicted = info.get("predict_separation", False) and root.name != "coarse"
        if predicted != ("separation" in head):
            raise ValueError("分離を使った予測の記録が不一致です")
        if predicted:
            fold.verify_separation(h, head["separation"])
            original = head["separation"]["original"]
            if original["candidates"] != n or not np.allclose(
                [original["force_N"], original["complementarity"], original["minimum"]],
                [f, r, np.min(gaps[use], initial=0)],
                atol=1e-11,
                rtol=1e-5,
            ):
                raise ValueError("全候補での再検査に不一致があります")
        metrics.update(replay_force_N=f, replay_complement=r)
    return x, peak, metrics


def meshes(study, base, head, x0):
    """片側を分けるときも両側を分けた格子に定めた積分点を使う。"""
    q = head["configuration"]
    side = head.get("split_side", "both")
    pair = (head["boundary"], head["factor"])
    settings = dict(q["configuration"]["settings"])
    settings.pop("step")
    settings.pop("first_column")
    settings.update(tendon_rule=q["rules"][0], rule=q["rules"][1], support_split=(*pair, side))
    fine = io["Contact"](study.parent, **settings)
    if not np.allclose(rim_depth.prolong(base, fine, base.X), fine.X, rtol=0, atol=1.0e-12):
        raise ValueError("細分だけで初期形状が変わっています")
    seed = rim_depth.prolong(base, fine, x0)
    extra = None
    n = rim_depth.plan_factor(head)
    if side == "both" and n == head["factor"]:
        sub = rim_subcells.partition(fine.blocks[1], seed, head["ratio"])
    else:
        full = io["Contact"](study.parent, **(settings | dict(support_split=(head["boundary"], n))))
        if head.get("full_order"):
            sub, extra, common, order = rim_depth.direct_plan(base, fine, full, x0, seed, head["ratio"])
            return settings, fine, seed, sub, common, order, extra
        sub, extra = rim_depth.common_plan(base, fine, full, x0, seed, head["ratio"])
    common, order = rim_depth.coarsen(base, fine, sub)
    return settings, fine, seed, sub, common, order, extra


def reconstruct(root, study, base, head, x0):
    settings, fine, _, sub, common, order, extra = meshes(study, base, head, x0)
    if extra != head.get("common_grid"):
        raise ValueError("両側を分割した格子との積分点の対応が不正です")
    with np.load(root / "plan.npz", allow_pickle=False) as d:
        if any(
            not np.array_equal(d[k], v)
            for k, v in dict(element=sub.element, center=sub.center, radius=sub.radius, order=order).items()
        ):
            raise ValueError("保存した積分区画が変わっています")
    return settings, fine, common, sub


def compare(root, study, base, opts, head, src, x0, eq, collect=None):
    q = head["configuration"]
    _, fine, common, sub = reconstruct(root, study, base, head, x0)
    x, a, am = verify(root / "coarse", head["coarse"], src, study, base, common, opts, eq)
    y, b, bm = verify(root / "fine", head["fine"], src, study, fine, sub, opts, eq)
    if collect is not None:
        # 共通要素へ戻すときの分割履歴により level は異なる。区画の要素・中心・半幅の全列と、
        # 両側を細分した基準格子の署名を両方照合する。
        proof = dict(
            coarse_sha=common.signature()["sha256"],
            full=head["common_grid"]["plan"] if "common_grid" in head else sub.signature(),
        )
        collect.append((head, proof, fine, y, b, bm))
    sites, motions, details, stats = rim_depth.decompose_peaks(base, fine, x, y, a, b)
    prefix = dict(
        trial=root.name,
        step=head["step"],
        angle_deg=head["origin"]["angle"],
        material=q["material"],
        boundary=head["boundary"],
        factor=head["factor"],
        bone_count=rim_depth.counts(head)[0],
        tendon_count=rim_depth.counts(head)[1],
    )

    def distance(first, second):
        return np.linalg.norm(first - second, axis=-1).max()

    def prefix_values(source, values):
        return {source + "_" + k: v for k, v in values.items()}

    position = np.linalg.norm(details[0, 0, 0]["reference_mm"] - details[0, 0, 1]["reference_mm"])
    peak_difference = b["shear_MPa"] - a["shear_MPa"]
    terms = stats["all_terms"]
    if terms and not np.isclose(
        peak_difference,
        sum(terms[label + "_MPa"] for label in ("shared", "added", "position")),
        atol=1.0e-7,
        rtol=1.0e-7,
    ):
        raise ValueError("共通節点、追加節点と最大位置の寄与が一致しません")
    row = dict(
        **prefix,
        **prefix_values("coarse", am),
        **prefix_values("fine", bm),
        common_shift_mm=distance(motions[1][0], motions[0][0]),
        added_shift_mm=distance(y, motions[1][0]),
        location_shift_mm=position,
        delta_MPa=peak_difference,
        available_orders=stats["available"],
        **terms,
    )
    rows = []
    for (i, j, k), d in details.items():
        point, left = sites[k]
        rows.append(
            dict(
                **prefix,
                shared=i,
                added=j,
                station=k,
                element=d["element"],
                s=point[0],
                width=point[1],
                depth=point[2],
                limits="".join("-" if val else "+" for val in left),
                J=d["J"],
                min_stretch=d["stretches"][-1],
                max_stretch=d["stretches"][0],
                axial_MPa=d.get("axial_MPa"),
                shear_MPa=d.get("shear_MPa"),
                energy_MPa=d.get("energy_MPa"),
            )
        )
    return row, rows


def factorial(series):
    """4 解を四つの最大位置それぞれで測る。位置は同じ要素側から取る。"""
    cases = rim_depth.side_cases(series)
    first = cases[0][0]
    prefix = dict(
        step=first["step"],
        angle_deg=first["origin"]["angle"],
        material=first["configuration"]["material"],
        boundary=first["boundary"],
        factor=first["factor"],
    )
    effects = []
    stations = []
    for key in ("peak_MPa", "mean_MPa", "gp_MPa", "support_energy_N_mm", "p2_MPa", "load_N", "min_lower_J"):
        values = [m[key] for _, _, _, _, _, m in cases]
        if all(v is None for v in values):
            continue
        if any(v is None for v in values):
            raise ValueError("4 解のうち一部が非接触です")
        upper = [m["upper_MPa"] for _, _, _, _, _, m in cases] if key == "peak_MPa" else None
        effects.append(dict(**prefix, quantity=key, **rim_depth.side_effects(values, upper)))
    for index, (_, _, m, _, p, _) in enumerate(cases):
        q, left = rim_depth.site(m, p)
        reference = None
        data = []
        for other, (_, _, g, y, _, bounds) in enumerate(cases):
            d = rim_depth.field(g, y, q, left)
            if (
                d["J"] <= 0
                or d["shear_MPa"] > bounds["upper_MPa"] + 1e-7
                or index == other
                and not np.isclose(d["shear_MPa"], p["shear_MPa"], rtol=2e-8, atol=2e-8)
            ):
                raise ValueError("同じ材料位置の応力または体積比が不一致です")
            if reference is None:
                reference = d["reference_mm"]
            elif not np.allclose(d["reference_mm"], reference, atol=1e-12, rtol=0):
                raise ValueError("最大点の材料座標に対応する初期位置が変わりました")
            data.append(d)
            stations.append(
                dict(
                    **prefix,
                    site=rim_depth.SIDE_ORDER[index],
                    case=rim_depth.SIDE_ORDER[other],
                    s=q[0],
                    width=q[1],
                    depth=q[2],
                    limits="".join("-" if val else "+" for val in left),
                    element=d["element"],
                    J=d["J"],
                    min_stretch=d["stretches"][-1],
                    axial_MPa=d["axial_MPa"],
                    shear_MPa=d["shear_MPa"],
                    energy_MPa=d["energy_MPa"],
                )
            )
        for field in ("shear_MPa", "J", "energy_MPa"):
            effects.append(
                dict(
                    **prefix,
                    quantity=rim_depth.SIDE_ORDER[index] + "_site_" + field,
                    **rim_depth.side_effects([d[field] for d in data]),
                )
            )
    return effects, stations


def run(a):
    collected = None
    if a.same_plan and not a.levels:
        raise ValueError("積分配置の照合は --levels と併用してください")
    if a.levels:
        if a.sides or not a.equilibrium:
            raise ValueError("細分段階の比較には両側を細分した平衡解の再検査が必要です")
        collected = []
    if a.sides:
        if len(a.series) != 4 or not a.equilibrium:
            raise ValueError("同一姿勢の4組合せと釣り合いの再検査が必要です")
        collected = []
    base, h, opts, _, _, _, cfg, frames, study = jump["history"](a, with_study=True)
    origins = {i: (row, x) for i, _, _, row, x, _ in frames}
    del h, frames
    src = worker.digest(a.history / "diagnostic.json")
    summary, rows = [], []
    hashes = {}
    for root in a.series:
        if root.name in hashes:
            raise ValueError("試行名が重複しています")
        head, fields = match(root, src, cfg, origins)
        data, stations = compare(
            root, study, base, opts, head, fields, origins[head["step"]][1], a.equilibrium, collected
        )
        summary.append(data)
        rows.extend(stations)
        hashes[root.name] = worker.digest(root / "diagnostic.json")
        print(
            root.name,
            data["delta_MPa"],
            data["available_orders"],
            *[data.get(k + "_MPa") for k in ("shared", "added", "position")],
            flush=True,
        )
    if a.levels:
        rim_depth.same_integration(collected, a.same_plan)
        track = rim_depth.track_maxima(collected)
    if a.sides:
        effects, probes = factorial(collected)
    a.out.mkdir(parents=True)
    if a.levels:
        io["write"](a.out / "levels.csv", track)
    if a.sides:
        io["write"](a.out / "effects.csv", effects)
        io["write"](a.out / "probes.csv", probes)
    io["write"](a.out / "summary.csv", summary)
    io["write"](a.out / "stations.csv", rows)
    files = {f.name: worker.digest(f) for f in a.out.iterdir()}
    jobs.save(
        a.out / "diagnostic.json",
        dict(diagnostic_only=True, equilibrium=a.equilibrium, history=src, sources=hashes, files=files),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("study", type=Path)
    p.add_argument("--case", nargs=3, action="append", metavar=("BASE", "WALL", "VERIFIED"), type=Path, required=True)
    p.add_argument("--history", type=Path, required=True)
    p.add_argument("--series", nargs="+", type=Path, required=True)
    p.add_argument("--equilibrium", action="store_true", help="同一の積分位置と反力で釣り合いと接触を再構成する")
    p.add_argument("--same-plan", action="store_true", help="全ての細分段階で積分区画が同じことを要求する")
    p.add_argument("--levels", action="store_true", help="連続する細分段階の間で最大点を追い、せん断成分を照合する")
    p.add_argument("--sides", action="store_true", help="同一積分点で骨側・腱側の分割を変えた4試行の寄与を比較する")
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
