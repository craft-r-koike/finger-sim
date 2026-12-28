"""要素全体の体積比で棄却した自由壁の試行。該当頂点近くの積分だけを変えて再検査する。"""

from __future__ import annotations

import argparse
import json
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip import fold, rim_depth, rim_extent, rim_jump, rim_subcells, volume

contour = runpy.run_path(str(Path(__file__).with_name("check-pip-rim-contour.py")))
depth, layers, jump, path, io = (contour[k] for k in ("depth", "layers", "jump", "path", "io"))


def rejected(root, study, m, opts, plan, source, history, check, i):
    """反転した解は診断値と分割位置を決めるためだけに使い、変形や反力は内挿しない。"""
    d = root / "resampled-rejected"
    name = f"state-{i:03}.npz"
    src = json.loads((root / "input.json").read_text())
    report = json.loads((root / "resampled-rejected.json").read_text())
    if (
        report.get("diagnostic_only") is not True
        or report["phase"] != "review"
        or report["violations"] != ["bond_min_lower_J"]
        or report["input_sha"] != worker.digest(root / "input.json")
        or report["plan"] != plan.signature()
        or set(report["files"]) != {"responses.csv", name}
        or worker.digest(d / "responses.csv") != report["files"]["responses.csv"]
        or src["change"] != check
        or src["source"] != source
        or src["history"] != history
        or src["step"] != i
        or src["resampled_shape_depth"] != 0
    ):
        raise ValueError("壁形状と反転した試行の照合に不一致があります")
    kw = dict(opts)
    kw.pop("audit")
    h = fold.wall_contacts(m.X, m.grid, m.mount, **kw)
    x, mu, n = path["saved"](d / name, report["files"][name], m.X, len(h.ids))
    state = rim_subcells.expanded(m, plan).evaluate(x, tangent=False)
    f, r = fold.errors(state, h, mu)
    if (
        n != report["steps"]
        or not np.array_equal(x[m.bottom], m.X[m.bottom])
        or not np.array_equal(x[m.cut], m.interpolate(study.parent[5][i])[m.cut])
        or not fold.balanced_contact(f, h.eligible(x), h.gaps(x), mu)
        or h.locked(x, mu)
        or not np.isclose(f, report["metrics"]["residual_N"], rtol=1.0e-5, atol=1.0e-11)
    ):
        raise ValueError("棄却した試行の境界条件と力残差を再現できません")
    g = m.blocks[1]
    a, b = (volume.determinants(v)[0] for v in (g.reference, x[g.cells]))
    minimum = volume.bound(a, b)
    if not minimum.upper <= 0 or not np.all(np.isin(minimum.location, (0, 1))):
        raise ValueError("支持層の頂点で反転を確認できません")
    _, gp, _, _ = rim_extent.samples(g, x, plan, [0.1])
    q, _, ids, left = rim_jump.positions(rim_jump.knots(m), int(minimum.index), minimum.location)
    ref = report["metrics"]
    if not np.allclose(
        [minimum.lower, minimum.upper, *q],
        [ref["bond_min_lower_J"], ref["bond_min_upper_J"], ref["bond_from_rim"], ref["bond_across"], ref["bond_depth"]],
        atol=1.0e-12,
        rtol=1.0e-10,
    ):
        raise ValueError("棄却記録の位置が変わりました")
    # 異なる側から取った極限は、位置が同じでも体積比が違う。負の J に対する応力は評価しない。
    corners = b[:, ::2, ::2, ::2] / a[:, ::2, ::2, ::2]
    points = corners[(ids, *left.astype(int).T)]
    if np.min(points) != minimum.upper:
        raise ValueError("最小値を与える頂点が一致しません")
    audit = dict(
        force_N=f,
        complementarity=r,
        element=minimum.index + 1,
        minimum_J=minimum.upper,
        gauss_min_J=gp,
        nonpositive_corners=int((corners <= 0).sum()),
        q=q.tolist(),
        neighbors=(ids + 1).tolist(),
        vertex=left.astype(int).tolist(),
        ratios=points.tolist(),
    )
    return audit, ids, left, q, x


def solve(study, m, opt, plan, x, mu, info, dest, verbose):
    kw = dict(opt)
    kw.pop("audit")
    h = fold.wall_contacts(m.X, m.grid, m.mount, **kw)
    sig = depth["details"](study, m, h, opt, plan, x.copy(), mu.copy(), info, dest, verbose)
    del h
    return layers["verify"](dest, sig, info, study, m, plan, opt, True), sig


def compare(a, study, models, opt, plan, verified, ids, left, rejected_x):
    """合格した配置でのみ積分を交換。棄却配置は距離・J だけの対照とする。"""
    plans = {0: plan}
    folders = {}
    inputs = {}
    i = verified["step"]
    name = f"state-{i:03}.npz"
    for root in a.compare:
        header = json.loads((root / "diagnostic.json").read_text())
        info = json.loads((root / "input.json").read_text())
        level = info["level"]
        if level in plans or header["diagnostic_only"] is not True:
            raise ValueError("積分分割の重複または不正な種類です")
        current = rim_subcells.refine_vertices(plan, ids, left, level)
        if (
            set(header["files"]) != {"input.json", "summary.csv", "stations.csv", "probes.csv"}
            or any(worker.digest(root / f) != s for f, s in header["files"].items())
            or any(header[k] != v for k, v in info.items())
            or info["vertex_plan"] != current.signature()
            or any(info[k] != v for k, v in verified.items() if k != "witness")
        ):
            raise ValueError("頂点を分割した試行の入力と再計算の条件に不一致があります")
        for k, v in verified["witness"].items():
            if not np.allclose(info["witness"][k], v, atol=1e-12, rtol=1e-10):
                raise ValueError("棄却した解の再現値が一致しません")
        folders[level] = (root, info, header)
        inputs[root.name] = worker.digest(root / "diagnostic.json")
        plans[level] = current
    if len(folders) != len(inputs) or len(folders) < 2:
        raise ValueError("異なる名前を持つ複数の分割深さを指定してください")
    rows = []
    sites = []
    g = models["resampled"].blocks[1]
    eid = verified["witness"]["element"] - 1
    side = left[np.flatnonzero(ids == eid).item()]
    vertices = g.cells[eid]
    kw = dict(opt)
    kw.pop("audit")
    for label, m in models.items():
        contact = fold.wall_contacts(m.X, m.grid, m.mount, **kw)
        for level in sorted(folders, reverse=True):
            root, info, header = folders[level]
            d = root / label
            x, p, results = layers["verify"](d, header[label], info, study, m, plans[level], opt, True)
            key = json.loads((d / "diagnostic.json").read_text())["files"][name]
            saved, mu, _ = path["saved"](d / name, key, m.X, len(contact.ids))
            if not np.array_equal(x, saved):
                raise ValueError("検算した配置が変わりました")
            if level == max(plans):
                last = x
            if label == "resampled":
                delta = rim_extent.corner_changes(g.reference[eid], rejected_x[vertices], x[vertices], side)
                if not np.isclose(delta["after_J"], results["min_lower_J"], rtol=1e-9, atol=1e-11):
                    raise ValueError("反転した頂点と現在の最小 J が対応しません")
                sites.append(
                    dict(
                        level=level,
                        element=eid + 1,
                        max_change_mm=np.linalg.norm(x - rejected_x, axis=1).max(),
                        corner_cell_change_mm=np.linalg.norm(x[vertices] - rejected_x[vertices], axis=1).max(),
                        **delta,
                    )
                )
            row = dict(
                case=label,
                level=level,
                reference_level=max(plans),
                max_to_last_mm=np.linalg.norm(x - last, axis=1).max(),
                regions=len(plans[level].element),
                peak_element=p["element"],
                **results,
            )
            own = rim_subcells.expanded(m, plans[level]).evaluate(x, tangent=False)
            at = own.free
            for kind, density in (("base", plan), ("last", plans[max(plans)])):
                other = rim_subcells.expanded(m, density).evaluate(x, tangent=False)
                residual, comp = fold.errors(other, contact, mu)
                delta = other.internal - own.internal
                worst = int(np.argmax(np.linalg.norm(delta, axis=1)))
                if (
                    not np.array_equal(at, other.free)
                    or not np.array_equal(other.contact, own.contact)
                    or abs(comp - results["replay_complement"]) > 1e-12
                    or abs(np.linalg.norm(delta[at]) - residual) > results["replay_force_N"] + 1e-12
                ):
                    raise ValueError("固定した変形で内力以外の項が変化しました")
                row[kind + "_residual_N"] = residual
                row[kind + "_force_change_N"] = np.linalg.norm(delta[at])
                row[kind + "_max_node"] = worst + 1
                row[kind + "_maximum_N"] = np.linalg.norm(delta[worst])
            if level == max(plans) and row["last_force_change_N"] > 1e-12:
                raise ValueError("同じ積分区画で内力が一致しません")
            print(
                label, level, row["replay_force_N"], row["base_force_change_N"], row["last_force_change_N"], flush=True
            )
            rows.append(row)
    a.out.mkdir(parents=True)
    io["write"](a.out / "transfer.csv", rows)
    io["write"](a.out / "motions.csv", sites)
    jobs.save(
        a.out / "diagnostic.json",
        dict(
            diagnostic_only=True, **verified, inputs=inputs, files={d.name: worker.digest(d) for d in a.out.iterdir()}
        ),
    )


def run(a):
    base, h, opts, _, _, _, cfg, frames, study = jump["history"](a, with_study=True)
    origins = {i: (row, x) for i, _, _, row, x, _ in frames}
    del h, frames
    src = worker.digest(a.history / "diagnostic.json")
    head, record = layers["match"](a.depth, src, cfg, origins)
    i = head["step"]
    settings, old, _, plan = layers["reconstruct"](a.depth, study, base, head, origins[i][1])
    x, _, _ = layers["verify"](a.depth / "fine", head["fine"], record, study, old, plan, opts, True)
    source = worker.digest(a.depth / "diagnostic.json")
    new = io["Contact"](study.parent, **(settings | dict(shape_depth=0)))
    check = contour["same_grid"](base, old, new)
    opt = opts | dict(layers=len(new.mount) - 1)
    witness, ids, left, q, rejected_x = rejected(a.rejected, study, new, opt, plan, source, src, check, i)
    print("negative", witness, flush=True)
    if a.inversion:
        g = new.blocks[1]
        ref, cur = g.reference, rejected_x[g.cells]
        inverted = rim_extent.inverted(ref, cur, rtol=0.001)
        ratios = [rim_extent.corner_ratio(ref[k], cur[k], v) for k, v in zip(ids, left, strict=True)]
        if min(ratios) >= 0 or not np.allclose([float(v) for v in ratios], witness["ratios"], rtol=2e-11, atol=1e-13):
            raise ValueError("有理数で求めた体積比に不一致があります")
        elements = np.flatnonzero(inverted.reference[:, 1] > 0)
        a.out.mkdir(parents=True)
        lower, upper = inverted.reference.sum(0)
        if lower <= 0 or lower < 0.999 * upper:
            raise ValueError("反転した材積を判別できません")
        rows = [
            dict(
                element=k + 1,
                lower_mm3=inverted.reference[k, 0],
                upper_mm3=inverted.reference[k, 1],
                total_mm3=g.volume[k].sum(),
            )
            for k in elements
        ]
        io["write"](a.out / "inverted.csv", rows)
        jobs.save(
            a.out / "diagnostic.json",
            dict(
                diagnostic_only=True,
                accepted=False,
                witness=witness,
                history=src,
                source=source,
                step=i,
                angle_deg=head["origin"]["angle"],
                rejected=worker.digest(a.rejected / "resampled-rejected.json"),
                ratios=[str(r) for r in ratios],
                lower_mm3=lower,
                upper_mm3=upper,
                boxes=inverted.boxes,
                level=inverted.level,
                files={"inverted.csv": worker.digest(a.out / "inverted.csv")},
            ),
        )
        print(
            "inverted", i, min(map(float, ratios)), len(rows), lower, upper, inverted.boxes, inverted.level, flush=True
        )
        return
    info = dict(
        configuration=cfg,
        history=src,
        source=source,
        step=i,
        origin=head["origin"],
        boundary=head["boundary"],
        factor=head["factor"],
        witness=witness,
        change=check,
        rejected=worker.digest(a.rejected / "resampled-rejected.json"),
        old_plan=plan.signature(),
    )
    if a.compare:
        compare(a, study, {"fixed": old, "resampled": new}, opt, plan, info, ids, left, rejected_x)
        return
    del rejected_x
    updated = rim_subcells.refine_vertices(plan, ids, left, a.level)
    info.update(
        level=a.level,
        vertex_plan=updated.signature(),
        predict_separation=a.predict_separation,
        energy_predictor=a.energy_predictor,
    )
    folder = a.depth / "fine"
    name = f"state-{i:03}.npz"
    files = json.loads((folder / "diagnostic.json").read_text())["files"]
    (row,) = io["read"](folder / "responses.csv")
    saved, mu, _ = path["saved"](folder / name, files[name], old.X, int(row["contact_constraints"]))
    if not np.array_equal(x, saved):
        raise ValueError("受理した初期変位が異なります")
    a.out.mkdir(parents=True)
    jobs.save(a.out / "input.json", info)
    results = []
    hashes = {}
    stations = []
    for label, m in (("fixed", old), ("resampled", new)):
        data, hashes[label] = solve(study, m, opt, updated, x, mu, info, a.out / label, a.verbose)
        results.append(data)
        for eid, side in zip(ids, left, strict=True):
            v = rim_depth.field(m, data[0], q, side, tensor=True)
            if v["element"] != eid + 1 or not 0 < v["J"] or v["shear_MPa"] > data[2]["upper_MPa"] + 1.0e-6:
                raise ValueError("頂点での検算に失敗しました")
            stations.append(
                dict(
                    case=label,
                    element=v["element"],
                    J=v["J"],
                    shear_MPa=v["shear_MPa"],
                    energy_MPa=v["energy_MPa"],
                    min_stretch=v["stretches"][-1],
                    **rim_depth.shear_parts(m, q, v),
                )
            )
    (u, p, before), (v, r, after) = results
    probes, terms = contour["crossover"]((old, new), (u, v), (p, r))
    summary = dict(
        level=a.level,
        regions=len(updated.element),
        step=i,
        angle_deg=head["origin"]["angle"],
        **{"fixed_" + k: v for k, v in before.items()},
        **{"sampled_" + k: v for k, v in after.items()},
        **terms,
    )
    for label, rows in (("summary", [summary]), ("stations", stations), ("probes", probes)):
        io["write"](a.out / (label + ".csv"), rows)
    jobs.save(
        a.out / "diagnostic.json",
        dict(
            diagnostic_only=True,
            **info,
            **hashes,
            files={v.name: worker.digest(v) for v in a.out.iterdir() if v.is_file()},
        ),
    )
    print("checked", i, a.level, before["peak_MPa"], after["peak_MPa"], after["min_lower_J"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("study", type=Path)
    p.add_argument("--case", nargs=3, action="append", metavar=("BASE", "WALL", "VERIFIED"), type=Path, required=True)
    p.add_argument("--history", type=Path, required=True)
    p.add_argument("--depth", type=Path, required=True)
    p.add_argument("--rejected", type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--level", type=int, choices=range(1, 11))
    mode.add_argument("--compare", type=Path, nargs="+", help="細分した各平衡で積分則だけを交換して力を検査する")
    mode.add_argument("--inversion", action="store_true", help="棄却した格子の J < 0 の初期体積を測る")
    p.add_argument("--predict-separation", action="store_true")
    p.add_argument("--energy-predictor", choices=("initial", "delayed"))
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists() or len(a.case) != 4:
        p.error("新しい出力先と4組の参照データが必要です")
    run(a)


if __name__ == "__main__":
    main()
