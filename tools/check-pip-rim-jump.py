"""中央索の支持層で、同じ節点の要素間の応力差と最大位置の移動を分ける。"""

from __future__ import annotations

import argparse
import json
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip import fold, rim_jump

path = runpy.run_path(str(Path(__file__).with_name("check-pip-rim-path.py")))
io = path["io"]


def verify_history(folder, head, config, case, peak):
    steps = head["indices"]
    if not steps:
        raise ValueError("検査済みの姿勢がありません")
    order = path["path_indices"](len(case.times), peak, config["begin"], steps[-1])
    methods = path["strategies"](head["predictions"].items(), order)
    states = path["verified_states"](folder, config, order, methods)
    if (
        steps != order
        or head["cycle"] != (steps == list(range(len(case.times))))
        or json.loads((folder / "input.json").read_text()) != config
        or len(methods) != len(head["predictions"])
    ):
        raise ValueError("角度または条件が一致しません")
    prev = worker.digest(folder / "input.json")
    for i in order:
        stamp = folder / f"step-{i:03}.json"
        if json.loads(stamp.read_text()) != dict(
            step=i, sha256=states[str(i)], previous=prev, prediction=methods.get(i)
        ):
            raise ValueError("履歴の検査記録が一致しません")
        prev = worker.digest(stamp)
    return order, states


def compare_sites(a, b):
    ref = float(np.linalg.norm(np.subtract(a["reference_mm"], b["reference_mm"])))
    cur = float(np.linalg.norm(np.subtract(a["current_mm"], b["current_mm"])))
    if not np.isfinite(cur + ref):
        raise ValueError("評価点の距離が不正です")
    if a["reference_mm"] == b["reference_mm"]:
        if cur > 1e-10:
            raise ValueError("共有点の現在の位置が違います")
        kind = "fixed" if a["element"] == b["element"] else "other_side"
    else:
        kind = "moved"
    return dict(kind=kind, reference_distance_mm=ref, current_distance_mm=cur)


def validate(row, stamp, i, case, it, site):
    p = stamp["maximum"]
    fixed = stamp["fixed"]
    fields = [
        float(row[k])
        for k in (
            "envelope_lower_MPa",
            "envelope_upper_MPa",
            "fixed_shear_MPa",
            "bond_min_lower_J",
            "envelope_force_residual_N",
            "fixed_min_stretch",
            "envelope_support_mean_shear_MPa",
        )
    ]
    lo, hi, base, j, residual, lam, average = fields
    if (
        not np.isfinite(fields).all()
        or stamp["step"] != i
        or int(row["step"]) != i
        or not np.isclose(float(row["angle_deg"]), case.angles[i], atol=1e-12, rtol=0)
        or int(row["iterations"]) != it
        or not 0 <= it <= 32
        or not 0 <= hi - lo <= 1.0e-4
        or lo < 0
        or int(row["envelope_element"]) != p["element"]
        or fixed["element"] != site["element"]
        or fixed["local"] != site["local"]
        or int(row["fixed_element"]) != fixed["element"]
        or fixed["reference_mm"] != site["reference_mm"]
        or not 0 <= residual < 1e-9
        or j <= 0
        or lam <= 0
        or not 0 <= base <= hi + 1e-9
        or not np.allclose(
            [lo, base, lam],
            [p["shear_MPa"], fixed["shear_MPa"], stamp["shape"]["stretches"][-1]],
            atol=1e-9,
            rtol=1e-10,
        )
    ):
        raise ValueError("支持層の最大点、固定点、反復数または力の残差が不一致です")
    return dict(
        step=i,
        angle=float(case.angles[i]),
        iterations=it,
        force_N=residual,
        minimum_J=j,
        lower_MPa=lo,
        upper_MPa=hi,
        average_MPa=average,
        fixed_MPa=base,
        fixed_min_stretch=lam,
        maximum_element=p["element"],
        fixed_element=fixed["element"],
        **compare_sites(p, fixed),
    )


def surface(model, x):
    # 支持層の自由壁と、中央索と接着した上面。表示のみに使う。
    return dict(wall=x[model.mount[:, :, 0]].round(9).tolist(), roof=x[model.mount[-1]].round(9).tolist())


def record(model, x, stamp, orders, row, *, clustered=()):
    pairs = {}
    side_rows = []
    face_rows = []
    for key in ("fixed", "maximum"):
        site = stamp[key]
        if key == "maximum" and row["kind"] == "fixed":
            group = {k: v for k, v in pairs["fixed"].items() if k != "witness"}
        else:
            group = rim_jump.measure(model, x, site, orders=orders, clustered=clustered)
        if max(s["shear_MPa"] for s in group["sides"]) > row["upper_MPa"] + 1e-8:
            raise ValueError("隣接要素の値が全域の上限を超えています")
        pairs[key] = dict(witness=site, **group)
        for s in group["sides"]:
            side_rows.append(
                dict(
                    step=row["step"],
                    site=key,
                    **{k: v for k, v in s.items() if not isinstance(v, list)},
                    min_stretch=s["stretches"][-1],
                )
            )
        for f in group["faces"]:
            for g in f["quadrature"]:
                face_rows.append(
                    dict(
                        step=row["step"],
                        site=key,
                        **{k: v for k, v in f.items() if k != "quadrature"},
                        **{("max_tangent_error" if k == "tangent_error" else k): v for k, v in g.items()},
                    )
                )
    if row["kind"] != "moved":
        sides = pairs["fixed"]["sides"]
        a = [k for k in sides if k["element"] == row["maximum_element"]]
        if len(a) != 1 or not np.isclose(a[0]["shear_MPa"], row["lower_MPa"], atol=1e-8, rtol=1e-10):
            raise ValueError("同じ点の別の要素側から最大値を復元できません")
    return dict(**row, **pairs, **surface(model, x)), side_rows, face_rows


def history(a, *, with_study=False):
    root = a.history
    head = json.loads((root / "diagnostic.json").read_text())
    config = head["configuration"]
    a.material, a.begin = config["material"], config["begin"]
    a.bonded_columns = config.get("bonded_columns", 0)
    a.tangent_screen = config.get("tangent_screen", False)
    a.ridge_wall = config.get("ridge_wall", False)
    a.finite_wall = config.get("finite_wall", False)
    a.outer_edges = config.get("outer_edges", False)
    study, m, h, opts, peak, turn, mu, cfg = path["inputs"](a)
    case = study.parent[0]
    indices, states = verify_history(root, head, cfg, case, peak)
    rows = io["read"](root / "responses.csv")
    stamps = json.loads((root / "points.json").read_text())
    source = study.points[path["common"]["names"].index(a.material)]

    def frames():
        for i, stamp, r in zip(indices, stamps, rows, strict=True):
            x, load, it = path["saved"](root / f"state-{i:03}.npz", states[str(i)], turn, len(mu))
            if (
                not np.array_equal(x[m.bottom], m.X[m.bottom])
                or not np.array_equal(x[m.cut], m.interpolate(study.parent[5][i])[m.cut])
                or (
                    a.begin == "turn"
                    and not a.bonded_columns
                    and i == peak
                    and (not np.array_equal(turn, x) or not np.array_equal(mu, load))
                )
            ):
                raise ValueError("骨、切断端または初期値の不一致です")
            if h.finite_ridges != ("finite_wall" in stamp) or (
                h.finite_ridges and fold.audit_ridges(h, x, load) != stamp["finite_wall"]
            ):
                raise ValueError("稜の離隔または接触候補の再構成が一致しません")
            row = validate(r, stamp, i, case, it, source)
            yield i, stamp, r, row, x, load

    items = m, h, opts, head, indices, peak, cfg, frames()
    return (*items, study) if with_study else items


def run(a):
    root = a.history
    m, _, _, head, indices, peak, cfg, frames = history(a)
    result, summary, sides, faces = [], [], [], []
    for i, stamp, _, row, x, _ in frames:
        entry, local, totals = record(m, x, stamp, a.order, row, clustered=a.cluster)
        result.append(entry)
        summary.append(row)
        sides.extend(local)
        faces.extend(totals)
        print(i, row["kind"], row["lower_MPa"], row["fixed_MPa"], len(totals), flush=True)
    if not faces:
        raise ValueError("履歴に共有面がありません")
    a.out.mkdir(parents=True)
    for k, table in (("series", summary), ("sides", sides), ("faces", faces)):
        io["write"](a.out / (k + ".csv"), table)
    jobs.save(a.out / "field.json", dict(reference=surface(m, m.X), frames=result))
    files = {f.name: worker.digest(f) for f in a.out.iterdir()}
    jobs.save(
        a.out / "diagnostic.json",
        dict(
            diagnostic_only=True,
            source=worker.digest(root / "diagnostic.json"),
            configuration=cfg,
            indices=indices,
            peak=peak,
            cycle=head["cycle"],
            predictions=head["predictions"],
            orders=a.order,
            cluster=a.cluster,
            files=files,
        ),
    )
    print("checked", len(indices), len(sides), len(faces))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("study", type=Path)
    p.add_argument("--case", action="append", nargs=3, metavar=("BASE", "WALL", "VERIFIED"), type=Path, required=True)
    p.add_argument("--history", type=Path, required=True)
    p.add_argument("--order", type=int, nargs="+", choices=(2, 4, 8, 16, 32, 64, 128), default=[4, 8])
    p.add_argument("--cluster", type=int, nargs="+", choices=(4, 8, 16, 32, 64, 128), default=[])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.order != sorted(set(a.order)) or a.cluster != sorted(set(a.cluster)):
        p.error("面の積分は小さい次数から指定してください")
    run(a)


if __name__ == "__main__":
    main()
