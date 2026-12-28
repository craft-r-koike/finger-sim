"""同じ支持層で積分点での最大せん断と HEX8 の閉領域全体の範囲を照合する。"""

from __future__ import annotations

import argparse
import json
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip import fold, rim_envelope, rim_integration, rim_subcells, volume

solver = runpy.run_path(str(Path(__file__).with_name("check-pip-fold-quadrature.py")))
contact = solver["contact"]


def verify(data, fields):
    for key, value in fields.items():
        if not np.isclose(float(data[key]), value, rtol=1e-8, atol=1e-10):
            raise ValueError(f"保存値と再計算結果が不一致です {key}")


def verify_pressure(record, pressure):
    """接触していないとき、荷重も面積も厳密に 0 である場合だけ P95 を未定義のまま扱う。"""
    keys = ("p2_load_N", "p2_area_mm2")
    p = "p2_p95_MPa"
    verify(record, {k: pressure[k] for k in keys})
    if pressure[p] is None:
        if record[p] not in (None, "") or any(float(d[k]) != 0 for d in (record, pressure) for k in keys):
            raise ValueError("非接触での荷重、面積または面圧の記録が不正です")
    elif record[p] in (None, "") or any(float(d[k]) <= 0 for d in (record, pressure) for k in keys):
        raise ValueError("接触中の荷重、面積または面圧の記録が不正です")
    else:
        verify(record, {p: pressure[p]})


def audit(m, h, x, mu, source, i, record, rules, tolerance, plan=None, *, ties=None):
    if record["violations"] or int(record["step"]) != i or not 0 <= int(record["iterations"]) <= 32:
        raise ValueError("元の履歴が検査を通過していません")
    if not np.array_equal(m.X[m.bottom], x[m.bottom]) or not np.allclose(x[m.cut], source[m.cut], atol=1e-10, rtol=0):
        raise ValueError("切断端または骨の拘束が異なります")
    if len(mu) != len(h.ids) or not np.isfinite(mu).all() or mu.min() < 0 or h.locked(x, mu):
        raise ValueError("辺の圧縮力と接線力を確認してください")
    # 外力と壁の片側条件は元と同じ。変位を固定して体積内力だけを取り替える。
    state = m.evaluate(x, tangent=False)
    pressure = m.check_contact(state)
    verify_pressure(record, pressure)
    height = m.X[m.mount[-1], 2] - m.X[m.mount[0], 2]
    central, bond = [
        rim_integration.integrate(
            g, x, law, rule, height=height, profile=m.profile, plan=plan if not g.origin else None
        )
        for g, law, rule in zip(m.blocks, m.laws, rules, strict=True)
    ]
    state.internal = central.nodal + bond.nodal
    if ties is not None:
        state = ties.condense(state)
    residual, r = fold.errors(state, h, mu)
    loaded = mu > 0
    if not (
        residual < 1e-9
        and r <= 1e-10
        and h.eligible(x)[loaded].all()
        and np.max(abs(h.gaps(x)[loaded]), initial=0) < 1e-10
    ):
        raise ValueError("再積分後の力または接触の条件が満たされません")
    g = m.blocks[1]
    minimum = volume.bound(m.det[1], volume.determinants(x[g.cells])[0])
    compare = dict(
        support_mean_shear_MPa=bond.shear_integral_N_mm / bond.volume.sum(),
        support_max_shear_MPa=bond.peak_MPa,
        support_energy_N_mm=float(bond.energy.sum()),
        energy_N_mm=float(central.energy.sum() + bond.energy.sum()),
        bond_min_lower_J=minimum.lower,
    )
    if plan is None:
        verify(record, compare)
    else:
        verify(record, {"integrated_" + k: v for k, v in compare.items() if k != "bond_min_lower_J"})
        verify(record, {"bond_min_lower_J": minimum.lower, "integrated_support_min_J": bond.min_J})
        unchanged = rim_integration.integrate(g, x, m.laws[1], rules[1], height=height, profile=m.profile)
        verify(
            record,
            dict(
                support_max_shear_MPa=unchanged.peak_MPa,
                support_energy_N_mm=float(unchanged.energy.sum()),
                support_mean_shear_MPa=unchanged.shear_integral_N_mm / unchanged.volume.sum(),
                energy_N_mm=float(central.energy.sum() + unchanged.energy.sum()),
            ),
        )
    E, v, ksi = m.laws[1]
    if v != 0.3 or ksi:
        raise ValueError("支持層の基準物性が異なります")
    bound = rim_envelope.envelope(g, x, E, m.profile, height, tolerance=tolerance)
    where = rim_envelope.witness(g, x, E, m.profile, height, bound.element, bound.local)
    if (
        bond.peak_MPa > bound.upper + 1e-8
        or minimum.lower <= 0
        or not minimum.lower - 1e-8 <= where["J"]
        or bound.upper - bound.lower > tolerance + 1e-10
    ):
        raise ValueError("積分点の応力、体積比または区間の幅が範囲外です")
    k, j, column = map(int, g.indices[bound.element])
    u, w, z = bound.local
    row = dict(
        central=rules[0],
        support=rules[1],
        force_residual_N=residual,
        complement=r,
        **compare,
        envelope_lower_MPa=bound.lower,
        envelope_upper_MPa=bound.upper,
        element=bound.element + 1,
        layer=k,
        row=j,
        col=column,
        local_u=u,
        local_v=w,
        local_w=z,
        s=g.position(column + u),
        width=np.interp(j + w, np.arange(len(m.row_coordinates)), m.row_coordinates),
        depth=g.depth_position(k + z),
        witness_J=where["J"],
        witness_axial_MPa=where["axial_MPa"],
        p2_load_N=pressure["p2_load_N"],
        p2_p95_MPa=pressure["p2_p95_MPa"],
        levels=bound.level,
        boxes=bound.boxes,
    )
    return row, where


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "base", "wall", "verified"):
        p.add_argument(name, type=Path)
    p.add_argument("--equilibria", type=Path, nargs="+", default=[])
    p.add_argument("--tolerance", type=float, default=0.0001, help="上下限の目標幅 [MPa]")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("新しい出力先を選んでください")
    source = solver["api"]["read"](a.parent)
    m, x, mu, params, head = solver["basis"]["load"](source, a.wall, a.base, a.verified)
    config = dict(params["parameters"])
    config.pop("audit")
    h = fold.RimEdges(m.X, m.grid, m.mount, **config)
    i = params["settings"]["step"]
    seed = m.interpolate(source[5][i])
    rows = []
    details = []
    seen = set()
    for folder in [a.wall, *a.equilibria]:
        plan = None
        signature = None
        if folder == a.wall:
            y, load = x, mu
            rules = [g.rule for g in m.blocks]
            sha = head["hash"]
        else:
            path = folder / "diagnostic.json"
            meta = json.loads(path.read_text())
            rules = meta["rules"]
            if "partition" in meta:
                plan = rim_subcells.partition(m.blocks[1], x, meta["partition"]["ratio"])
                signature = plan.signature()
            d, y, load = solver["replay_data"](folder, head, params, rules, x, mu, signature)
            if d["violations"] or type(d["steps"]) is not int or not 0 <= d["steps"] <= 32:
                raise ValueError("再平衡が検査を通過していません")
            sha = worker.digest(path)
        key = (*rules, signature["sha256"] if signature else None)
        if len(rules) != 2 or key in seen:
            raise ValueError("体積積分の指定が重複または欠落しています")
        seen.add(key)
        (record,) = contact["read"](folder / "responses.csv")
        if folder != a.wall and int(record["iterations"]) != d["steps"]:
            raise ValueError("反復数が一致しません")
        row, where = audit(m, h, y, load, seed, i, record, rules, a.tolerance, plan)
        rows.append(
            dict(
                source=sha,
                **row,
                ratio=plan.ratio if plan else 0,
                regions=len(plan.element) if plan else len(m.blocks[1].cells),
                fixed_max_shear_MPa=float(record["support_max_shear_MPa"]),
            )
        )
        details.append(dict(source=sha, rules=rules, partition=signature, witness=where))
        print(
            *rules,
            row["support_max_shear_MPa"],
            row["envelope_lower_MPa"],
            row["envelope_upper_MPa"],
            row["force_residual_N"],
            flush=True,
        )
    a.out.mkdir(parents=True)
    dst = a.out / "bounds.csv"
    contact["write"](dst, rows)
    jobs.save(
        a.out / "diagnostic.json",
        dict(
            source=head,
            configuration=params,
            tolerance_MPa=a.tolerance,
            diagnostic_only=True,
            results=details,
            sha256=worker.digest(dst),
        ),
    )


if __name__ == "__main__":
    main()
