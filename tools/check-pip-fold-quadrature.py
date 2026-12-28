"""接触中の同じ中央索と支持層の体積積分を変え、全自由度と反力を解き直す。"""

from __future__ import annotations

import argparse
import json
import runpy
from dataclasses import asdict
from pathlib import Path

import numpy as np
from numpy.linalg import norm

from fingersim.fem import jobs, worker
from fingersim.fem.pip import fold, rim_exterior, rim_field, rim_integration, rim_subcells

here = Path(__file__).parent
basis = runpy.run_path(str(here / "check-pip-contact-basis.py"))
contact = runpy.run_path(str(here / "check-pip-fold.py"))
api = contact["api"]


def same_mesh(before, after):
    for k in ("grid", "mount", "X", "cut", "bottom", "faces", "movable", "stiffness"):
        if not np.array_equal(getattr(before, k), getattr(after, k)):
            raise ValueError(f"体積積分以外の節点配置・支持または骨接触が異なります {k}")
    if before.laws != after.laws or before.profile != after.profile:
        raise ValueError("材料定数が異なります")
    for g, h in zip(before.blocks, after.blocks, strict=True):
        for k in ("cells", "axis"):
            if not np.array_equal(getattr(g, k), getattr(h, k)):
                raise ValueError(f"材料軸または要素が異なります {k}")
        if not np.allclose(g.volume.sum(axis=1), h.volume.sum(axis=1), rtol=1e-9, atol=1e-18):
            raise ValueError("基準体積が異なります")


def same_grid(before, after):
    same_mesh(before, after)
    # 応力の交差検算でも両方の積分点上で初期位置、材料軸と E を照合する。
    for src, dst in ((before, after), (after, before)):
        a = src.blocks[1]
        b = dst.blocks[1]
        if not np.allclose(src.factors[1], b.profile_at(dst.profile, a.s, a.h, depth=a.depth), atol=1e-10, rtol=1e-10):
            raise ValueError("支持層の局所的な弾性率が異なります")


def inspect(parent, i, m, x, mu, hinge, state, steps, seed, opts, *, capture=None, previous=None):
    if not 0 <= steps <= 32 or hinge.locked(x, mu):
        raise ValueError("総反復回数または壁辺に沿う反力の検査に失敗しました")
    if np.max(abs(x[m.bottom] - m.X[m.bottom])) > 1e-10 or not np.allclose(
        x[m.cut], m.interpolate(parent[5][i])[m.cut], atol=1e-10, rtol=0
    ):
        raise ValueError("骨または切断端が移動しました")
    row, fields, reaction, both, contacts = m.finish(parent, i, state, hinge, mu, steps, seed)
    if capture is not None:
        capture(reaction, fields["p2_contact"], both)
    if previous is None or previous[0] == i - 1:
        api["check_geometry"](row, m, x, previous[1] if previous is not None else None, parent[0], i)
    elif previous[0] == i + 1:
        # 折返しから一つ前の姿勢を解くときも、元の時刻での角度を組にする。
        api["check_geometry"](row, m, x, None, parent[0], i)
        before = dict(row)
        api["check_geometry"](before, m, previous[1], x, parent[0], i + 1)
        for k in ("intermediate_samples", "medial_mm", "p1_clearance_mm", "p2_clearance_mm"):
            row[k] = before[k]
    else:
        raise ValueError("連続した2姿勢が必要です")
    wall = fold.Wall(
        m.X, m.grid, m.mount, layers=len(m.mount) - 1, columns=opts["columns"], density=opts["audit"], mode="both"
    )
    row.update(contact["resolution_check"](wall, x))
    if opts.get("bonded_columns", 0):
        bonded = opts["bonded_columns"]
        bound = rim_exterior.inspect(
            x, m.grid, m.mount, opts["columns"], bonded, previous=previous[1] if previous else None
        )
        row.update({"outside_" + k: v for k, v in asdict(bound).items()})
        nodes, reverse = fold.bonded_side(m.grid, m.mount, bonded)
        del wall
        wall = fold.Wall(
            m.X, nodes, reverse, layers=len(m.mount) - 1, columns=bonded, density=opts["audit"], mode="both"
        )
        row.update({"bonded_" + k: v for k, v in contact["resolution_check"](wall, x).items()})
    info, witness = contact["inspect"](x, m, "after")
    row.update(info)
    contact["check_mutual"](row, "after")
    bad = api["check_history"]([row], m, [reaction], [fields], [x], False)
    if not row.get("outside_separated", True):
        bad.append("outside_uncertain")
    for flag in (
        "bilinear_exceeded",
        "fan_exceeded",
        "after_tendon_inside",
        "after_support_inside",
        "bonded_bilinear_exceeded",
        "bonded_fan_exceeded",
    ):
        if row.get(flag):
            bad.append(flag)
    row.update(violations=" ".join(bad), no_contact=row["no_contact"] and not contacts)
    return row, contacts, witness, bad


def fixed_samples(m, state, plan, *, ties=None):
    """平衡は分割則で検査し、変形だけの比較には同じ未分割の標本位置を使う。"""
    g = m.blocks[1]
    n = len(m.blocks[0].cells)
    height = m.X[m.mount[-1], 2] - m.X[m.mount[0], 2]
    z = rim_integration.integrate(g, state.x, m.laws[1], g.rule, plan=plan, height=height, profile=m.profile)
    energy = np.bincount(plan.element, weights=state.volume[n:, 1], minlength=len(g.cells))
    errors = {}
    if ties is not None:
        errors = ties.check_forces(state, state.tendon - state.contact + z.nodal)
    elif not norm(state.internal + state.contact - state.tendon - z.nodal) < 1e-9:
        raise ValueError("分割後の支持反力が一致しません")
    if not (
        np.allclose(z.energy, energy, rtol=2e-10, atol=2e-12)
        and np.isclose(z.min_J, state.volume[n:, 0].min(), rtol=2e-11, atol=2e-11)
    ):
        raise ValueError("分割後のエネルギー・体積比または支持反力が一致しません")
    data = dict(
        **errors,
        integrated_support_energy_N_mm=float(energy.sum()),
        integrated_energy_N_mm=float(state.volume[:, 1].sum()),
        integrated_support_min_J=z.min_J,
        integrated_support_max_shear_MPa=z.peak_MPa,
        integrated_support_mean_shear_MPa=z.shear_integral_N_mm / z.volume.sum(),
    )
    other = m.evaluate(state.x, tangent=False)
    if not np.array_equal(other.tendon, state.tendon) or not np.array_equal(other.pressure, state.pressure):
        raise ValueError("支持層以外の再計算結果が一致しません")
    # state.internal には細分した積分則で得た力を残す。通常の表には比較用の
    # 標本で再評価した値、integrated_* には分割則を実際に用いた値を記録。
    state.volume = other.volume
    return data


def replay_data(path, head, params, rules, x, mu, signature=None):
    report = json.loads((path / "diagnostic.json").read_text())
    expected = {"positions.npy", "multipliers.npy", "responses.csv", "contacts.csv", "witnesses.csv", "fields.csv"}
    if (
        report["source"] != head
        or report["diagnostic_only"] is not True
        or report["rules"] != rules
        or report.get("partition") != signature
        or report["configuration"] != params
        or set(report["files"]) != expected
        or any(worker.digest(path / name) != sha for name, sha in report["files"].items())
    ):
        raise ValueError("保存した診断と元の入力が対応しません")
    y, nu = [np.load(path / name, allow_pickle=False) for name in ("positions.npy", "multipliers.npy")]
    if y.shape != x.shape or nu.shape != mu.shape or not np.isfinite(y).all() or not np.isfinite(nu).all():
        raise ValueError("保存した座標または乗数が不正です")
    return report, y, nu


def resolve(a, *, common=None):
    parent = api["read"](a.parent)
    before, x, mu, params, head = basis["load"](parent, a.wall, a.base, a.verified)
    settings = params["settings"].copy()
    i = settings.pop("step")
    settings.pop("first_column")
    if before.blocks[0].rule != "gauss2" or not before.blocks[1].rule.startswith("gauss"):
        raise ValueError("Gauss 積分の比較だけに対応します")
    rules = [f"gauss{n}" for n in (a.central, a.support)]
    if a.ratio is None and rules == [g.rule for g in before.blocks]:
        raise ValueError("少なくとも一方の体積積分を変えてください")
    options = dict(params["parameters"])
    check = options.pop("audit")
    h = fold.RimEdges(before.X, before.grid, before.mount, **options)
    if len(mu) != len(h.ids):
        raise ValueError("接触候補の数が異なります")
    old = before.evaluate(x, tangent=False)
    f, r = fold.errors(old, h, mu)
    gap = h.gaps(x)
    if not (
        f < 1e-9 and r <= 1e-10 and h.eligible(x)[mu > 0].all() and np.max(abs(gap[mu > 0]), initial=0) < 1e-10
    ) or h.locked(x, mu):
        raise ValueError("初期値の接触または力が許容外です")
    m = contact["Contact"](parent, **(settings | dict(rule=rules[1], tendon_rule=rules[0])))
    same_grid(before, m)
    plan = None
    active = m
    signature = None
    if a.ratio is not None:
        if common is None:
            plan = rim_subcells.partition(m.blocks[1], x, a.ratio)
            signature = plan.signature()
        else:
            plan, members = common
            if plan.ratio != a.ratio or head["hash"] not in members:
                raise ValueError("共通積分の対照条件に含まれない初期値です")
            signature = dict(plan.signature(), members=members)
        if not signature["refined"]:
            raise ValueError("細分した要素がありません")
        print("partition", signature, flush=True)
        active = rim_subcells.expanded(m, plan)
    first = active.evaluate(x, tangent=False)
    initial = fold.errors(first, h, mu)
    print("initial", rules, initial, flush=True)
    if a.replay:
        path = a.replay
        report, y, nu = replay_data(path, head, params, rules, x, mu, signature)
        state = active.evaluate(y, tangent=False)
        count = report["steps"]
        if type(count) is not int:
            raise ValueError("反復数が不正です")
    else:
        # 元の平衡点で全接触の乗数と節点位置を初期化し直す。
        # 元の体積積分で得た接線や拘束の部分集合を持ち込まない。
        state, nu, log = fold._stage(
            active,
            h,
            x.copy(),
            mu.copy(),
            32,
            a.verbose,
            True,
            True,
            provisional=False,
            free_stations=True,
            follow_edges=True,
        )
        count = len(log)
    y = state.x
    print("final", count, fold.errors(state, h, nu), flush=True)
    del active, first
    measured = {} if plan is None else fixed_samples(m, state, plan)
    row, contacts, witness, bad = inspect(parent, i, m, y, nu, h, state, count, x, options | {"audit": check})
    row.update(measured)
    del h, state
    p = rim_field.probe_grid(before, m, x, y, head["peak_MPa"])
    q = rim_field.probe_grid(m, before, y, x, row["support_max_shear_MPa"])
    split = rim_field.peak_split(p, q)
    out = a.out
    out.mkdir(parents=True)
    np.save(out / "positions.npy", y, allow_pickle=False)
    np.save(out / "multipliers.npy", nu, allow_pickle=False)
    for name, rows in [("responses", [row]), ("contacts", contacts), ("witnesses", witness), ("fields", [p, q])]:
        contact["write"](out / (name + ".csv"), rows)
    files = {f.name: worker.digest(f) for f in out.iterdir()}
    results = dict(
        diagnostic_only=True,
        source=head,
        configuration=params,
        rules=rules,
        steps=count,
        initial=initial,
        peak=split,
        violations=bad,
        files=files,
        max_displacement_mm=float(norm(y - x, axis=1).max()),
        max_multiplier_N=float(abs(nu - mu).max()),
    )
    if plan is not None:
        results.update(partition=signature)
    jobs.save(out / "diagnostic.json", results)
    print("peak", split["first_MPa"], split["second_MPa"], split["deformation_MPa"], split["stations_MPa"], bad)
    return bad


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("parent", "base", "wall", "verified"):
        p.add_argument(k, type=Path)
    p.add_argument("--central", type=int, choices=range(2, 9), required=True)
    p.add_argument("--support", type=int, choices=range(2, 9), required=True)
    p.add_argument("--ratio", type=float, help="積分だけを二分する際の、行列式の最小係数と最大係数の比の下限")
    p.add_argument("--replay", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--verbose", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        p.error("新しい出力先を選んでください")
    if resolve(a):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
