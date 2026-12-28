"""同じ格子・配置・接触反力で中央索と支持層の内力を独立に求積する。"""

from __future__ import annotations

import argparse
import csv
import runpy
from pathlib import Path

import numpy as np
from numpy.linalg import norm

from fingersim.fem import jobs, worker
from fingersim.fem.pip import fold
from fingersim.fem.pip.rim_integration import difference, integrate

basis = runpy.run_path(str(Path(__file__).with_name("check-pip-contact-basis.py")))


def audit(m, x, mu, params, rules):
    options = dict(params["parameters"])
    options.pop("audit")
    hinge = fold.RimEdges(m.X, m.grid, m.mount, **options)
    if len(mu) != len(hinge.ids):
        raise ValueError("接触候補数が異なります")
    state = m.evaluate(x, tangent=False)
    f, r = fold.errors(state, hinge, mu)
    wall = sum(hinge.resultants(x, mu))
    gap = hinge.gaps(x)
    active = mu > 0
    if not (
        f < 1e-9 and r <= 1e-10 and hinge.eligible(x)[active].all() and np.max(abs(gap[active]), initial=0) < 1e-10
    ):
        raise ValueError("元の接触平衡が不正です")
    locked = hinge.locked(x, mu)
    del hinge
    total = state.internal + state.contact + wall
    free = m.movable
    force = state.tendon - state.contact
    height = m.X[m.mount[-1], 2] - m.X[m.mount[0], 2]
    reports = []
    start = 0
    for name, g, law, expected in zip(
        ("central", "support"), m.blocks, m.laws, (force, state.internal - force), strict=True
    ):
        n = len(g.cells)

        def at(rule, geometry=g, material=law):
            return integrate(geometry, x, material, rule, height=height, profile=m.profile)

        base = previous = at(g.rule)
        diff_force = norm(base.nodal - expected)
        diff_energy = abs(base.energy - state.volume[start : start + n, 1]).sum()
        print(name, g.rule, n, diff_force, diff_energy, flush=True)
        if not (diff_force < 1e-9 and diff_energy < 1e-9):
            raise ValueError("元の内力とエネルギーを復元できません")
        start += n
        history = {}
        for rule in rules:
            trial = at(rule) if rule != g.rule else base
            change = trial.nodal - base.nodal
            row = dict(
                tissue=name,
                **difference(g, base, trial, free),
                previous=previous.rule,
                increment_N=float(norm((trial.nodal - previous.nodal)[free])),
                residual_N=float(norm((total + change)[free])),
                check_N=float(diff_force),
                check_N_mm=float(diff_energy),
            )
            print(rule, row["force_delta_N"], row["increment_N"], row["column"], row["layer"], flush=True)
            history[rule] = change
            reports.append(row)
            previous = trial
        if name == "central":
            first = history
        else:
            for row in reports:
                rule = row["rule"]
                row["combined_N"] = float(norm((total + first[rule] + history[rule])[free]))
    return reports, dict(force_N=f, gap_mm=r, locked=locked)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "base", "wall", "verified"):
        p.add_argument(name, type=Path)
    p.add_argument("--gauss", nargs="+", type=int, choices=range(2, 9), default=[3, 4, 5, 6])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if sorted(set(a.gauss)) != a.gauss or a.out.exists():
        p.error("積分点数を増やす順に指定し、新しい出力先を選んでください")
    parent = basis["peak"]["field"]["api"]["read"](a.parent)
    m, x, mu, params, head = basis["load"](parent, a.wall, a.base, a.verified)
    rows, summary = audit(m, x, mu, params, [f"gauss{n}" for n in a.gauss])
    a.out.mkdir(parents=True)
    dst = a.out / "increments.csv"
    with dst.open("x", newline="") as out:
        w = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    jobs.save(
        a.out / "diagnostic.json",
        dict(diagnostic_only=True, source=head, configuration=params, sha256=worker.digest(dst), **summary),
    )


if __name__ == "__main__":
    main()
