"""付着縁で同じ位置に二組の反力が成り立つか、同一の細かい接触候補で検算する。"""

from __future__ import annotations

import argparse
import json
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem.pip import fold

api = runpy.run_path(str(Path(__file__).with_name("check-pip-fold.py")))


def map_loads(sparse, full, mu):
    """正の乗数のみを移す。辺の向き・壁の深さ・検査面と節点番号が同一であること。"""
    if mu.shape != (len(sparse.ids),) or not np.isfinite(mu).all() or np.min(mu) < 0:
        raise ValueError("圧縮乗数の列が不正です")
    ids = {tuple(row): i for i, row in enumerate(full.coords)}
    if len(ids) != len(full.coords):
        raise ValueError("接触候補に重複があります")
    out = np.zeros(len(full.ids))
    for i in np.flatnonzero(mu):
        j = ids.get(tuple(sparse.coords[i]))
        if j is None or out[j] or not np.array_equal(sparse.ids[i], full.ids[j]):
            raise ValueError("対応する接触条件がありません")
        out[j] = mu[i]
    return out


def inspect(state, tool, mount, mu):
    x = state.x
    gap = tool.gaps(x)
    valid = tool.eligible(x)
    active = np.flatnonzero(mu)
    f, c = fold.errors(state, tool, mu)
    a, b = tool.resultants(x, mu)
    moment = fold.rim_moments(tool, x, mount, mu)
    angular = np.isin(tool.coords[:, 4], [-2, -3, -33])
    # 法線が基準面積で規格化されている場合、乗数と現配置の法線力は異なる。
    point = active[~angular[active]]
    normal = np.linalg.norm(tool.gradients(x)[point, tool.split :].sum(1), axis=1)
    largest = float(abs(gap[active]).max(initial=0))
    violation = float(-gap[valid].min(initial=0))
    total = np.linalg.norm((a + b).sum(0))
    torque = np.linalg.norm(np.cross(x, a + b).sum(0))
    if not (
        np.isfinite(mu).all()
        and mu.min() >= 0
        and valid[active].all()
        and f < 1e-9
        and largest < 1e-10
        and violation <= 1e-10
        and total <= 1e-10
        and torque <= 1e-10
    ):
        raise ValueError("同一位置での釣り合いと相補条件を確認できません")
    row = dict(
        residual_N=f,
        complementarity=c,
        active=len(active),
        max_active_gap_mm=largest,
        negative_gap_mm=violation,
        angular_constraints=int(angular[active].sum()),
        point_total_N=normal @ mu[point],
        wall_resultant_N=np.linalg.norm(b.sum(0)),
        rim_moment_N_mm=moment.sum(),
        force_error_N=total,
        torque_error_N_mm=torque,
    )
    return row, a + b


def compare(state, tool, mount, native, other):
    a, F = inspect(state, tool, mount, native)
    b, G = inspect(state, tool, mount, other)
    return dict(
        **{"original_" + k: v for k, v in a.items()},
        **{"mapped_" + k: v for k, v in b.items()},
        force_delta_N=abs(a["point_total_N"] - b["point_total_N"]),
        combined_nodal_delta_N=np.linalg.norm(F - G),
        rim_moment_delta_N_mm=abs(a["rim_moment_N_mm"] - b["rim_moment_N_mm"]),
    )


def run(parent, base, coarse, fine):
    def read(folder):
        c = json.loads((folder / "source.json").read_text())["conditions"]
        report, _, _ = api["model"](parent, base, folder, saved=True, **c)
        if report["violations"] or c["mode"] not in ("both", "limit", "edges"):
            raise ValueError("全検査を通った同じ方式の局所解が必要です")
        return (
            report,
            np.load(folder / "positions.npy", mmap_mode="r"),
            np.load(folder / "multipliers.npy", mmap_mode="r"),
        )

    a, x, mu = read(coarse)
    b, y, nu = read(fine)
    ca, cb = a["conditions"].copy(), b["conditions"].copy()
    da, db = ca.pop("density"), cb.pop("density")
    if ca != cb or da >= db or db % da or a["source"] != b["source"] or a["steps"] != b["steps"]:
        raise ValueError("接触点の密度だけを増やした二解を指定してください")
    model = api["Contact"](api["api"]["read"](parent), **api["verify"]["model_options"](b))
    factory = {"both": fold.Wall, "limit": fold.RimLimit, "edges": fold.RimEdges}[ca["mode"]]
    t, u = [
        factory(
            model.X,
            model.grid,
            model.mount,
            layers=ca["layers"],
            columns=ca["columns"],
            density=n,
            edge_density=ca.get("edge_density", 0),
            width_density=ca.get("width_density", 0),
            **(
                {"mode": "both"}
                if factory is fold.Wall
                else {
                    "shared_edge": ca.get("shared_edge", False),
                    "side_edges": ca.get("side_edges", False),
                    "fan_ridges": ca.get("fan_ridges", False),
                    "transverse": ca.get("transverse", False),
                    "tendon_edges": ca.get("tendon_edges", False),
                    "closing_only": ca.get("closing_only", False),
                    "continuous_rim": ca.get("continuous_rim", False),
                }
                if factory is fold.RimEdges
                else {}
            ),
        )
        for n in (da, db)
    ]
    for step, x0, x1, l0, l1 in zip(b["steps"], x, y, mu, nu, strict=True):
        other = map_loads(t, u, l0)
        state = model.evaluate(x1, tangent=False)
        yield dict(
            step=step,
            source=b["source"],
            mode=ca["mode"],
            coarse=da,
            fine=db,
            positions_sha256=b["hashes"]["positions.npy"],
            original_sha256=b["hashes"]["multipliers.npy"],
            mapped_from_sha256=a["hashes"]["multipliers.npy"],
            max_nodal_distance_mm=np.linalg.norm(x1 - x0, axis=1).max(),
            **compare(state, u, model.mount, l1, other),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("parent", "base", "coarse", "fine", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    rows = list(run(a.parent, a.base, a.coarse, a.fine))
    if a.out.exists():
        raise FileExistsError(a.out)
    api["write"](a.out, rows)
    print(
        len(rows),
        "states",
        max(q["force_delta_N"] for q in rows),
        "N",
        max(q["rim_moment_delta_N_mm"] for q in rows),
        "N mm",
    )


if __name__ == "__main__":
    main()
