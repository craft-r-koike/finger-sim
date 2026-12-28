"""4 組織の直前状態を固定し、法線係数で P95 を担う主面が替わる区間を再平衡で細分。"""

from __future__ import annotations

import argparse
import json
import runpy
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import splu

from fingersim.fem import jobs, worker
from fingersim.fem.pip import pressure_path as pp
from fingersim.fem.pip.model import PipCase

api = runpy.run_path(str(Path(__file__).with_name("check-pip-coupled.py")))
pulley = api["pulley"]
CONTACTS = {
    "fdp_a3": ("a3", "fdp"),
    "fds_radial_fdp": ("fds_radial", "fdp"),
    "fds_ulnar_fdp": ("fds_ulnar", "fdp"),
    "fds_p2": ("fds_radial", "fds_ulnar"),
}
BASE = PipCase(
    variant="flexors",
    solid_layers=2,
    increment=1.0,
    mu=0.04,
    section_order=4,
    nominal_penalty=True,
    paired_contact=True,
    contact_tangent="full",
    position_correction=True,
    dynamic=True,
)


def drive(trial, eps, pose, order=4):
    d = trial.deck
    if d.case != BASE:
        raise ValueError("公称の 2 層・両側積分・補正位置を使った掌側 P01 が必要です")
    indices = [
        i
        for i in d.base_indices
        if pulley["classify"](d, i) != "preload"
        and ("f" if pulley["classify"](d, i) == "flexion" else "e") + f"{d.angles[i]:g}" == pose
    ]
    if len(indices) != 1 or not indices[0]:
        raise ValueError("f35、e73 等の指定姿勢を一つ選んでください")
    z = api["Coupled"](d, eps, anchor="all", order=order)
    x = z.X
    v = acc = np.zeros_like(x)
    for i in range(indices[0] + 1):
        dt = d.times[i] - d.times[i - 1] if i else d.times[1] - d.times[0]
        seed = z.prescribed(trial, i)
        if i == indices[0]:
            z.drive(x, v, dt, i)
            return z, i, seed, v, acc
        v, acc = pulley["update"](seed, x, v, acc, dt)
        x = seed


def law_direction(z, state, k):
    """接触力が固定配置で係数に比例することを使う。近位荷重端では x だけが未知。"""
    if (
        state.ties is not None
        or state.pull is None
        or not k > 0
        or not np.array_equal(state.free[-len(state.pull) :], z.loaded)
    ):
        raise ValueError("4 組織の荷重端を含む接線が必要です")
    force = state.contact[state.free] / k
    force[-len(state.pull) :, 1:] = 0.0
    if not np.linalg.norm(force) > 0:
        raise ValueError("接触力がありません")
    factor = splu(state.tangent.tocsc(), permc_spec=z.ordering)

    def solve(rhs):
        dx = np.zeros_like(state.x)
        y = factor.solve(rhs)
        if np.linalg.norm(state.tangent @ y - rhs) > 1e-10 * np.linalg.norm(rhs) + 1e-13:
            raise ValueError("接線方程式の残差が大きすぎます")
        dx[state.free] = state.increment(y)
        return dx

    return force.ravel(), solve


def snapshot(root, tag, state):
    np.save(root / (tag + ".npy"), state.x, allow_pickle=False)


def load_solution(fs, tag, folder, z, k, seed):
    file = tag + ".npy"
    if worker.digest(folder / file) != fs[file]:
        raise ValueError("再平衡の保存変位の署名が一致しません")
    x = np.load(folder / file, allow_pickle=False)
    fixed = np.ones_like(seed, dtype=bool)
    fixed[z.movable] = False
    fixed[z.loaded, 1:] = True
    if (
        x.shape != seed.shape
        or x.dtype != seed.dtype
        or not np.isfinite(x).all()
        or not np.array_equal(x[fixed], seed[fixed])
    ):
        raise ValueError("規定運動または保存した座標の不整合")
    return z.evaluate(x, k)


class Increment:
    def __init__(self, source, eps, args):
        self.trial = source
        self.z, self.i, self.seed, self.v, self.acc = drive(source, eps, args.pose, args.order)
        self.key = args.contact
        self.out = args.out
        self.reference = args.verify
        self.n = args.divisions * (1 << args.depth)
        self.rows, self.pairs, self.table, self.coords = [], [], {}, {}
        self.sensitivity = []
        self.store = {}
        self.meta = dict(
            diagnostic_only=True,
            pose=args.pose,
            contact=self.key,
            step=self.i,
            angle_deg=float(source.deck.angles[self.i]),
            time_s=float(source.deck.times[self.i]),
            divisions=args.divisions,
            depth=args.depth,
            parent=source.row["input_sha256"],
            xplt=source.row["xplt_sha256"],
            order=self.z.order,
        )
        if args.thresholds:
            self.meta["thresholds"] = True
        if self.reference:
            meta = json.loads((self.reference / "diagnostic.json").read_text())
            if meta["settings"] != self.meta or set(meta["files"]) != {
                f.name for f in self.reference.iterdir() if f.name != "diagnostic.json"
            }:
                raise ValueError("係数試験の入力または保存ファイル一覧の不一致")
            self.store = meta["files"]
            self.previous = {r["tag"]: r for r in meta["steps"]}
            for name, digest in self.store.items():
                if not name.endswith(".npy") and worker.digest(self.reference / name) != digest:
                    raise ValueError("係数試験の記録の署名が不一致です")
        args.out.mkdir(parents=True, exist_ok=False)

    def scale(self, j):
        return 1 + j / self.n

    def solve(self, tag, k, guess, *, probe=False, tight=False):
        z = self.z
        tol = 1e-11 if probe or tight else 1e-9
        if self.reference:
            state = load_solution(self.store, tag, self.reference, z, k, self.seed)
            meta = self.previous[tag]
            if meta["k"] != k or meta["probe"] != probe or not 0 <= meta["iterations"] <= 35:
                raise ValueError("係数または反復履歴の不一致")
            nit = meta["iterations"]
        else:
            state, trace = z.solve(guess, k, tol=tol)
            nit = len(trace)
        if not state.error < tol:
            raise ValueError("自由節点の釣り合いの不一致")
        v, _ = pulley["update"](state.x, z.prev, self.v, self.acc, z.step)
        row, pairs = api["state_summary"](z, self.trial, self.i, self.seed, state, v, nit)
        check = api["check"](False, self.trial, z, [row], pairs, state.x[None])
        stamp = dict(tag=tag, k=k, probe=probe)
        pair = next(q for q in pairs if q["contact"] == self.key)
        p = pp.percentile(state.pressure[self.key][:, :2])
        if (
            p is None
            or pair["face_id"] != p["face_id"]
            or not np.isclose(pair["p95_MPa"], p["p95_MPa"], rtol=1e-13, atol=1e-13)
        ):
            raise ValueError("接触がないか、面圧を再現できません")
        if not check["checks_ok"]:
            raise ValueError("係数試験が連成の単独検査に不合格 " + str((k, check["violations"])))
        ratio = max(max(r["normal_upper_mm"], r["max_gap_mm"]) / r["normal_limit_mm"] for r in pairs)
        self.rows.append(dict(**stamp, **row, **p, max_ratio=ratio, geometry_ok=check["surface"]["ok"]))
        self.pairs.extend(dict(**stamp, **v) for v in pairs)
        if not self.reference:
            snapshot(self.out, tag, state)
        print("checked", tag, k, nit, state.error, p["face_id"], p["p95_MPa"], ratio, flush=True)
        return state

    def sample(self, j, prior):
        k = self.scale(j)
        seed = self.seed if prior is None else self.coords[prior]
        tight = j in (0, self.n // 2, self.n)
        state = self.solve(f"node-{j:06}", k, seed, tight=tight)
        self.table[j] = state.pressure[self.key][:, :2].copy()
        self.coords[j] = state.x
        if tight:
            self.tangent(state, j)
        return self.table[j]

    def tangent(self, state, j):
        """離散的な残差の係数微分を取り直す。予測場を平衡解に数えない。"""
        z = self.z
        rhs, factor = law_direction(z, state, self.scale(j))
        rate = factor(-rhs)
        raw = rate
        k = self.scale(j)
        p = pp.percentile(self.table[j])
        face = p["face_id"]
        denominator = np.linalg.norm(rhs)

        def predict(direction, h, fixed=False):
            low, high = (z.evaluate(state.x + d * direction, k if fixed else k + d, tangent=False) for d in (-h, h))
            diff = pp.difference(low.pressure[self.key][:, :2], high.pressure[self.key][:, :2], h, face)
            return diff, (high.residual - low.residual) / (2 * h)

        # 積分点が動く場合に連続積分の接線と残差の中心差分には差が残る。
        # 接線を前処理に使い、試行方向の残差を 2 回補正する。
        h = 2.0**-13
        for _ in range(2):
            _, res = predict(rate, h)
            rate = rate + factor(-res)
        del factor
        for exponent in (12, 13):
            h = 2.0 ** (-exponent)
            tang, r0 = predict(raw, h)
            fixed, r1 = predict(rate, h)
            parts = {}
            for name in CONTACTS[self.key]:
                dx = np.zeros_like(rate)
                dx[z.grid[name]] = rate[z.grid[name]]
                v, _ = predict(dx, h, fixed=True)
                parts[name + "_MPa"] = v["fixed_MPa"]
            # 検算は共通の中心配置から直接 Newton 法で解き、方向予測を使わない。
            a, b = [
                self.solve(f"probe-{j:06}-{exponent}-{sign}", k + delta, state.x, probe=True)
                for sign, delta in (("minus", -h), ("plus", h))
            ]
            dx = (b.x - a.x) / (2 * h)
            actual = pp.difference(a.pressure[self.key][:, :2], b.pressure[self.key][:, :2], h, face)
            direct = p["p95_MPa"] / k
            motion = actual["face_load_N"] / p["face_area_mm2"] - direct
            area = -p["p95_MPa"] * actual["face_area_mm2"] / p["face_area_mm2"]
            self.sensitivity.append(
                dict(
                    k=k,
                    h=h,
                    face=face,
                    tangent_defect=np.linalg.norm(r0) / denominator,
                    corrected_defect=np.linalg.norm(r1) / denominator,
                    tangent_relative_motion_difference=np.linalg.norm(dx - raw) / np.linalg.norm(dx),
                    corrected_relative_motion_difference=np.linalg.norm(dx - rate) / np.linalg.norm(dx),
                    tangent_MPa=tang["fixed_MPa"],
                    corrected_MPa=fixed["fixed_MPa"],
                    direct_MPa=direct,
                    **parts,
                    parts_error_MPa=direct + sum(parts.values()) - fixed["fixed_MPa"],
                    motion_load_MPa=motion,
                    area_MPa=area,
                    quotient_error_MPa=direct + motion + area - actual["fixed_MPa"],
                    **{"solved_" + s: v for s, v in actual.items()},
                )
            )

    def run(self, divisions, depth):
        stats = []
        for level, nodes in enumerate(pp.steps(divisions, depth, self.sample)):
            rows = [
                dict(k_left=self.scale(i), k_right=self.scale(j), **pp.bracket(self.table[i], self.table[j]))
                for i, j in zip(nodes[:-1], nodes[1:], strict=True)
            ]
            stats.append(dict(level=level, maximum_event_width=1 / (divisions * (1 << level)), **pp.summarize(rows)))
        direct = pp.bracket(self.table[0], self.table[self.n])
        for q in stats:
            if q["missing"] == 0 and not np.isclose(q["change_MPa"], direct["change_MPa"], atol=1e-11, rtol=1e-11):
                raise ValueError("係数の分割と両端の P95 差が一致しません")
        data = {"steps": self.rows, "pairs": self.pairs, "edges": rows, "summary": stats, "slope": self.sensitivity}
        if self.meta.get("thresholds"):
            values = []
            for i, j, r in zip(nodes[:-1], nodes[1:], rows, strict=True):
                if r["kind"] != "same" and r["change_MPa"]:
                    values.append(dict(**r, **pp.crossing(self.table[i], self.table[j])))
            if values:
                data["thresholds"] = values
        for key, records in data.items():
            api["table"](self.out / (key + ".csv"), records)
        index = [{name: q[name] for name in ("tag", "k", "probe", "iterations")} for q in self.rows]
        files = {p.name: worker.digest(p) for p in self.out.iterdir()}
        if self.reference and (
            index != list(self.previous.values())
            or set(self.store) != {f"{s['tag']}.npy" for s in index} | set(files)
            or any(self.store[k] != v for k, v in files.items())
        ):
            raise ValueError("保存された釣り合いと順位の集計結果が一致しません")
        jobs.save(
            self.out / "diagnostic.json",
            dict(
                settings=self.meta,
                steps=index,
                endpoint=direct,
                verification=worker.digest(self.reference / "diagnostic.json") if self.reference else None,
                files=files,
            ),
        )
        print("verified", len(index), stats[-1], direct)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("--pose", default="e73")
    parser.add_argument("--contact", choices=CONTACTS, default="fdp_a3")
    parser.add_argument("--divisions", type=int, default=32)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument(
        "--order", type=int, choices=(4, 8), default=4, help="各接触区間の積分次数。直前姿勢までは同じ 4 点の親を使う"
    )
    parser.add_argument(
        "--thresholds", action="store_true", help="順位交代の前後で面圧を一つ定めて、累積面積の差を分ける"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    trial, eps, *_ = pulley["reference"](args.parent, coupled=True)
    batch = Increment(trial, eps, args)
    batch.run(args.divisions, args.depth)


if __name__ == "__main__":
    main()
