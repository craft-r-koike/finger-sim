"""中央索の隣接2姿勢を固定し、その間に追加した姿勢を同じ立体と積分区画で解く。"""

from __future__ import annotations

import argparse
import json
import runpy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip import rim_exterior, rim_subcells
from fingersim.fem.pip.mechanics import work_steps

check = runpy.run_path(str(Path(__file__).with_name("check-pip-rim-coverage.py")))
history, io = check["history"], check["io"]
path = history["path"]
solver, api, common = path["solver"], path["api"], path["common"]


def segment(source, j, k, n):
    """親の切断面だけに線形補間を用いる。両端は丸め直さずそのまま使う。"""
    c, b, meta, data, X, x, g, m = source
    if abs(k - j) != 1 or min(k, j) < 0 or max(k, j) >= len(x) or n < 2 or n & (n - 1):
        raise ValueError("隣接する2姿勢と二分割が必要です")

    def blend(v):
        return np.linspace(v[j], v[k], n + 1)

    case = SimpleNamespace(times=blend(c.times), angles=blend(c.angles))
    mid = max(j, k)
    return case, b, meta, [data[j]] + [data[mid]] * (n - 1) + [data[k]], X, blend(x), g, m


def refine(n, minimum, evaluate, inspect, *, march=None):
    """親の保存姿勢を両端に持ち、検査で失敗した区間を再分割する。"""
    if not n >= 2 or n & (n - 1) or not 0 <= minimum <= n.bit_length() - 1:
        raise ValueError("分割上限を確認してください")
    if march is not None and (march not in ("left", "right") or minimum < 2):
        raise ValueError("一方の端から順に解くには最低 4 分割が必要です")
    points = {0: evaluate(0, None, None), n: evaluate(n, None, None)}
    if march is not None:
        # 最低限必要な点の求解順だけを替える。両端は親の解を保存し、木の検査は根から行う。
        stride = n >> minimum
        if march == "left":
            for k in range(stride, n, stride):
                points[k] = evaluate(k, points[k - stride], points[n])
        else:
            for k in range(n - stride, 0, -stride):
                points[k] = evaluate(k, points[0], points[k + stride])
    reports = []
    queue = [(0, n, 0)]
    while queue:
        i, j, d = queue.pop()
        item = inspect(points[i], points[j])
        split = (not item["covered"] or d < minimum) and j - i > 1
        reports.append(dict(first=i, second=j, depth=d, leaf=not split, **item))
        if split:
            mid = (i + j) // 2
            if mid not in points:
                points[mid] = evaluate(mid, points[i], points[j])
            queue.extend(((mid, j, d + 1), (i, mid, d + 1)))
    success = all(t["covered"] for t in reports if t["leaf"])
    return [points[i] for i in sorted(points)], reports, success


@dataclass
class Frame:
    i: int
    x: np.ndarray
    mu: np.ndarray
    cut: np.ndarray
    p2: np.ndarray
    wall: np.ndarray
    row: dict


def work(points, model):
    """保持した区間での仕事の見積もり。同じ上限で検査し、全往復とは区別する。"""
    x = np.stack([p.x for p in points])
    energy = np.array([p.row["integrated_energy_N_mm"] for p in points])
    table = []
    for k, y, sign in (("cut", x[:, model.cut], 1), ("p2", x[:, model.grid[0]], -1), ("wall", x, -1)):
        f = np.stack([getattr(p, k) for p in points])
        dw = work_steps(sign * f.reshape(len(points), -1, 3), y.reshape(len(points), -1, 3))
        table.append(np.r_[0.0, dw])
    values = np.array(table)
    amount = abs(values).sum(1)
    error = values.cumsum(1).cumsum(0) - energy + energy[0]
    denom = np.array([amount[0], amount[:2].sum(), amount[:2].sum()])
    if not (np.isfinite(error).all() and (denom > 0.0).all()):
        raise ValueError("局所区間の仕事を評価できません")
    ratios = {}
    for name, steps, defect, scale in zip(("cut", "p2", "wall"), values, error, denom, strict=True):
        ratios[name] = float(np.max(abs(defect)) / scale)
        for p, w, e in zip(points, steps.cumsum(), defect, strict=True):
            p.row[name + "_work_N_mm"] = w
            p.row[name + "_error_N_mm"] = e
    return ratios


def interval(m, opts, candidates, source, left, right, *, projected=True, implicit=False):
    pair = SimpleNamespace(angles=source[0].angles[[left.i, right.i]])
    geom = dict(right.row)
    api["check_geometry"](geom, m, right.x, left.x, pair, 1)
    bad = api["geometry_violations"]([geom])
    if geom["p1_clearance_mm"] <= 0 or geom["p2_clearance_mm"] < -0.031:
        bad.append("bone_clearance")
    extra = opts["bonded_columns"]
    outside = rim_exterior.inspect(right.x, m.grid, m.mount, opts["columns"], extra, previous=left.x)
    if not outside.separated:
        bad.append("outside_uncertain")
    result = check["sweep"](m, opts, candidates, extra, left.x, right.x, projected=projected, implicit=implicit)
    bad += result["violations"].split()
    result.update(
        covered=not bad,
        violations=" ".join(bad),
        outside_mm=outside.lower_mm,
        p1_clearance_mm=geom["p1_clearance_mm"],
        p2_clearance_mm=geom["p2_clearance_mm"],
    )
    print("inspect", left.i, right.i, result["violations"] or "ok", flush=True)
    return result


def replay_stride(origin, previous):
    """同じ端面・材料条件で生成した、同じか粗い二進格子だけを受け付ける。"""
    n = origin["n"]
    count = previous.get("n")
    if type(count) is not int or count < 2 or count & (count - 1) or n % count or previous != dict(origin, n=count):
        raise ValueError("読み直す区間、刻みまたは積分条件が異なります")
    return n // count


SEEDS = ("left", "right", "blend", "free", *path["ENERGY_PREDICTION"])


def solve_inside(active, h, m, lo, hi, prescribed, method, verbose, *, switch_stalls=False):
    """予測だけでエネルギーを使う場合も、両端からの補間と全接触条件を維持する。"""
    if method not in SEEDS:
        raise ValueError("区間内の初期値が不正です")
    if method in ("left", "right"):
        prev = lo if method == "left" else hi
        seed = path["lift"](prev.x, m.grid, m.columns, m.rim, m.cut, m.bottom, prescribed)
        forces = prev.mu
    else:
        seed = 0.5 * (lo.x + hi.x)
        seed[m.cut] = prescribed[m.cut]
        forces = np.zeros(len(h.ids)) if method == "free" else (lo.mu + hi.mu) * 0.5
    state, mu, steps = path["solve"](
        active,
        h,
        seed,
        forces,
        verbose,
        energy_predictor=path["ENERGY_PREDICTION"].get(method),
        **(dict(switch_stalls=True) if switch_stalls else {}),
    )
    return state, mu, steps, seed


def requests(a, indices):
    """同じ全履歴の検査後に解く区間。端点は入力の平衡解に限定する。"""
    multiple = a.steps is not None
    tasks = a.steps if multiple else [a.step]
    if not tasks or len(set(tasks)) != len(tasks) or any(j not in indices[1:] for j in tasks):
        raise ValueError("履歴の2点目以降を重複なく指定してください")
    if multiple and a.replay:
        raise ValueError("保存した途中の初期値の再利用は単一区間で指定してください")
    if a.midpoint_at and not multiple:
        raise ValueError("中点ごとの指定には複数区間の --steps が必要です")
    mid = {}
    for label, seed in a.midpoint_at:
        j = int(label)
        if j not in tasks or seed not in SEEDS or j in mid:
            raise ValueError("中点の初期値または区間の指定が不正です")
        mid[j] = seed
    return [
        (
            indices[indices.index(j) - 1],
            SimpleNamespace(
                **(
                    vars(a)
                    | dict(
                        step=j,
                        midpoint_seed=mid.get(j, a.midpoint_seed),
                        out=a.out / f"step-{j:03}" if multiple else a.out,
                    )
                )
            ),
        )
        for j in tasks
    ]


def endpoints(frames, tasks):
    """必要な両端だけ残す。使用しない保存状態と離隔も末尾まで再検査する。"""
    needed = {k for i, job in tasks for k in (i, job.step)}
    data = {k: (x, mu, row) for k, _, _, row, x, mu in frames if k in needed}
    if set(data) != needed:
        raise ValueError("各区間の両端の解が必要です")
    return data


def run(a):
    head = a.history / "diagnostic.json"
    signature = worker.digest(head)
    original, h, opts, _, indices, _, cfg, frames, study = history["history"](a, with_study=True)
    if not a.bonded_columns:
        raise ValueError("両側探索を含む履歴を指定してください")
    tasks = requests(a, indices)
    if any(job.out.exists() for _, job in tasks):
        raise FileExistsError("追加姿勢には新しい出力先が必要です")
    data = endpoints(frames, tasks)
    for j, job in tasks:
        if signature != worker.digest(head):
            raise ValueError("区間の計算中に元の履歴が変更されました")
        print("segment", j, job.step, flush=True)
        # 解いた区間の変位・反力を次の区間に持ち込まない。
        ends = {}
        for key, k in ((0, j), (2**job.max_depth, job.step)):
            x, mu, r = data[k]
            ends[key] = (x.copy(), mu.copy(), r.copy())
        run_segment(job, original, h, opts, cfg, study, j, ends, signature)


def run_segment(a, original, h, opts, cfg, study, j, ends, signature):
    n = 2**a.max_depth
    source = segment(study.parent, j, a.step, n)
    s = dict(cfg["configuration"]["settings"])
    s.pop("step")
    s.pop("first_column")
    s.update(tendon_rule=cfg["rules"][0], rule=cfg["rules"][1])
    m = io["Contact"](source, **s)
    solver["same_grid"](original, m)
    active = rim_subcells.expanded(m, study.plan)
    candidates = check["candidates"](m, h, opts, a.bonded_columns)
    origin = dict(source=signature, first=j, second=a.step, configuration=cfg, n=n)
    a.out.mkdir(parents=True)
    jobs.save(a.out / "input.json", origin)
    stride = 1
    if a.replay:
        stride = replay_stride(origin, json.loads((a.replay / "input.json").read_text()))
    reactions = []
    witnesses = []
    digests = {}

    def evaluate(i, lo, hi):
        prescribed = m.interpolate(source[5][i])
        state = None
        prior, remainder = divmod(i, stride)
        if i in ends:
            x, mu, old = ends[i]
            steps = old["iterations"]
            seed = x
            method = "endpoint"
        elif a.replay and not remainder and (a.replay / f"stamp-{prior:03}.json").exists():
            marker = json.loads((a.replay / f"stamp-{prior:03}.json").read_text())
            if (
                marker["step"] != prior
                or marker["input"] != worker.digest(a.replay / "input.json")
                or marker["method"] not in SEEDS
            ):
                raise ValueError("追加した姿勢の保存条件が違います")
            x, mu, steps = path["saved"](a.replay / f"state-{prior:03}.npz", marker["sha256"], m.X, len(h.ids))
            seed = x
            method = marker["method"]
        else:
            if a.march and i % (n >> a.min_depth) == 0:
                method = a.march
            else:
                method = a.midpoint_seed if a.midpoint_seed and 2 * i == n else a.seed
            print("solve", i, lo.i, hi.i, method, flush=True)
            state, mu, steps, seed = solve_inside(
                active, h, m, lo, hi, prescribed, method, a.verbose, switch_stalls=a.switch_stalls
            )
            x = state.x
        if not np.array_equal(x[m.cut], prescribed[m.cut]) or not np.array_equal(x[m.bottom], m.X[m.bottom]):
            raise ValueError("切断面と骨を指定値に維持できません")
        if state is None:
            state = active.evaluate(x, tangent=False)
        state.tangent = None
        measured = solver["fixed_samples"](m, state, study.plan)
        fields = []

        def capture(cut, p2, wall):
            fields.extend((cut.copy(), p2.copy(), wall.copy()))

        row, links, _, bad = solver["inspect"](source, i, m, x, mu, h, state, steps, seed, opts, capture=capture)
        row.update(measured)
        info = io["review"](dict(violations=bad, conditions=opts), [row], [x], m.grid, m.mount)
        if info["violations"]:
            raise ValueError("補間区間の平衡点が不合格です " + str(info["violations"]))
        ext, w = common["bounds"]["audit"](m, h, x, mu, prescribed, i, row, cfg["rules"], 1.0e-4, study.plan)
        row.update(
            fraction=i / n,
            method=method,
            envelope_lower_MPa=ext["envelope_lower_MPa"],
            envelope_upper_MPa=ext["envelope_upper_MPa"],
            envelope_element=ext["element"],
            envelope_force_residual_N=ext["force_residual_N"],
        )
        if i in ends and (
            old["maximum_element"] != ext["element"] or abs(old["lower_MPa"] - row["envelope_lower_MPa"]) > 1e-9
        ):
            raise ValueError("区間の端で元の最大位置または値が変化しました")
        reactions.extend(dict(step=i, **link) for link in links)
        witnesses.append(dict(step=i, maximum=w))
        sha = path["save_state"](a.out, i, x, mu, steps)
        digests[str(i)] = sha
        jobs.save(
            a.out / f"stamp-{i:03}.json",
            dict(step=i, method=method, input=worker.digest(a.out / "input.json"), sha256=sha),
        )
        print(
            "verified",
            i,
            source[0].angles[i],
            steps,
            ext["element"],
            ext["envelope_lower_MPa"],
            row["bond_min_lower_J"],
            flush=True,
        )
        return Frame(i, x, mu, *fields, row)

    points, report, passed = refine(
        n,
        a.min_depth,
        evaluate,
        lambda p, q: interval(
            m, opts, candidates, source, p, q, projected=not a.legacy_bound, implicit=a.implicit_bound
        ),
        march=a.march,
    )
    ratios = work(points, m)
    io["write"](a.out / "responses.csv", [p.row for p in points])
    io["write"](a.out / "contacts.csv", reactions)
    io["write"](a.out / "intervals.csv", report)
    jobs.save(a.out / "points.json", witnesses)
    files = {p.name: worker.digest(p) for p in a.out.iterdir() if p.suffix != ".npz"}
    jobs.save(
        a.out / "diagnostic.json",
        dict(
            **origin,
            diagnostic_only=True,
            indices=[p.i for p in points],
            states=digests,
            files=files,
            covered=passed,
            work_ratios=ratios,
            work_passed=max(ratios.values()) <= 0.02,
            min_depth=a.min_depth,
            **({"march": a.march} if a.march else {}),
            **({"switch_stalls": True} if a.switch_stalls else {}),
            projected=not a.legacy_bound,
            **({"implicit": True} if a.implicit_bound else {}),
        ),
    )
    print("checked", len(points), passed, ratios)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("study", type=Path)
    p.add_argument("--case", action="append", nargs=3, metavar=("BASE", "WALL", "VERIFIED"), type=Path, required=True)
    p.add_argument("--history", type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--step", type=int, help="履歴の進行方向で区間の終点")
    group.add_argument(
        "--steps", type=int, nargs="+", help="複数区間で同じ保存履歴を再検査。出力は step-番号 ごとに分ける"
    )
    p.add_argument(
        "--midpoint-at",
        action="append",
        nargs=2,
        metavar=("STEP", "SEED"),
        default=[],
        help="--steps 中の1区間で最初の中点の初期値を別に指定",
    )
    p.add_argument("--max-depth", type=int, choices=range(1, 8), default=4)
    p.add_argument("--min-depth", type=int, default=0)
    p.add_argument(
        "--march",
        choices=("left", "right"),
        help="最低分割数の点を先に左端または右端から順に解く。追加二分割では --seed を使用",
    )
    p.add_argument(
        "--seed",
        choices=SEEDS,
        default="left",
        help="両端を平均する blend と同じ座標と反力で、予測にエネルギーを使うには energy または energy-delayed",
    )
    p.add_argument("--midpoint-seed", choices=SEEDS, help="最初の中点だけ、別の初期値を使う")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--replay", type=Path, help="同じ格子または二分割前の区間の保存姿勢を再検査する")
    p.add_argument("--legacy-bound", action="store_true", help="投影域の係数を加える前の増分内検査を行う")
    p.add_argument("--verbose", action="store_true")
    p.add_argument(
        "--switch-stalls",
        action="store_true",
        help="1/8の直線探索で進まなければ稜の交代を予測する。既存の32反復に含める",
    )
    p.add_argument("--implicit-bound", action="store_true", help="双一次面の暗黙式でも投影域を使って重なりを囲う")
    args = p.parse_args()
    if not 0 <= args.min_depth <= args.max_depth:
        p.error("分割数の範囲が不正です")
    if args.march and (args.min_depth < 2 or args.midpoint_seed or args.midpoint_at or args.replay):
        p.error("--march は --min-depth 2 以上で、中点の個別指定と保存済み途中姿勢を使わない場合に限ります")
    if args.midpoint_seed and args.replay:
        p.error("中点の初期値を指定する場合は再検算済みの姿勢を読み込めません")
    if args.implicit_bound and args.legacy_bound:
        p.error("--implicit-bound は --legacy-bound 未指定時のみ使えます")
    run(args)


if __name__ == "__main__":
    main()
