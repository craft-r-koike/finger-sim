"""中央索の試験片で FEBio が追加した各時刻にも釣り合いを解き、同じ刻みで端面仕事を検算する。"""

from __future__ import annotations

import json
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, xplt
from fingersim.fem.pip.mechanics import history, work_steps
from fingersim.fem.pip.pressure import verify_rules
from fingersim.fem.pip.submodel import verify_output

strip = runpy.run_path(str(Path(__file__).with_name("check-pip-strip.py")))
window = strip["window"]


def work(positions, forces):
    """各切断面で全節点の反力を変位に沿って積分する。端のモーメントを重ねて加えない。"""
    if len(positions) != len(forces) or forces.shape != (len(positions), 2, np.prod(positions.shape[1:3]), 3):
        raise ValueError("端面の位置と反力の記録が不一致です")
    result = {}
    for i, name in enumerate(["left", "right"]):
        ends = positions[:, :, :, -i].reshape(len(positions), -1, 3)
        result[name + "_work_N_mm"] = np.r_[0, work_steps(forces[:, i], ends).cumsum()]
    result["work_N_mm"] = result["left_work_N_mm"] + result["right_work_N_mm"]
    return result


def compare_work(xp, fp, xn, fn, ix):
    """両解で全点と指定点だけの積分を併記する。元の差を、刻みと解の効果に分ける。"""
    n = len(xp)
    if (
        xp.shape != xn.shape
        or not np.isfinite(xp).all()
        or not np.isfinite(xn).all()
        or not np.isfinite(fp).all()
        or not np.isfinite(fn).all()
        or ix[0] != 0
        or ix[-1] != n - 1
        or np.any(np.diff(ix) <= 0)
    ):
        raise ValueError("比較する時刻と端面位置が不正です")
    primary, native = work(xp, fp), work(xn, fn)
    coarse_p, coarse_n = work(xp[ix], fp[ix]), work(xn[ix], fn[ix])
    for key in primary:
        a, b, c, d = primary[key][ix], native[key][ix], coarse_p[key], coarse_n[key]
        sampling = ((d - b) + (c - a)) / 2
        fields = ((b - a) + (d - c)) / 2
        if not np.allclose(sampling + fields, d - a, atol=1e-13, rtol=1e-13):
            raise ValueError("積算時刻と反力・運動の差の分解に失敗しました")
        yield key, a, b, c, d, sampling, fields, np.max(np.abs(primary[key] - native[key]))


def same(a, b, tol=1e-10):
    if not np.isfinite(a).all() or not np.isfinite(b).all() or not np.allclose(a, b, atol=tol, rtol=0):
        raise ValueError(f"元データの再計算不一致（最大差 {np.max(np.abs(a - b))}）")


def solve_added(patch, penalty, seed, left, right, t):
    """新しい時刻の境界値は常に seed を使う。初期値の再試行には独立解だけを使用する。"""
    if (
        not 0 < t < 1
        or not seed.shape == left.shape == right.shape
        or not all(np.isfinite(v).all() for v in (seed, left, right))
    ):
        raise ValueError("挿入点かその前後の独立解が不正です")
    failed = []
    for name, initial in (
        ("parent", seed),
        ("interpolated", (1 - t) * left + t * right),
        ("preceding", left),
        ("following", right),
    ):
        y = initial.copy()
        y[:, :, [0, -1]] = seed[:, :, [0, -1]]
        try:
            state, path = patch.solve(y, penalty)
        except RuntimeError as err:
            if not str(err).startswith("Newton"):
                raise
            failed.append(f"{name} {err}")
            continue
        if (
            state.error >= 1.0e-9
            or not np.isfinite(state.error)
            or not np.array_equal(state.x.reshape(seed.shape)[:, :, [0, -1]], seed[:, :, [0, -1]])
        ):
            raise ValueError("挿入点の釣り合いまたは端面の変位が不正です")
        return state, path, dict(initial=name, attempts=len(failed) + 1, failed_initials=" | ".join(failed))
    raise RuntimeError("挿入点の反復停止 " + " | ".join(failed))


def simulate(ref, batch, folder, primary, native, penalty):
    """両側の元の仕事履歴を検証した上で、追加時刻だけを解く。元の計算結果は上書きしない。"""
    params = json.loads((folder / "source.json").read_text())
    model = params["conditions"]
    c = ref.case
    case = dict(
        test="window",
        parent=ref.source["xplt_sha256"],
        span="middle",
        layers=c.layers,
        spacing=c.layer_spacing,
        penalty=penalty,
    )
    if model["bone_parts"] > 1:
        case.update(test="bone-control", bone_parts=model["bone_parts"], pn=model["pn"])
    if (
        ref.source != params["parent"]
        or model["span"] != "middle"
        or model["order"] != 4
        or model["material"] != "inherited"
        or any(model[k] != 1 for k in ("depth", "width", "length"))
        or len(native) != len(c.times)
        or len(primary) != len(c.times)
    ):
        raise ValueError("同じ端面運動の基準格子が必要です")
    d, _ = window["deck"](ref, case)
    job = batch / f"middle-penalty-{penalty:g}".replace(".", "p")
    meta, info, raw = verify_output(job, d, case)
    if info["returncode"] or any(
        r["xplt_sha256"] != info["files"]["solve.xplt"] or r["input_sha256"] != meta["input_sha256"] for r in primary
    ):
        raise ValueError("照合先の一次出力が一致しません")
    times, ix = xplt.state_times(raw / "solve.xplt", c.times)
    d.set_steps(times, ix)
    log = (raw / "solve.log").read_text(errors="replace")
    verify_rules(d, log)
    if not jobs.equilibrium_residual(log, times)["ok"]:
        raise ValueError("追加時刻の平衡を確認できません")
    fields = xplt.read(raw / "solve.xplt", times, deck=d)
    xp = history(d, fields)["central"]
    nodes = d.sheets["central"].nodes - 1
    ends = nodes[:, :, [0, -1]].transpose(2, 0, 1).reshape(2, -1)
    fp = -fields["reaction forces", 0][:, ends].astype(float)
    xn, fn = np.empty_like(xp), np.empty_like(fp)
    xn[ix] = np.load(folder / f"positions-{penalty:g}.npy", allow_pickle=False)
    fn[ix] = np.load(folder / f"reactions-{penalty:g}.npy", allow_pickle=False)
    seq = [None] * len(times)
    for i, row in zip(ix, native, strict=True):
        seq[i] = dict(
            step=int(row["step"]),
            normal_status=row["normal_status"],
            **{
                k: float(row[k])
                for k in ("normal_lower_mm", "normal_upper_mm", "angle_deg", "elastic_N_mm", "solver_peak_mm")
            },
        )
    first, stop = window["span_indices"](ref, "middle")
    X = ref.grid[:, :, first : stop + 1]
    motion = ref.displacement[:, :, :, first : stop + 1]
    meshes = window["bone_pair"](case)
    bone = (meshes or strip["bones"]())[0]
    extra = np.setdiff1d(np.arange(len(times)), ix)
    if len(extra):
        patch = strip["Patch"](
            X, bone.vertices[bone.faces], order=4, radius=float(d.contact[0].findtext("search_radius"))
        )
    checks = []
    for i in extra:
        j = np.searchsorted(ix, i)
        t = (times[i] - c.times[j - 1]) / (c.times[j] - c.times[j - 1])
        if not 0 < t < 1:
            raise ValueError("追加時刻が指定保存点の間にありません")
        seed = X + (1 - t) * motion[j - 1] + t * motion[j]
        print(f"added k={penalty:g} t={times[i]:g} {j - 1}→{j}", flush=True)
        state, path, starts = solve_added(patch, penalty, seed, xn[ix[j - 1]], xn[ix[j]], t)
        if starts["attempts"] > 1:
            print(starts, flush=True)
        r, fn[i] = strip["measure"](patch, state, ref, j, first, seed, inserted=(times[i], d.angles[i]))
        xn[i] = state.x.reshape(patch.shape)
        seq[i] = r
        area, load = (
            fields["fs " + k, 1][i, :, 0].reshape(X.shape[1] - 1, X.shape[2] - 1).astype(float)
            for k in ("contact area", "normal load")
        )
        feb = window["face_metrics"](area, load, first, ref.area.shape[2])
        if (feb["p95_MPa"] is None) != (r["p95_MPa"] is None) or feb["face_id"] != r["face_id"]:
            raise ValueError("切り直した時刻の接触または P95 面が不一致です")
        pressure_error = abs((feb["p95_MPa"] or 0) - (r["p95_MPa"] or 0))
        if pressure_error > 0.001 or abs(feb["load_N"] - r["load_N"]) > 0.001:
            raise ValueError("追加時刻の面圧または荷重が不一致です")
        checks.append(
            dict(
                penalty=penalty,
                xplt_sha256=info["files"]["solve.xplt"],
                time=times[i],
                before_step=j - 1,
                after_step=j,
                angle_deg=d.angles[i],
                iterations=len(path),
                **starts,
                p95_MPa=r["p95_MPa"],
                febio_p95_MPa=feb["p95_MPa"],
                face=r["face_id"],
                load_N=r["load_N"],
                febio_load_N=feb["load_N"],
                solver_error_N=state.error,
                minimum_J=r["minimum_J"],
                normal_upper_mm=r["normal_upper_mm"],
            )
        )
    same(xn, xp, 1e-6)

    def at_ends(pos):
        return pos[:, :, :, [0, -1]].transpose(0, 3, 1, 2, 4).reshape(len(pos), 2, -1, 3)

    f_err = np.max(np.linalg.norm((fp - fn).sum(2), axis=-1))
    m_err = np.max(np.linalg.norm((np.cross(at_ends(xp), fp) - np.cross(at_ends(xn), fn)).sum(2), axis=-1))
    if not (f_err <= 0.001 and m_err <= 0.01):
        raise ValueError("切断端での力またはモーメントの照合に失敗しました")
    if len(extra):
        audit = strip["history"](d, meshes, xn, fn, seq)
        if not audit["checks"]["accepted"]:
            raise ValueError(f"追加時刻を含めた検査に失敗しました {audit['checks']}")
    diagnostics = []
    synced = [r.copy() for r in native]
    for key, a, b, p, n, sampling, solution, worst in compare_work(xp, fp, xn, fn, ix):
        same(a, np.asarray([float(r[key]) for r in primary]))
        same(n, np.asarray([float(r[key]) for r in native]))
        if worst > 0.001:
            raise ValueError(f"全時刻を揃えた {key} が不一致です {worst}")
        for r, x in zip(synced, b, strict=True):
            r[key] = str(x)
        j = int(np.argmax(abs(n - a)))
        diagnostics.append(
            dict(
                parent=c.key,
                penalty=penalty,
                xplt_sha256=info["files"]["solve.xplt"],
                quantity=key,
                original_count=len(ix),
                extra_count=len(extra),
                max_force_N=f_err,
                max_moment_N_mm=m_err,
                max_field_mm=np.max(abs(xn - xp)),
                max_full_difference_N_mm=worst,
                max_prescribed_difference_N_mm=np.max(abs(p - n)),
                step=j,
                angle_deg=c.angles[j],
                primary_full_N_mm=a[j],
                native_full_N_mm=b[j],
                primary_prescribed_N_mm=p[j],
                native_prescribed_N_mm=n[j],
                original_delta_N_mm=n[j] - a[j],
                sampling_N_mm=sampling[j],
                solution_N_mm=solution[j],
                absolute_limit_N_mm=0.001,
            )
        )
    return synced, diagnostics, checks
