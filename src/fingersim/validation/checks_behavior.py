"""物理検証スイート（伸展機構としての振る舞い: V10〜V12、文献値との比較: V21・V22）。

ここでの期待値は 2 種類ある。

* **モデルの内部整合性**（合否あり）: モデルの幾何から独立に導いた予測（運動学的な拘束、
  参照モデルだけで解いた静的釣り合い）とエンジンの結果が一致するか。
* **文献値との比較**（合否なし = info）: 屍体・生体計測の値は出典の確度や計測条件の違いが大きく、
  本モデルのパラメータも暫定値を含むため、合否の閾値を置かずに並べて示す。
"""

from __future__ import annotations

import functools
import math
from typing import Any

import numpy as np

from ..model.builder import JOINTS
from ..model.scenario import Scenario
from ..model.tissues import PRESETS
from ._common import LOADS_STRONG, independent_equilibrium, joint_deg, make_engine, muscle_forces, settle
from .reference import ReferenceModel
from .report import check, outcome

MM = 1.0e-3

#: PIP–DIP 連動を測るときに一定に保つ伸筋側の張力 [N]
COUPLING_LOADS = {"edc": 4.0, "intrinsic": 1.0, "fdp": 0.0, "fds": 0.0}

# --- 文献値（scratchpad の調査結果 verify_biomechanics.json より。確度は docs/validation.md に記載） ------
#: Leijnse, Quesada & Spoor 2010（68 指、深指屈筋による IP 屈曲）: PIP 角 [°] -> (傾き dDIP/dPIP, SD)。
#: 傾きの数値は論文本文ではなく二次資料でしか確認できていない（確度: 低）。
LIT_LEIJNSE_2010 = {0.0: (0.25, 0.25), 70.0: (1.0, 0.31), 100.0: (0.53, 0.28)}
#: Hahn et al. 1995（示指 34 本、握り・開きの動作。MCP も動き両屈筋が働くので条件が異なる）: 平均の傾き
LIT_HAHN_1995 = 0.76
#: 終止腱を 1〜4 mm 延長した屍体実験（PMID 15465242、36 指・複数の指の平均、負荷条件は抄録に記載なし）
LIT_MALLET_LAG = {1.0: 25.0, 2.0: 36.0, 3.0: 49.0, 4.0: 63.0}


def _free_names(engine, ref: ReferenceModel) -> list[str]:
    locked = set(engine.scenario.locked_joints_deg)
    return [n for n in ref.names if n not in locked]


def static_response(engine, ref: ReferenceModel, muscle: str) -> dict[str, float]:
    """筋 ``muscle`` の張力を 1 N 増やしたときの釣り合い姿勢の変化 dq/dF（参照モデルの陰関数微分）。

    釣り合い Q(q, F) = 0 から dq/dF = -(∂Q/∂q)⁻¹ ∂Q/∂F。∂Q/∂F はその筋のモーメントアームの符号反転。
    エンジンの値は「評価する姿勢」としてだけ使い、力・剛性・モーメントアームは全て参照モデルが計算する。
    """
    free = _free_names(engine, ref)
    idx = [ref.index[n] for n in free]
    q = engine.data.qpos.copy()
    forces = muscle_forces(engine)

    def total(qv: np.ndarray) -> np.ndarray:
        return ref.generalized_force(qv, None, forces)["total"][idx]

    hess = np.zeros((len(idx), len(idx)))
    for col, i in enumerate(idx):
        h = 1.0e-6 if ref.names[i] in JOINTS else 1.0e-8
        qp, qm = q.copy(), q.copy()
        qp[i] += h
        qm[i] -= h
        hess[:, col] = (total(qp) - total(qm)) / (2.0 * h)
    arm = ref.jacobian(q)[ref.strings[muscle].tendon_id, idx]
    dq = np.linalg.solve(hess, arm)  # dq/dF = -(∂Q/∂q)⁻¹ (-J) = (∂Q/∂q)⁻¹ J
    return dict(zip(free, dq.tolist(), strict=True))


def kinematic_slope(ref: ReferenceModel, q: np.ndarray) -> dict[str, float]:
    """伸びない索 4 本（中央索・側索起始・側索・終止腱）の拘束だけから決まる dDIP/dPIP。

    未知数 (ṡ_H, ṡ_B, ṡ_T, θ̇_DIP) について J·q̇ = 0 を θ̇_PIP = 1, θ̇_MCP = 0 で解く。
    方向余弦を 1 とみなすと (r_cs − r_lb(θ_PIP)) / r_tt になる（r はモーメントアーム）。
    """
    jac = ref.jacobian(q)
    rows = [ref.strings[n].tendon_id for n in ("central_slip", "lateral_slip", "lateral_band", "terminal_tendon")]
    unknown = [ref.node_slide["H"], ref.node_slide["B"], ref.node_slide["T"], ref.index["dip"]]
    a = jac[np.ix_(rows, unknown)]
    b = -jac[rows, ref.index["pip"]]
    sol = np.linalg.solve(a, b)
    r_cs = float(jac[rows[0], ref.index["pip"]])
    r_lb = float(jac[rows[2], ref.index["pip"]])
    r_tt = float(jac[rows[3], ref.index["dip"]])
    return {"exact": float(sol[3]), "simple": (r_cs - r_lb) / r_tt, "r_cs_mm": r_cs / MM, "r_lb_mm": r_lb / MM,
            "r_tt_mm": r_tt / MM}


@functools.lru_cache(maxsize=2)
def coupling_sweep(quick: bool) -> dict[str, Any]:
    """EDC・骨間筋を一定に保ち、深指屈筋（FDP）の張力を階段状に上げたときの静止姿勢の列。

    力の刻みは、PIP が 1 段あたりほぼ一定の角度（quick 4〜8°、通常 2.5°）だけ進むように、参照モデルの
    dPIP/dF から決める（モデルのパラメータが変わっても、角度の分解能が保たれるように）。
    """
    engine = make_engine(Scenario.from_preset("full", muscle_forces=COUPLING_LOADS), monitor=False)
    ref = ReferenceModel(engine.built)
    max_levels = 22 if quick else 70
    f_end = 12.0
    rows: list[dict[str, Any]] = []
    force = 0.0
    while True:
        engine.apply({"type": "set_muscle_force", "muscle": "fdp", "force": float(force)})
        info = settle(engine, 5.0, vel_tol=3.0e-5)
        q = engine.data.qpos.copy()
        deg = joint_deg(engine)
        tension = engine.tensions()
        response = static_response(engine, ref, "fdp")
        row = {
            "fdp_N": float(force), "mcp": float(deg[0]), "pip": float(deg[1]), "dip": float(deg[2]),
            "settled": bool(info["settled"]), "halted": engine.halted,
            "slope_static": response["dip"] / response["pip"], "pip_deg_per_N": math.degrees(response["pip"]),
            "kinematic": kinematic_slope(ref, q),
            "central_slip_N": float(tension["central_slip"]), "terminal_tendon_N": float(tension["terminal_tendon"]),
            "lateral_band_N": float(tension["lateral_band"]), "orl_N": float(tension["orl"]),
            "independent": None,
        }
        if len(rows) % (3 if quick else 4) == 0:  # 参照モデルだけで釣り合いを解き直して姿勢を比べる（数水準ごと）
            row["independent"] = independent_equilibrium(engine, ref)
        rows.append(row)
        if force >= f_end or engine.halted or len(rows) >= max_levels:
            break
        if deg[1] >= 86.0:  # ここから先は PIP が頭打ちになる。最後に大きな力で 1 点だけ取る
            force = f_end
        else:
            # quick では 8° 刻み。ただし傾きが小さく折れ点もある伸展位付近（< 20°）は 4° 刻みにする
            pip_step = math.radians(2.5 if not quick else (4.0 if deg[1] < 20.0 else 8.0))
            rate = response["pip"]  # [rad/N]
            # dPIP/dF は屈曲とともに増えるので、線形予測の 7 割だけ進めて行き過ぎを抑える
            force = min(f_end, force + float(np.clip(0.7 * pip_step / rate if rate > 1.0e-6 else 2.0, 0.02, 2.0)))
    pip = np.array([r["pip"] for r in rows])
    dip = np.array([r["dip"] for r in rows])
    # エンジンの傾き: 隣り合う水準を結ぶ割線の傾き。区間の中点の PIP 角での値とみなす（2 次精度）
    secant = [{"pip": float(0.5 * (pip[k] + pip[k + 1])), "slope": float((dip[k + 1] - dip[k]) / (pip[k + 1] - pip[k]))}
              for k in range(len(rows) - 1) if pip[k + 1] - pip[k] > 0.2]
    return {"rows": rows, "pip": pip, "dip": dip, "secant": secant}


def _slope_at(sweep: dict[str, Any], pip_deg: float, key: str) -> float | None:
    """PIP 角 ``pip_deg`` での傾きを、掃引の点列から線形補間で求める。範囲外なら None。

    key: "engine"（エンジンの割線の傾き）, "static"（参照モデルの陰関数微分）, "kinematic"（拘束だけ）。
    """
    if key == "engine":
        xs = np.array([s["pip"] for s in sweep["secant"]])
        ys = np.array([s["slope"] for s in sweep["secant"]])
    else:
        xs = sweep["pip"]
        ys = np.array([r["kinematic"]["exact"] if key == "kinematic" else r["slope_static"] for r in sweep["rows"]])
    if xs.size < 2 or not (xs.min() <= pip_deg <= xs.max()) or np.any(np.diff(xs) <= 0):
        return None
    return float(np.interp(pip_deg, xs, ys))


def _landsmeer(pip_lock: float) -> dict[str, Any]:
    """PIP を保持した状態で EDC を引き、終止腱が張っているかを調べる（Landsmeer の逆向きの連動）。"""
    scenario = Scenario.from_preset("extensor_mechanism", muscle_forces={"edc": 4.0},
                                    locked_joints_deg={"mcp": 0.0, "pip": pip_lock})
    engine = make_engine(scenario, monitor=False)
    info = settle(engine, 2.0)  # 終止腱がたるむと DIP は支えを失って揺れ続けるので、静止までは待たない
    snap = engine.snapshot(paths=False)
    ref = ReferenceModel(engine.built)
    # 独立な予測: 関節角をエンジンの値に固定し、ノードの釣り合いを参照モデルだけで解いて終止腱の伸びを見る
    q = engine.data.qpos.copy()
    q0 = np.zeros(ref.nv)
    for j in JOINTS:
        q0[ref.index[j]] = q[ref.index[j]]
    nodes = [n for n in ref.names if n not in JOINTS]
    sol, sinfo = ref.solve_equilibrium(q0, nodes, muscle_forces(engine))
    stretch_ref = ref.length("terminal_tendon", sol) - ref.rest_length("terminal_tendon")
    tt = snap["strings"]["terminal_tendon"]
    return {
        "pip_lock_deg": pip_lock, "settled": bool(info["settled"]), "halted": engine.halted,
        "pip_deg": float(snap["joints"]["pip"]["deg"]), "tension_N": float(tt["tension"]),
        "taut": bool(tt["taut"]), "stretch_mm": float(tt["stretch_mm"]), "dip_deg": float(snap["joints"]["dip"]["deg"]),
        "reference_stretch_mm": float(stretch_ref / MM), "reference_converged": bool(sinfo["converged"]),
        "central_slip_N": float(snap["strings"]["central_slip"]["tension"]),
    }


# =============================================================================== V10
@check(
    "V10", "PIP–DIP 連動（屈曲時の傾きと Landsmeer の逆連動）",
    "EDC 4 N・骨間筋 1 N を保ったまま FDP の張力を階段状に上げ、静止姿勢の列から傾き dDIP/dPIP を求める。"
    "(1) 傾きは PIP の屈曲とともに増える（10° < 45° < 70°）。(2) 伸びない索の拘束だけから決まる運動学的な予測 "
    "(r_cs − r_lb(θ_PIP)) / r_tt（中央索・側索・終止腱のモーメントアーム。モデルの幾何から独立に計算）との差が "
    "45°・70° で −0.02〜+0.15（差は索の弾性による上乗せで、正の向きに出るはず）。(3) 抜き取った水準の静止姿勢が、"
    "参照モデルだけで解き直した釣り合いと 0.02° 以内で一致。(4) 参照モデルの釣り合い条件を陰関数微分した傾き"
    "（弾性込みの独立計算）との差が 10°・45°・70° で 0.03 未満（割線で求めた傾きの打ち切り誤差の大きさ）。"
    "(5) 逆向きの連動: PIP を 90° に保持して EDC を引くと"
    "終止腱は 1 mm 以上たるみ（張力 0）、0° に保持すると張る。参照モデルで解いたノードの釣り合いでも同じになること。",
)
def v10_pip_dip_coupling(quick: bool):
    sweep = coupling_sweep(quick)
    rows = sweep["rows"]
    targets = (10.0, 20.0, 30.0, 45.0, 60.0, 70.0, 80.0)
    table = {f"{t:.0f}": {k: _slope_at(sweep, t, k) for k in ("engine", "static", "kinematic")} for t in targets}
    s10, s45, s70 = (table[k]["engine"] for k in ("10", "45", "70"))
    reached = s10 is not None and s45 is not None and s70 is not None
    static_diff = {k: (abs(table[k]["engine"] - table[k]["static"]) if table[k]["engine"] is not None else None)
                   for k in ("10", "45", "70")}
    kin_excess = {k: (table[k]["engine"] - table[k]["kinematic"]) if table[k]["engine"] is not None else None
                  for k in ("10", "45", "70")}
    monotone_pip = bool(np.all(np.diff(sweep["pip"]) > 0))
    all_settled = all(r["settled"] and r["halted"] is None for r in rows)
    slack_at = next((r["fdp_N"] for r in rows if r["central_slip_N"] <= 0.0), None)
    indep = [r["independent"] for r in rows if r["independent"] is not None]
    indep_max = max(i["max_joint_diff_deg"] for i in indep)
    indep_ok = all(i["converged"] for i in indep) and indep_max < 0.02

    extended, flexed = _landsmeer(0.0), _landsmeer(90.0)
    landsmeer_ok = (extended["taut"] and extended["tension_N"] > 0.0 and extended["reference_stretch_mm"] > 0.0
                    and not flexed["taut"] and flexed["tension_N"] == 0.0 and flexed["stretch_mm"] < -1.0
                    and flexed["reference_stretch_mm"] < -1.0 and extended["settled"]
                    and extended["halted"] is None and flexed["halted"] is None
                    and abs(flexed["reference_stretch_mm"] - flexed["stretch_mm"]) < 1.0e-6)
    ok = (reached and all_settled and monotone_pip and s10 < s45 < s70
          and all(-0.02 < kin_excess[k] < 0.15 for k in ("45", "70"))
          and indep_ok and all(static_diff[k] < 0.03 for k in ("10", "45", "70")) and landsmeer_ok)
    fmt = lambda v: "到達せず" if v is None else f"{v:.3f}"  # noqa: E731
    return outcome(
        ok,
        f"傾き dDIP/dPIP: PIP 10° で {fmt(s10)}、45° で {fmt(s45)}、70° で {fmt(s70)}"
        f"（運動学的予測 {fmt(table['10']['kinematic'])} / {fmt(table['45']['kinematic'])} / {fmt(table['70']['kinematic'])}、"
        f"独立な静的計算 {fmt(table['10']['static'])} / {fmt(table['45']['static'])} / {fmt(table['70']['static'])}）。"
        f"静止姿勢は独立計算と最大 {indep_max:.1e}° の差（{len(indep)} 水準）。"
        f"PIP 90° 保持で終止腱の張力 {flexed['tension_N']:.2f} N（たるみ {-flexed['stretch_mm']:.2f} mm）、"
        f"0° 保持で {extended['tension_N']:.3f} N",
        loads_N=COUPLING_LOADS, fdp_range_N=[rows[0]["fdp_N"], rows[-1]["fdp_N"]], levels=len(rows),
        pip_range_deg=[float(sweep["pip"].min()), float(sweep["pip"].max())],
        dip_range_deg=[float(sweep["dip"].min()), float(sweep["dip"].max())],
        slopes=table, abs_diff_engine_vs_static=static_diff, excess_over_kinematic=kin_excess,
        independent_pose_max_diff_deg=indep_max, independent_levels=len(indep),
        central_slip_goes_slack_at_fdp_N=slack_at, landsmeer={"pip_0": extended, "pip_90": flexed},
        sweep=[{k: r[k] for k in ("fdp_N", "mcp", "pip", "dip", "slope_static")}
               | {"slope_kinematic": r["kinematic"]["exact"], "r_lb_mm": r["kinematic"]["r_lb_mm"]}
               for r in rows[:: max(1, len(rows) // 24)]],
        secant_slopes=sweep["secant"][:: max(1, len(sweep["secant"]) // 24)],
    )


# =============================================================================== V11
@functools.lru_cache(maxsize=2)
def mallet_series(quick: bool) -> dict[str, Any]:
    """終止腱のたるみ 0〜4 mm のそれぞれで、同じ荷重の静止姿勢を求める。"""
    rows = []
    engine = make_engine(Scenario.from_preset("full", muscle_forces=LOADS_STRONG), monitor=False)
    for slack in ((0.0, 1.0, 2.0, 3.0, 4.0) if quick else (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)):
        if slack:  # 実行中に「組織の調整」でたるみを変える（アプリでの操作と同じ経路）
            engine.apply({"type": "set_tissue_setting", "tissue": "terminal_tendon", "slack_mm": slack})
        info = settle(engine, 6.0)
        ref = ReferenceModel(engine.built)
        indep = independent_equilibrium(engine, ref)
        deg = joint_deg(engine)
        rows.append({
            "slack_mm": slack, "mcp": float(deg[0]), "pip": float(deg[1]), "dip": float(deg[2]),
            "settled": bool(info["settled"]), "halted": engine.halted,
            "terminal_tendon_N": float(engine.tensions()["terminal_tendon"]),
            "independent_diff_deg": indep["max_joint_diff_deg"], "independent_converged": indep["converged"],
            "rest_length_shift_mm": float((ref.rest_length("terminal_tendon")
                                           - ref.length("terminal_tendon", np.zeros(ref.nv))) / MM),
            "r_tt_mm": float(ref.jacobian(engine.data.qpos)[ref.strings["terminal_tendon"].tendon_id,
                                                           ref.index["dip"]] / MM),
        })
    return {"rows": rows}


@check(
    "V11", "マレット指（終止腱のたるみと DIP 伸展不足）",
    "全組織・一定荷重（EDC 8 N、骨間筋 2 N、FDP 2 N、FDS 1 N）で終止腱のたるみを 0〜4 mm にしたとき、"
    "(1) DIP の伸展不足（たるみ 0 との差）が単調に増える。(2) 1 mm あたりの増分は幾何学的な上限 "
    "1/r_tt（r_tt = DIP 背側ドラム半径 4 mm → 14.3°/mm。他が動かなければちょうどこの値）以下で、その 70 % 以上"
    "（PIP や結節点が動いて一部を吸収するため上限より小さくなる）。(3) PIP は伸展側へ単調に動く（終止腱がたるむと"
    "伸筋の張力が中央索に集まる）。(4) 各たるみでの静止姿勢が、参照モデルだけで解き直した釣り合いと 0.05° 以内で一致。",
)
def v11_mallet(quick: bool):
    rows = mallet_series(quick)["rows"]
    slack = np.array([r["slack_mm"] for r in rows])
    dip = np.array([r["dip"] for r in rows])
    pip = np.array([r["pip"] for r in rows])
    lag = dip - dip[0]
    per_mm = np.diff(lag) / np.diff(slack)
    at = dict(zip(slack.tolist(), lag.tolist(), strict=True))
    r_tt = rows[0]["r_tt_mm"]
    bound = math.degrees(1.0 / r_tt)  # [°/mm]
    indep = max(r["independent_diff_deg"] for r in rows)
    ok = (all(r["settled"] and r["halted"] is None and r["independent_converged"] for r in rows)
          and bool(np.all(np.diff(lag) > 0)) and bool(np.all(per_mm <= bound * 1.001))
          and bool(np.all(per_mm >= 0.7 * bound)) and bool(np.all(np.diff(pip) < 0)) and indep < 0.05
          and all(abs(r["rest_length_shift_mm"] - r["slack_mm"]) < 1e-9 for r in rows))
    return outcome(
        ok,
        f"たるみ 1/2/3/4 mm で伸展不足 {at[1.0]:.1f}/{at[2.0]:.1f}/{at[3.0]:.1f}/{at[4.0]:.1f}°"
        f"（増分 {per_mm.min():.2f}〜{per_mm.max():.2f}°/mm、上限 1/r_tt = {bound:.2f}°/mm）。"
        f"PIP は {pip[0]:.1f}° → {pip[-1]:.1f}°（伸展側へ）。独立計算との差は最大 {indep:.1e}°",
        loads_N=LOADS_STRONG, r_tt_mm=r_tt, geometric_bound_deg_per_mm=bound,
        increments_deg_per_mm=per_mm.tolist(), lag_deg=dict(zip(map(str, slack.tolist()), lag.tolist(), strict=True)),
        rows=rows, max_independent_diff_deg=indep,
    )


# =============================================================================== V12
@check(
    "V12", "ボタン穴変形（中央索・内側索の断裂）",
    "全組織・一定荷重（EDC 8 N、骨間筋 2 N、FDP 2 N、FDS 1 N）の静止姿勢から、中央索（central_slip）と"
    "内側索（medial_slip）を切り離す。(1) PIP が 30° 以上屈曲側へ動く（PIP の伸展装置が失われる）。"
    "(2) DIP は 0° 未満（過伸展）になる（伸筋の張力が側索〜終止腱に集中する）。この 2 つがボタン穴変形の定義的な所見。"
    "(3) 実行中に切り離した結果が、最初から切り離した構成で組み立てた結果と 0.05° 以内で一致。"
    "(4) 切断後の静止姿勢が、参照モデルだけで解き直した釣り合いと 0.05° 以内で一致。",
)
def v12_boutonniere(quick: bool):
    engine = make_engine(Scenario.from_preset("full", muscle_forces=LOADS_STRONG))
    info0 = settle(engine, 6.0)
    intact = joint_deg(engine)
    tension0 = engine.tensions()
    for tissue in ("central_slip", "medial_slip"):
        engine.apply({"type": "detach", "tissue": tissue})
    info1 = settle(engine, 8.0)
    cut = joint_deg(engine)
    tension1 = engine.tensions()
    ref = ReferenceModel(engine.built)
    indep = independent_equilibrium(engine, ref)
    lb_arm = float(ref.jacobian(engine.data.qpos)[ref.strings["lateral_band"].tendon_id, ref.index["pip"]])
    remaining = [t for t in PRESETS["full"] if t not in ("central_slip", "medial_slip")]
    direct = make_engine(Scenario(tissues=remaining, muscle_forces=LOADS_STRONG), monitor=False)
    info2 = settle(direct, 8.0)
    direct_diff = float(np.abs(joint_deg(direct) - cut).max())
    events = [e["type"] for e in engine.events]
    d_pip = float(cut[1] - intact[1])
    ok = (info0["settled"] and info1["settled"] and info2["settled"] and engine.halted is None
          and d_pip > 30.0 and cut[2] < 0.0 and direct_diff < 0.05 and indep["converged"]
          and indep["max_joint_diff_deg"] < 0.05 and "path_jump" not in events)
    return outcome(
        ok,
        f"切断前 (MCP, PIP, DIP) = ({intact[0]:.1f}, {intact[1]:.1f}, {intact[2]:.1f})° → 切断後 "
        f"({cut[0]:.1f}, {cut[1]:.1f}, {cut[2]:.1f})°: PIP {d_pip:+.1f}°（基準 > +30°）、DIP {cut[2]:.1f}°（基準 < 0°）。"
        f"直接組立との差 {direct_diff:.1e}°、独立計算との差 {indep['max_joint_diff_deg']:.1e}°",
        loads_N=LOADS_STRONG, intact_deg=dict(zip(JOINTS, intact.tolist(), strict=True)),
        cut_deg=dict(zip(JOINTS, cut.tolist(), strict=True)), pip_change_deg=d_pip,
        direct_build_diff_deg=direct_diff, independent=indep,
        terminal_tendon_N={"intact": float(tension0["terminal_tendon"]), "cut": float(tension1["terminal_tendon"])},
        lateral_band_N={"intact": float(tension0["lateral_band"]), "cut": float(tension1["lateral_band"])},
        lateral_band_pip_arm_after_mm=lb_arm / MM,
        note="切断後の PIP 角では側索の PIP モーメントアームが負（屈曲側）になり、伸筋を引くほど PIP が屈曲する",
    )


# =============================================================================== V21
@check(
    "V21", "文献値との比較: PIP–DIP 連動の傾き（参考）",
    "合否なし。Leijnse ら 2010（深指屈筋による IP 屈曲、68 指）の傾き 0.25±0.25（PIP 0°）、1.0±0.31（70°）、"
    "0.53±0.28（100°）と、Hahn ら 1995（示指 34 本、握り動作）の平均 0.76 に、モデルの値を並べる。"
    "Leijnse の数値は二次資料でしか確認できておらず（確度: 低）、Hahn は計測条件が異なる。モデルのモーメントアームや"
    "関節の受動特性にも暫定値があるため、閾値は置かない。",
)
def v21_literature_coupling(quick: bool):
    sweep = coupling_sweep(quick)
    pip, dip = sweep["pip"], sweep["dip"]
    rows = {}
    for angle, (mean, sd) in LIT_LEIJNSE_2010.items():
        at = max(angle, sweep["secant"][0]["pip"]) if angle == 0.0 else angle  # 0° には届かないので、届く範囲の下端で代用
        model = _slope_at(sweep, at, "engine")
        rows[f"{angle:.0f}"] = {
            "literature_mean": mean, "literature_sd": sd, "model": model, "model_evaluated_at_pip_deg": at,
            "within_1sd": None if model is None else bool(abs(model - mean) <= sd),
            "within_2sd": None if model is None else bool(abs(model - mean) <= 2 * sd),
        }
    lo, hi = max(float(pip.min()), 5.0), min(float(pip.max()), 85.0)  # 85° までは掃引の点が密にある
    mean_slope = float((np.interp(hi, pip, dip) - np.interp(lo, pip, dip)) / (hi - lo))
    slope_hi_at = 80.0
    slope_hi = _slope_at(sweep, slope_hi_at, "engine")
    fmt = lambda v: "到達せず" if v is None else f"{v:.2f}"  # noqa: E731
    return outcome(
        "info",
        f"モデル / 文献: PIP {rows['0']['model_evaluated_at_pip_deg']:.0f}° {fmt(rows['0']['model'])} / 0° 0.25±0.25、"
        f"70° {fmt(rows['70']['model'])} / 1.0±0.31、100° {fmt(rows['100']['model'])}（モデルの PIP は "
        f"{float(pip.max()):.0f}° で頭打ち）/ 0.53±0.28。PIP {lo:.0f}〜{hi:.0f}° の平均 {mean_slope:.2f} / Hahn 0.76。"
        f"深屈曲で傾きが下がる傾向は再現していない（{slope_hi_at:.0f}° で {fmt(slope_hi)} と増え続ける）",
        leijnse_2010=rows, mean_slope={"model": mean_slope, "pip_range_deg": [lo, hi], "hahn_1995": LIT_HAHN_1995},
        deep_flexion={"pip_deg": slope_hi_at, "model_slope": slope_hi},
        model_pip_range_deg=[float(pip.min()), float(pip.max())],
        caveats=[
            "Leijnse 2010 の傾きは二次資料（未査読の提案文書）でのみ確認。論文本文は未読",
            "Hahn 1995 は握り・開きの動作（MCP も動き、両屈筋が働く）で、本検証の条件（FDP のみ増加）と異なる",
            "モデルの側索の PIP モーメントアームは 80.5° で 0 になった後も負の向きに増え続けるため、傾きが単調に増える",
        ],
    )


# =============================================================================== V22
@check(
    "V22", "文献値との比較: マレット指の伸展不足（参考）",
    "合否なし。終止腱を 1〜4 mm 延長した屍体実験（PMID 15465242、36 指の平均）の伸展不足 25/36/49/63° に、"
    "モデルの値を並べる。屍体の値は複数の指の平均で示指に限らず、負荷条件も抄録からは分からない。"
    "1 mm あたりの増分（屍体 11〜14°/mm）は、モーメントアーム一定の幾何（1/r_tt = 14.3°/mm）と比べられる。",
)
def v22_literature_mallet(quick: bool):
    rows = mallet_series(quick)["rows"]
    by_slack = {r["slack_mm"]: r for r in rows}
    base = by_slack[0.0]["dip"]
    table = {}
    for slack, lit in LIT_MALLET_LAG.items():
        table[f"{slack:.0f}"] = {"literature_deg": lit, "model_deg": by_slack[slack]["dip"] - base}
    keys = sorted(LIT_MALLET_LAG)
    lit_inc = [LIT_MALLET_LAG[b] - LIT_MALLET_LAG[a] for a, b in zip(keys, keys[1:], strict=False)]
    model_inc = [table[f"{b:.0f}"]["model_deg"] - table[f"{a:.0f}"]["model_deg"] for a, b in zip(keys, keys[1:], strict=False)]
    m = [table[f"{k:.0f}"]["model_deg"] for k in keys]
    return outcome(
        "info",
        f"伸展不足 モデル {m[0]:.0f}/{m[1]:.0f}/{m[2]:.0f}/{m[3]:.0f}° / 屍体 25/36/49/63°（1〜4 mm）。"
        f"2 mm 目以降の増分はモデル {min(model_inc):.1f}〜{max(model_inc):.1f}°/mm / 屍体 {min(lit_inc):.0f}〜{max(lit_inc):.0f}°/mm。"
        f"最初の 1 mm（屍体 25°）はモデルが約半分で、一致しない",
        lag=table, increments_after_first_mm={"model": model_inc, "literature": lit_inc},
        first_mm={"model": m[0], "literature": LIT_MALLET_LAG[1.0]},
        caveats=[
            "屍体の値は 36 指（複数の指）の平均。示指は変形が最も小さかったと報告されている",
            "屍体実験での腱の負荷条件は抄録に記載がなく、本検証の荷重と対応づけられない",
            "モデルの終止腱のモーメントアームは 4 mm 一定。屍体の最初の 1 mm の 25° は実効 2.3 mm に相当し、"
            "一定のモーメントアームでは再現できない",
        ],
    )
