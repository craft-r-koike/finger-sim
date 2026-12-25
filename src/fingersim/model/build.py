"""シナリオ -> コンパイル済み MuJoCo モデル。

組み立ては毎回ゼロからカタログ順に行う（組織を張り付けた順序に依存しない）。
索の自然長は 2 パスで決める: 1 パス目のモデルで基準姿勢の経路長を測り、
``自然長 = 基準姿勢の経路長 + slack`` を入れて 2 パス目をコンパイルする。
"""

from __future__ import annotations

import hashlib
import itertools
import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

from .builder import JOINTS, LOCK_SOLREF, DrumInfo, NodeInfo, SpecBuilder, StringInfo, lock_name
from .kinematics import node_travel_limits, tendon_jacobian
from .params import FingerParams, default_params, validate_params
from .scenario import Scenario
from .stability import (
    EXPLICIT_JOINT_DAMPING,
    ONE_STEP_LIMIT,
    first_order_eigenvalues,
    one_step_violation,
    rk4_stable,
)
from .text import brief, plain
from .tissues import CATALOG_BY_ID, TissueConfig

PARAM_PRESETS = {"index_default": default_params}

#: integrator="auto" は 4 次ルンゲ・クッタ（RK4）を使い、最悪ケースの線形化系（下の :func:`worst_case_spectrum`）の
#: どの固有値 λ についても、この安全率を掛けた z = 安全率×λ×dt が RK4 の安定領域に入るまで、指定の刻み幅を
#: 半分ずつ細かくする。安定限界を決めるのは振動数ではなく、軽い結節点に付く索の減衰が作る実固有値
#: （全組織で λ ≈ -22000 /s、時定数 45 µs）で、RK4 の実軸上の限界は |z| = 2.785。全組織・既定の 0.2 ms では
#: 0.1 ms になる（|λ|×dt = 2.21、安全率込みで 2.65）。
#:
#: これは静止状態のまわりの線形化で、実行中の全ての状態の上限ではない（索が張る瞬間に速く伸びていると、
#: MuJoCo のケーブル則の接線剛性は 3k まで上がる。姿勢によって質量行列とヤコビアンも変わる。関節が速く回れば
#: 剛体の回転そのものの誤差が出る）。そこから外れた分は、実行中にエンジンが 1 ステップを細分して補う
#: （:mod:`fingersim.sim.engine` の AUTO_MAX_ROTATION、AUTO_TANGENT_RATIO、AUTO_REFINE_REL）。
#:
#: 剛性と減衰を陰的に扱う discrete は刻みを細かくしなくても発散しないが 1 次精度で、関節の粘性を付けない
#: 組み合わせを強い筋力で動かすと数値誤差でエネルギーが増える（無作為に選んだ組織の組 14 通り・0.2 ms で、
#: 収支の 13.6 %（中央値）、最大 59 %。測定の手順は docs/model.md の 7.1 節）。そのため既定では使わず、
#: 明示的に選んだときと、下の AUTO_MIN_TIMESTEP まで細かくしても RK4 が安定しないときだけ使う。
AUTO_RK4_SAFETY = 1.2
#: 自動で細かくする刻みの下限 [s]（シナリオで指定できる下限と同じ）。ここまで細かくしても RK4 が安定しない
#: ほど硬い・減衰の強い系のときだけ discrete に切り替える。回数で打ち切らない: 粗い刻みを指定されたときに
#: 1 次精度の discrete をその粗い刻みのまま使うと、減衰のある全組織モデルでも運動が大きく狂う
#: （2 ms の指定で、関節の速さが 7〜10 倍、最終姿勢が最大 47° ずれた）。
AUTO_MIN_TIMESTEP = 1.0e-6
#: discrete に切り替えたときに使う刻みの上限 [s]（指定がこれより細かければ指定のまま）
AUTO_DISCRETE_MAX_TIMESTEP = 1.0e-4

_INTEGRATORS = {
    "RK4": mujoco.mjtIntegrator.mjINT_RK4,
    "discrete": mujoco.mjtIntegrator.mjINT_DISCRETE,
    "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
    "Euler": mujoco.mjtIntegrator.mjINT_EULER,
}


def _one_line(error: Exception) -> str:
    """MuJoCo のコンパイルエラー（「理由」と「どの要素か」の 2 行）を 1 行にする。"""
    return plain("; ".join(part.strip() for part in str(error).splitlines() if part.strip()))


class ModelBuildError(ValueError):
    """パラメータや幾何が不正でモデルを作れない。"""


@dataclass
class BuiltModel:
    scenario: Scenario
    params: FingerParams
    spec: mujoco.MjSpec
    model: mujoco.MjModel
    xml: str
    model_hash: str
    strings: dict[str, StringInfo]
    nodes: dict[str, NodeInfo]
    drums: dict[str, DrumInfo]
    joint_qpos: dict[str, int]
    joint_dof: dict[str, int]
    node_qpos: dict[str, int]
    node_dof: dict[str, int]
    muscles: dict[str, int]  # 筋名 -> actuator id
    lock_eq: dict[str, int]  # 関節名 -> 保持用の等式拘束 id
    integrator: str
    integrator_reason: str
    timestep: float  # 実際に使う刻み幅 [s]（auto では指定値より細かいことがある）
    omega_max_worst: float  # 全索が張った最悪ケースの最高固有角振動数 [rad/s]（無減衰・係留を除く）
    rate_max_worst: float  # 減衰とレール端の係留を含めた最悪ケースの最大固有値 |λ| [1/s]（陽解法の安定性を決める）
    warnings: list[str] = field(default_factory=list)

    @property
    def tissue_ids(self) -> list[str]:
        return list(self.scenario.tissues)

    @property
    def turn_holding(self) -> set[str]:
        """関節が何周したかを「覚えている」要素を持つ関節の集合（ドラムに巻く索、線形の関節ばね）。

        弦（経由点どうしを結ぶ直線）は関節角について 2π 周期なので含まれない。
        """
        joints = {d.joint for d in self.drums.values()}
        for j in JOINTS:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)
            if float(self.model.jnt_stiffness[jid]) > 0.0:
                joints.add(j)
        return joints

    def qpos_names(self) -> list[str]:
        """qpos / qvel の各成分の名前（状態を名前で移し替えるのに使う）。"""
        m = self.model
        names = [""] * m.nq
        for j in range(m.njnt):
            names[m.jnt_qposadr[j]] = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        return names


def resolve_params(scenario: Scenario) -> FingerParams:
    try:
        base = PARAM_PRESETS[scenario.preset]()
    except KeyError:
        raise ModelBuildError(f"unknown parameter preset: {brief(scenario.preset)}") from None
    try:
        params = base.with_overrides(scenario.param_overrides)
    except (ValueError, TypeError) as e:
        raise ModelBuildError(str(e)) from None
    errors = [i for i in validate_params(params) if i.severity == "error"]
    if errors:
        raise ModelBuildError("; ".join(f"{i.key}: {i.message}" for i in errors))
    return params


def model_digest(model: mujoco.MjModel, params: FingerParams) -> str:
    """モデルの同一性を表すハッシュ。

    コンパイル済みモデルのバイナリ表現（全配列を倍精度のまま含む）から取る。書き出した XML は有効数字が
    丸められるので、それだけでは 10 nm の自然長差などを区別できない。MuJoCo のモデルに入らないが運動を変える
    パラメータ（筋の応答の時定数。エンジン側で 1 次遅れとして積分する）も混ぜる。
    """
    binary = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, None, binary)
    digest = hashlib.sha256()
    digest.update(mujoco.__version__.encode())
    digest.update(binary.tobytes())
    digest.update(f"muscle_tau={float(params.muscle_tau)!r}".encode())
    return digest.hexdigest()


def worst_case_spectrum(
    model: mujoco.MjModel, data: mujoco.MjData, strings: dict[str, StringInfo], *, joint_damping: bool = True
) -> tuple[float, np.ndarray]:
    """積分器の選択に使う、最悪ケースの線形化系の固有値。

    Returns: ``(omega, eigenvalues)``

    ``omega``
        解剖学的な索が全て張っていると仮定した無減衰系 K v = ω² M v の最大 ω [rad/s]（報告用）。
        レール端の係留は通常たるんでいるので数えない。
    ``eigenvalues``
        減衰を含む 1 階の系 d/dt [q, v] = [[0, I], [-M⁻¹K, -M⁻¹C]] [q, v] の固有値 [1/s]。
        索は全て張り、減衰は線形化した値をそのまま使う（MuJoCo のケーブル則では、これが上限）。
        レール端の係留は、結節点ごとに「どちらも張っていない / 近位端 / 遠位端」の全ての組み合わせを取る
        （結節点が端に当たって止まるのは普通の状態。両端が同時に張ることは無い）。全組み合わせの固有値を
        つなげて返すので、陽解法の安定性はこの全てについて確かめればよい。

    ``joint_damping=False`` は関節の粘性（dof damping）を除く。Euler / implicitfast はそれを陰的に積分するため。
    """
    nv = model.nv
    if nv == 0:
        return 0.0, np.zeros(0, dtype=complex)
    mass = np.zeros((nv, nv))
    mujoco.mj_fullM(model, data, mass)
    stiff0 = np.diag(np.asarray(model.jnt_stiffness, dtype=float)[model.dof_jntid])
    damp0 = np.diag(np.asarray(model.dof_damping, dtype=float)) if joint_damping else np.zeros((nv, nv))
    jac = tendon_jacobian(model, data) if model.ntendon else np.zeros((0, nv))
    k = np.asarray(model.tendon_stiffness, dtype=float)
    c = np.asarray(model.tendon_damping, dtype=float)
    anatomical = [s.tendon_id for s in strings.values() if not s.structural]
    reins: dict[str, list[int | None]] = {}
    for s in strings.values():
        if s.structural:
            reins.setdefault(s.tissue, [None]).append(s.tendon_id)

    def matrices(ids: list[int]) -> tuple[np.ndarray, np.ndarray]:
        j = jac[ids]
        return stiff0 + j.T @ (k[ids][:, None] * j), damp0 + j.T @ (c[ids][:, None] * j)

    try:
        minv = np.linalg.inv(mass)
        stiff, _ = matrices(anatomical)
        omega = math.sqrt(max(float(np.max(np.linalg.eigvals(minv @ stiff).real)), 0.0)) if np.any(stiff) else 0.0
        lam = np.concatenate([
            first_order_eigenvalues(minv, *matrices(anatomical + [i for i in combo if i is not None]))
            for combo in itertools.product(*reins.values())
        ])
    except np.linalg.LinAlgError as e:
        raise ModelBuildError(f"モデルの線形化に失敗しました（パラメータが極端すぎます）: {e}") from None
    if not (math.isfinite(omega) and np.all(np.isfinite(lam))):
        raise ModelBuildError("モデルの線形化で非有限の値が出ました（パラメータが極端すぎます）")
    return omega, lam


def build_model(scenario: Scenario) -> BuiltModel:
    params = resolve_params(scenario)
    for muscle, force in scenario.muscle_forces.items():
        fmax = getattr(params, f"fmax_{muscle}")
        if force > fmax:  # 黙って上限に丸めると、シナリオの記述と実際の筋力が食い違う
            raise ModelBuildError(
                f"muscle_forces[{muscle}] = {force:g} N が上限 fmax_{muscle} = {fmax:g} N を超えています"
                f"（意図した値なら param_overrides で fmax_{muscle} を上げてください）"
            )
    b = SpecBuilder(params)
    opt = b.spec.option
    opt.timestep = scenario.options.timestep
    opt.gravity = list(scenario.options.gravity)

    for tid in scenario.tissues:  # Scenario が既にカタログ順へ正規化している
        setting = scenario.tissue_settings.get(tid)
        cfg = TissueConfig(setting.slack_mm, setting.stiffness_scale) if setting else TissueConfig()
        CATALOG_BY_ID[tid].build(b, cfg)
    for joint, deg in scenario.locked_joints_deg.items():
        b.lock_joint(joint, math.radians(deg))
    b.finalize()

    # --- 1 パス目: 基準姿勢の経路長から自然長を決める ---------------------------
    try:
        model = b.spec.compile()
    except Exception as e:  # MuJoCo のコンパイルエラーはそのまま理由として返す
        raise ModelBuildError(f"MuJoCo compile failed: {_one_line(e)}") from e
    data = mujoco.MjData(model)
    joint_qpos = {j: int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in JOINTS}
    tendons = {t.name: t for t in b.spec.tendons}
    poses: dict[tuple[tuple[str, float], ...], list[StringInfo]] = {}
    for s in b.strings.values():
        if s.stiffness > 0.0 and not s.structural:
            poses.setdefault(tuple(sorted(s.rest_pose_deg.items())), []).append(s)
    for pose, group in poses.items():
        data.qpos[:] = model.qpos0
        for joint, deg in pose:
            data.qpos[joint_qpos[joint]] = math.radians(deg)
        mujoco.mj_kinematics(model, data)
        mujoco.mj_tendon(model, data)
        for s in group:
            tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TENDON, s.name)
            s.rest_length = float(data.ten_length[tid]) + s.slack
    for s in b.strings.values():
        if s.stiffness <= 0.0:
            continue
        if s.rest_length <= 1.0e-4:
            raise ModelBuildError(f"{s.name}: 自然長が正にならない（slack が短縮側に大きすぎる）")
        tendons[s.name].springlength = [0.0, s.rest_length]

    # --- 2 パス目 ----------------------------------------------------------------
    try:
        model = b.spec.compile()
    except Exception as e:
        raise ModelBuildError(f"MuJoCo compile failed: {_one_line(e)}") from e
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    def jid(name: str) -> int:
        return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)

    joint_qpos = {j: int(model.jnt_qposadr[jid(j)]) for j in JOINTS}
    joint_dof = {j: int(model.jnt_dofadr[jid(j)]) for j in JOINTS}
    node_qpos = {n: int(model.jnt_qposadr[jid(info.joint)]) for n, info in b.nodes.items()}
    node_dof = {n: int(model.jnt_dofadr[jid(info.joint)]) for n, info in b.nodes.items()}
    muscles: dict[str, int] = {}
    for s in b.strings.values():
        s.tendon_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TENDON, s.name)
        if s.kind == "muscle":
            s.actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"m_{s.name}")
            muscles[s.name] = s.actuator_id

    omega, lam = worst_case_spectrum(model, data, b.strings)
    rate = float(np.max(np.abs(lam))) if lam.size else 0.0
    choice = scenario.options.integrator
    requested = dt = scenario.options.timestep
    warnings: list[str] = []
    if choice == "auto":
        halvings = 0
        while not rk4_stable(lam, dt, AUTO_RK4_SAFETY) and 0.5 * dt >= AUTO_MIN_TIMESTEP:
            dt *= 0.5
            halvings += 1
        if not rk4_stable(lam, dt, AUTO_RK4_SAFETY) and dt > AUTO_MIN_TIMESTEP:
            # 半分ずつでは下限の手前（最大で下限の 2 倍）で止まる。最後に下限そのものを試す（試さないと、同じ
            # モデルでも指定の刻みによって RK4 と discrete が入れ替わる。粗い指定のほうが 1 次精度になる逆転も起きる）。
            dt = AUTO_MIN_TIMESTEP
            halvings += 1
        if rk4_stable(lam, dt, AUTO_RK4_SAFETY):
            integrator = "RK4"
            reason = (
                f"4 次ルンゲ・クッタ。最悪ケースの最大固有値 |λ|×dt = {rate * dt:.2f} で、"
                f"安全率 {AUTO_RK4_SAFETY} を掛けても安定領域の内側（実軸上の限界は 2.785）"
            )
            if halvings:
                reason += f"。そのために刻みを指定の {requested * 1e3:g} ms から {dt * 1e3:g} ms に細かくした"
        else:
            integrator, dt = "discrete", min(requested, AUTO_DISCRETE_MAX_TIMESTEP)
            reason = (
                f"最悪ケースの最大固有値 |λ| = {rate:.3g} /s が大きすぎ、刻みを下限の {AUTO_MIN_TIMESTEP * 1e3:g} ms"
                "近くまで細かくしても陽解法の安定領域に入らないため、剛性と減衰を陰的に扱う discrete"
                f"（1 次精度・数値減衰あり）を {dt * 1e3:g} ms で使う"
            )
            warnings.append(
                "この硬さ・減衰では RK4 が安定しないため discrete を使っています。1 次精度なので、強い力で速く"
                "動かすと数値誤差が大きくなります（診断の「湧いたエネルギー」を確認してください）"
            )
        model.opt.timestep = dt
        b.spec.option.timestep = dt
    else:
        integrator = choice
        reason = "シナリオで指定"
        if choice == "RK4" and not rk4_stable(lam, dt):
            warnings.append(
                f"指定の積分器 RK4 は、最悪ケースの最大固有値 |λ|×dt = {rate * dt:.2f} が安定領域"
                "（実軸上の限界 2.785）の外にあり、発散の恐れがあります。刻み幅を小さくするか「自動」を選んでください"
            )
        elif choice in EXPLICIT_JOINT_DAMPING and choice != "RK4":
            # Euler / implicitfast は関節の粘性を陰的に扱うので、それを除いた系で判定する
            lam1 = worst_case_spectrum(model, data, b.strings, joint_damping=False)[1]
            violation = one_step_violation(lam1, dt)
            if violation and violation[0] == "rate":
                warnings.append(
                    f"指定の積分器 {choice} は索の剛性を陽的に扱います。最悪ケースの最大固有値 |λ|×dt = {violation[1]:.2f} が"
                    f"信用できる範囲（{ONE_STEP_LIMIT} 以下）を超えており、索が張る / たるむを繰り返して張力がずれるか、"
                    "発散する恐れがあります。刻み幅を小さくするか「自動」を選んでください"
                )
            elif violation:
                warnings.append(
                    f"指定の積分器 {choice} は索の減衰を陽的に扱います。減衰の強いモード（|λ|×dt = {violation[1]:.2f}、"
                    f"減衰比 {violation[2]:.2f}）が線形の安定条件 (|λ|dt)² + 4ζ|λ|dt < 4 を満たさず、張力が 1 ステップごとに"
                    "振れる恐れがあります。刻み幅を小さくするか「自動」を選んでください"
                )
    model.opt.integrator = _INTEGRATORS[integrator]
    b.spec.option.integrator = _INTEGRATORS[integrator]  # 書き出す XML にも反映（再コンパイルは不要）
    lock_eq = {j: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, lock_name(j)) for j in JOINTS}
    # 保持（関節の等式拘束）の時定数は LOCK_SOLREF の 2 ms。RK4・Euler・implicitfast では、MuJoCo は拘束の時定数を
    # 刻みの 2 倍未満にはしないので、刻みが 1 ms を超えると、保持は「刻みの 2 倍」の時定数になる（柔らかくなる）。
    # その値をモデルに書いておく。書かないと、auto が 1 ステップを分けて積分している間だけ（刻みが細かいので）保持が
    # 硬くなり、同じ実行の中で保持の硬さがステップごとに変わる。1 ms 以下の刻みでは 2 ms のままで、何も変わらない。
    # discrete では MuJoCo はこの下限を掛けない（2 ms のまま効く）。書くと保持が 2〜5 倍柔らかくなるので、書かない。
    hold_time = max(LOCK_SOLREF[0], 2.0 * float(model.opt.timestep)) if integrator != "discrete" else LOCK_SOLREF[0]
    if hold_time != LOCK_SOLREF[0]:
        for joint, eq in lock_eq.items():
            model.eq_solref[eq, 0] = hold_time
            b.spec.equality(lock_name(joint)).solref = [hold_time, LOCK_SOLREF[1]]  # 書き出す XML にも反映

    # 結節点のレールの範囲の中に、経路が不連続になる場所（隣の経由点・巻くドラムの円筒）があってはならない。
    # あると、結節点が普通に動くだけで索の向きが反転したり腱長が跳んだりする（寸法の上書きで起こり得る）。
    intrusions: list[tuple[str, float, str, str]] = []
    node_travel_limits(model, b.nodes, b.strings, b.drums, inside=intrusions)
    if intrusions:
        name, position, kind, target = intrusions[0]
        node = b.nodes[name]
        raise ModelBuildError(
            f"node {name} would run into {kind} {target} inside its rail "
            f"({position * 1e3:.2f} mm, rail {node.lo * 1e3:.2f}..{node.hi * 1e3:.2f} mm); move the rail or the point"
        )

    xml = b.spec.to_xml()
    return BuiltModel(
        scenario=scenario, params=params, spec=b.spec, model=model, xml=xml, model_hash=model_digest(model, params),
        strings=dict(b.strings), nodes=dict(b.nodes), drums=dict(b.drums), joint_qpos=joint_qpos, joint_dof=joint_dof,
        node_qpos=node_qpos, node_dof=node_dof, muscles=muscles, lock_eq=lock_eq, integrator=integrator,
        integrator_reason=reason, timestep=dt, omega_max_worst=omega, rate_max_worst=rate, warnings=warnings,
    )
