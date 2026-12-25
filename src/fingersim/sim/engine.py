"""決定論的なシミュレーション本体。スレッドも通信も持たない（それらは session / server の役目）。

設計上の約束
    * 状態を変える操作は :meth:`Engine.apply` に渡す「コマンド」（JSON 化できる dict）だけ。
      コマンドはステップ境界でのみ適用されるので、(シナリオ, コマンド列とその適用ステップ)
      が同じなら結果はビット単位で一致する（記録・再生の根拠）。
    * 組織の付け外しは「シナリオを書き換えてモデルを作り直し、状態を名前で引き継ぐ」。
      モデルは組織集合だけで決まり、操作の履歴に依存しない。
    * 新しく張り付けた組織は剛性を 0 から滑らかに立ち上げる（ソフトアタッチ）。
      基準姿勢から外れた姿勢で張り付けても衝撃的な張力が出ない。
    * 異常は隠さない。発散・腱経路の不連続・張力チャタリング・レール端到達は
      イベントとして必ず記録し、発散時はその場で停止する（自動リセットしない）。
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import math
import re
from dataclasses import dataclass
from numbers import Real
from typing import Any

import mujoco
import numpy as np

from ..model.build import BuiltModel, ModelBuildError, build_model, model_digest
from ..model.builder import JOINTS
from ..model.kinematics import node_travel_limits
from ..model.scenario import Scenario, SimOptions, TissueSetting
from ..model.text import brief, clip, validation_summary
from ..model.tissues import CATALOG_BY_ID, canonical_tissues
from .diagnostics import (
    ChatterDetector,
    EnergyLedger,
    HealthMonitor,
    JumpDetector,
    RangeMonitor,
    cable_tensions,
    path_discontinuity,
    stiffness_margin,
)

GEOM_TYPE_NAMES = {
    int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere",
    int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule",
    int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder",
    int(mujoco.mjtGeom.mjGEOM_BOX): "box",
}


ERROR_TEXT_LIMIT = 2000  # コマンドのエラー文の長さの上限 [文字]（検査の理由 20 件が収まる長さ）


def _clip_text(text: str, limit: int = ERROR_TEXT_LIMIT) -> str:
    """エラー文を、UTF-8 にできる文字だけの、長さに上限のある文にする。"""
    return clip(text, limit)


def _number(value: Any, name: str) -> float:
    """コマンドの数値の引数。数（int / float）以外は受け付けない（真偽値や数字の文字列を数として読まない）。"""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise CommandError(f"{name} must be a number")
    return float(value)


@functools.cache
def _command_arguments(cls: type, kind: str) -> tuple[frozenset[str], tuple[str, ...]]:
    """コマンド ``kind`` が受け取る引数の名前と、そのうち省略できないもの。"""
    parameters = list(inspect.signature(getattr(cls, f"_cmd_{kind}")).parameters.values())[1:]  # self を除く
    return (frozenset(p.name for p in parameters),
            tuple(p.name for p in parameters if p.default is inspect.Parameter.empty))


def _winds_further(goal_deg: float, current_deg: float) -> bool:
    """周回を覚える関節の保持角の目標が、巻き取りを増やす向きに範囲を出ているか。

    範囲 = 基準姿勢から 1 周（±360°）。いまの角度がその外にあるときは、いまの角度までを範囲に含める
    （いまより巻き取りを増やさない目標は受け付ける）。
    """
    return goal_deg > max(360.0, current_deg) or goal_deg < min(-360.0, current_deg)


def _reason(error: ValueError) -> str:
    """検査で弾かれた理由を、入力の値を含めずに 1 行で返す（:func:`fingersim.model.text.validation_summary`）。"""
    return validation_summary(error)


class CommandError(ValueError):
    """コマンドの内容が不正（未知の種別・未知の組織・範囲外の値など）。状態は変更されない。"""


# 結節点の釣り合わせ（Engine._relax_nodes）: 陰的 1 ステップを減衰付きニュートン反復として使う
RELAX_STEP = 2.0e-3  # 反復 1 回の仮想的な刻み [s]。M/h² が索の剛性より十分小さくなる大きさ
RELAX_ARMATURE = 1.0e3  # 反復中に関節へ与える付加慣性 [kg m²]（関節を動かさないため）
RELAX_MAX_ITER = 60
RELAX_MAX_MOVE = 1.0e-3  # 反復 1 回で結節点を動かす上限 [m]。剛性の無い力（筋の一定張力）で行き過ぎないため
RELAX_TOL = 1.0e-10  # 反復 1 回での結節点の移動がこれ未満なら収束 [m]
RELAX_FORCE_TOL = 0.01  # 結節点に残る力がこれ未満なら釣り合いとみなす [N]（結節点の自重 ≈ 0.005 N の 2 倍）
UNRESOLVED_ROTATION = 0.2  # 1 ステップの関節回転がこれを超えたら、経路の連続性を確認できない粗い刻みとして知らせる [rad]
_STATE_SPEC = int(mujoco.mjtState.mjSTATE_INTEGRATION)  # 積分状態の全体（時刻・qpos・qvel・act・ウォームスタートなど）
CRITICAL_EVENTS = frozenset({"halted"})  # バッファが満杯でも必ず記録するイベント
POSE_LIMIT_DEG = 1.0e6  # 外から与える関節角の上限 [deg]（シナリオの検査と同じ）
ENERGY_WARN_REL = 1.0e-2  # 湧いたエネルギーが収支の規模のこの割合を超えたら知らせる
ENERGY_WARN_ABS = 1.0e-5  # ただしこの大きさ [J] 未満なら知らせない
PATH_JUMP_CONFIRM = 1.0e-5  # 細分して確かめた腱長の不連続がこれを超えたら経路の飛びと報告する [m]
LOCK_RATE_MIN = 1.0e-3  # 保持角を動かす角速度の下限 [deg/s]（これより遅い指定は、動かない駆動が終わらずに残るだけ）
LOCK_SETTLE_TIME = 0.02  # 保持を掛けた・止めた・目標に着いた直後、拘束の仕事を収支から逆算する時間 [s]（保持の時定数 2 ms の 10 倍）
STOP_REARM_TIME = 0.25  # レール端の係留索がこの時間 [s] たるみ続けたら、次に当たったときまた知らせる（跳ね返りは 1 回と数える）
# --- integrator="auto" のときだけ行う、実行中の刻みの細分（組み立て時の線形化では決められない分を補う） ---
# 1 回の積分で関節が回る角度の上限 [rad]。超えそうなステップは、その間だけ刻みを 1/2, 1/4, ... に分けて積分する。
# 減衰の無い指を筋力だけで回すと数千 rad/s に達し、RK4 でも 1 ステップ 0.3 rad を超えると誤差でエネルギーが増える
# （FDP だけを 30 N で引く例: 0.2 ms で 1 秒後に収支の 4 %。0.05 rad 以下に保つと 1e-5 台）。
AUTO_MAX_ROTATION = 0.05
#: 張っていく索の「速く伸びている度合い」r = (減衰の力) / (ばねの力) がこれを超えるステップは、半分に分けて積分する。
#: MuJoCo のケーブル則は、張った直後の索が速く伸びている間、張力がほぼ 3×(ばねの力) になる（接線剛性が
#: k から最大 3k に上がり、減衰はほとんど効かなくなる）。組み立て時の安定判定は静止時の剛性 k で行うので、
#: その間だけ最速のモードが最大 √3 倍速くなり、RK4 の安定領域（安全率 1.2）の外に出ることがある。
#: 接線剛性は k·(1 + 2r³/(4+r²)^1.5) で、r = 1 で 1.18k（速さにして 1.09 倍）、r = 1.5 で 1.43k（1.2 倍 = 安全率を
#: 使い切る点）。姿勢による変化のぶんの余裕を残すために 1 で切る。この状態は索が張ってから数十 µs（1〜2 ステップ）で
#: 終わるので、計算時間はほとんど増えない。減衰が 0 の索は対象にしない（張力則がただのばねになり、接線剛性は k のまま。
#: 細分すると RK4 の数値減衰が弱まるだけで、減衰の無い系ではかえって誤差が残りやすい）。
AUTO_TANGENT_RATIO = 1.0
# 筋力の指令が残っている間の加速度の見積もり（_muscle_step_acceleration）は、この回転 [rad] に届きうるときだけ行う。
# 既定の刻み（0.1〜0.2 ms）では、筋力を上限まで一度に掛けても 1 ステップの回転は桁違いに小さいので、計算しない
# （1 回 15 µs ほど掛かり、指令のたびに 0.3 秒ほど続く）
AUTO_MUSCLE_ESTIMATE_MIN = 0.1 * AUTO_MAX_ROTATION
AUTO_MAX_SUBSTEPS = 256  # 細分の上限（これでも足りない速さは unresolved_step で知らせる）
# 湧いたエネルギーが収支の規模のこの割合だけ増えるたびに、以後の刻みを半分にする（リセットか設定変更まで続く）。
# 線形化の想定を外れた状態（索の接線剛性が上がる・姿勢で固有値が変わる）で陽解法が不安定になったときの受け皿。
AUTO_REFINE_REL = 1.0e-3
AUTO_REFINE_ABS = 1.0e-6  # ただしこの大きさ [J] 未満の増え方では細かくしない
AUTO_MAX_REFINE = 16  # 細かくする倍率の上限（ここに達しても湧き続ければ energy_created で知らせる）
OVERRUN_REARM = 0.5e-3  # 適用範囲の外に出た結節点が、これだけ内側へ戻るまでは同じ逸脱とみなす [m]
STRAIN_RUN_N = 200.0  # 実行中にこれを超える張力が出たら overstretched で知らせる（筋力の上限は 1 本 30 N）
# その確認の間隔 [s]（シミュレーションの時間。0.1 ms の刻みで 256 ステップ。張力の計算は 1 回 10 µs ほど掛かるので、
# 毎ステップは行わない）。ステップ数でなく時間で決める: 刻みが粗いと何秒も続く過大な張力を見逃し、細かいと一瞬の
# 張力を拾ってしまうため。
STRAIN_CHECK_TIME = 0.0256
STRAIN_WARN_N = 100.0  # 釣り合わせた後もこれを超える張力が残る姿勢は、物理的に取り得ない姿勢として警告する


@dataclass
class EngineConfig:
    ramp_time: float = 0.2  # ソフトアタッチの立ち上げ時間 [s]
    monitor: bool = True  # エネルギー収支・不連続・チャタリングの監視
    max_events: int = 2000  # 取り出されないまま溜められるイベント数の上限
    relax_nodes: bool = True  # 姿勢を与えたとき、結節点を紐の網の釣り合い位置へ移してから始める


def _smoothstep(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


class PathExtractor:
    """腱経路（ドラム上の円弧を含む）を描画用の線分列として取り出す。OpenGL 不要。"""

    def __init__(self, model: mujoco.MjModel):
        self._scene = mujoco.MjvScene(model, maxgeom=max(2000, 60 * model.ntendon + 200))
        self._opt = mujoco.MjvOption()
        for g in range(len(self._opt.tendongroup)):
            self._opt.tendongroup[g] = 1
        self._opt.tendongroup[1] = 0  # グループ 1 = レール端の係留索（補助要素）は描かない
        self._cam = mujoco.MjvCamera()
        self._pert = mujoco.MjvPerturb()
        self._tendon = int(mujoco.mjtObj.mjOBJ_TENDON)

    def segments(self, model: mujoco.MjModel, data: mujoco.MjData) -> dict[int, list[float]]:
        """腱 id -> [x0, y0, z0, x1, y1, z1, ...]（線分の両端点を並べた配列）。"""
        mujoco.mjv_updateScene(
            model, data, self._opt, self._pert, self._cam, int(mujoco.mjtCatBit.mjCAT_ALL), self._scene
        )
        out: dict[int, list[float]] = {}
        for i in range(self._scene.ngeom):
            g = self._scene.geoms[i]
            if int(g.objtype) != self._tendon:
                continue
            half = float(g.size[2])
            if half <= 0.0:
                continue
            px, py, pz = g.pos.tolist()  # float32 の配列 -> Python の float
            mat = g.mat
            ax, ay, az = float(mat[0][2]) * half, float(mat[1][2]) * half, float(mat[2][2]) * half
            out.setdefault(int(g.objid), []).extend((px - ax, py - ay, pz - az, px + ax, py + ay, pz + az))
        return out


class Engine:
    def __init__(self, scenario: Scenario, config: EngineConfig | None = None):
        self.config = config or EngineConfig()
        self.epoch = 0
        self.step_count = 0
        self.halted: str | None = None
        self.events: list[dict[str, Any]] = []
        self.dropped_events = 0
        self._ramps: dict[str, tuple[float, float, float]] = {}  # 索名 -> (開始時刻, 最終剛性, 最終減衰)
        self._lock_now: dict[str, float] = {}  # 保持中の関節 -> 現在の目標角 [rad]（駆動中は時間変化）
        self._lock_rate: dict[str, float] = {}  # 目標角を動かしている関節 -> 角速度 [rad/s]
        self._act_goal: dict[int, float] = {}  # 指令値へ追従中のアクチュエータ id -> 指令張力 [N]
        self.unresolved_steps = 0  # 関節の回転が大きすぎて経路の連続性を確認できなかったステップ数
        self._unresolved_run = False
        self.path_jumps = 0  # 細分して確かめた腱経路の不連続の件数
        self._cause = ""  # 適用中のコマンドの種類（rebuilt イベントに「何で作り直したか」を残す）
        self._energy_warned = False  # 今の収支の区間で「エネルギーが湧いた」を知らせたか
        self._q_seen: np.ndarray | None = None  # 経路監視が最後に見た姿勢
        self._scratch: mujoco.MjData | None = None  # 不連続の確認に使う作業用データ（モデルごと）
        self._scratch_model: mujoco.MjModel | None = None
        self._ledger = EnergyLedger()
        self._ledger_since = 0.0
        self._jumps = JumpDetector()
        self._chatter = ChatterDetector()
        self._driven = False  # 直前の刻みで保持角を動かしたか（その刻みの拘束の仕事は近似値）
        self._lock_settle = -math.inf  # この時刻までは、拘束の仕事を収支から逆算する（LOCK_SETTLE_TIME）
        self._energy_paused = False  # 直前の積分で、拘束の仕事を収支から逆算したか（その間、エネルギーの検査は働かない）
        self._strain_seen = 0  # 実行中の点検で、張力が続けて上限を超えていた回数
        self._strain_told = 0.0  # 最後に知らせたときの張力 [N]（倍になったら知らせ直す）
        self._health = HealthMonitor()
        self._refine = 1  # auto が実行中に決めた刻みの細分倍率（2 の冪。リセットか設定変更で 1 に戻る）
        self._refine_base = 0.0  # 最後に細かくした時点の「湧いたエネルギー」[J]
        self.substeps = 1  # 直前のステップを何回に分けて積分したか
        self._install(build_model(scenario))
        self._apply_initial_conditions()
        self._observe_reset()
        self._emit("built", relaxed=self._relaxed, unwound_turns=self._unwound, **self._build_info())

    # ------------------------------------------------------------------ 基本情報
    @property
    def scenario(self) -> Scenario:
        return self.built.scenario

    @property
    def time(self) -> float:
        return float(self.data.time)

    @property
    def timestep(self) -> float:
        """1 ステップの時間 [s]（細分して積分している最中も、この値は変わらない）。"""
        return self._dt

    def _build_info(self) -> dict[str, Any]:
        b = self.built
        return {
            "epoch": self.epoch, "model_hash": b.model_hash, "tissues": b.tissue_ids, "integrator": b.integrator,
            "integrator_reason": b.integrator_reason, "timestep": self.timestep,
            "timestep_requested": self.scenario.options.timestep,
            "omega_max_worst": b.omega_max_worst, "rate_max_worst": b.rate_max_worst, "warnings": list(b.warnings),
        }

    def _emit(self, kind: str, **payload: Any) -> None:
        if len(self.events) >= self.config.max_events and kind not in CRITICAL_EVENTS:
            self.dropped_events += 1
            return
        t = float(self.data.time) if hasattr(self, "data") else 0.0
        self.events.append({"type": kind, "step": self.step_count, "time": t, **payload})

    def drain_events(self) -> list[dict[str, Any]]:
        out, self.events = self.events, []
        if self.dropped_events:
            out.append({"type": "events_dropped", "step": self.step_count, "time": self.time, "count": self.dropped_events})
            self.dropped_events = 0
        return out

    # ------------------------------------------------------------------ モデルの据え付け
    def _install(self, built: BuiltModel) -> None:
        self.built = built
        self.model = built.model
        self.data = mujoco.MjData(self.model)
        self._dt = float(self.model.opt.timestep)
        every = max(1, round(STRAIN_CHECK_TIME / self._dt))  # 張力の点検の間隔 [ステップ]
        if getattr(self, "_strain_every", every) != every:
            # 刻みが変わると点検の時刻もずれる。前の刻みでの点検の直後に次の点検が来ることがあるので、
            # 「続けて 2 回」は数え直す（0.1 ms しか離れていない 2 回を「続けて」と数えない）
            self._strain_seen = 0
        self._strain_every = every
        self._adaptive = built.scenario.options.integrator == "auto"  # 積分器や刻みを指定されたら、そのとおりに積分する
        self._paths = PathExtractor(self.model)
        self._cable_ids = np.array(
            [s.tendon_id for s in built.strings.values() if s.kind == "cable"], dtype=int
        )
        self._string_by_tid = {s.tendon_id: s for s in built.strings.values()}
        stops = sorted((s for s in built.strings.values() if s.structural), key=lambda s: s.name)
        self._stop_names = [s.name for s in stops]
        self._stop_ids = np.array([s.tendon_id for s in stops], dtype=int)
        self._stop_rest = np.array([s.rest_length for s in stops], dtype=float)
        self._stop_last = [-math.inf] * len(stops)  # 係留索ごとの、最後に張っていた時刻 [s]
        # 引っ張り専用の索（自然長より長いときだけ力を出す腱）の番号と自然長。_substep_count が毎ステップ読むので、
        # NumPy の配列ではなく Python のリストで持つ（20 本ほどの配列では、そのほうが数倍速い）
        spring = built.model.tendon_lengthspring
        self._cab_idx = np.flatnonzero((spring[:, 0] == 0.0) & (spring[:, 1] > 0.0)).tolist()
        self._cab_rest = spring[:, 1].tolist()
        self._refresh_cable_lists()
        self._stop_active = [False] * len(stops)  # 「当たっている最中」とみなしている（知らせ済みの）係留索
        self._stop_any = False
        # 結節点が端止めを越えた先で、モデルが成り立たなくなる位置（ドラムの円筒・隣の経由点）。無ければ ±inf
        self._limits = node_travel_limits(self.model, built.nodes, built.strings, built.drums)
        names = sorted(self._limits)
        self._limit_at = [(float(built.nodes[n].x0), int(built.node_qpos[n])) for n in names]  # (x0, qpos の番号)
        # モデルを据え付けるたびに作り直す（= 範囲内から数え直す）。組み立て直しのときだけ、_rebuild が逸脱中の印を引き継ぐ
        self._travel = RangeMonitor(
            names,
            [self._limits[n].get("lo", (-math.inf,))[0] for n in names],
            [self._limits[n].get("hi", (math.inf,))[0] for n in names],
            OVERRUN_REARM,
        )
        self._joint_q = np.array([built.joint_qpos[j] for j in JOINTS], dtype=int)
        self._joint_v = np.array([built.joint_dof[j] for j in JOINTS], dtype=int)
        self._joint_v_list = [int(i) for i in self._joint_v]
        self._node_q = np.array(sorted(built.node_qpos.values()), dtype=int)
        self._node_v = np.array(sorted(built.node_dof.values()), dtype=int)
        tau = float(built.params.muscle_tau)
        self._act_alpha = 1.0 - math.exp(-self.timestep / tau) if tau > 0.0 else 1.0
        self._act_alpha_now = self._act_alpha  # 細分して積分している間は、細分 1 回ぶんの値
        self._muscle_cap = self._muscle_acceleration_cap()

    def _imposed_angle(self, joint: str, rad: float, unwound: dict[str, int]) -> float:
        """外から与える関節角。周回を覚えている要素（ドラムに巻く索・関節ばね）がある関節では主値に畳む。

        組織の付いた関節を「何周も回した姿勢」に置くことは、索をその周回数ぶんドラムに巻き付けた
        （数十 mm 引き伸ばした）状態を意味し、物理的に取り得ない。姿勢として意味を持つのは主値だけ。
        何も付いていない関節は周回数に意味が無いので、与えられた値をそのまま使う。
        """
        if joint in self.built.turn_holding:
            principal = math.remainder(rad, 2.0 * math.pi)
            if principal != rad:
                unwound[joint] = round((rad - principal) / (2.0 * math.pi))
                return principal
        return rad

    def _relax_nodes(self) -> dict[str, Any] | None:
        """関節角を固定したまま、結節点を紐の網の釣り合い位置へ移す（準静的な初期化）。

        関節の姿勢だけを外から与えると、結節点は元の位置に取り残され、索が数 mm 引き伸ばされた
        （数百 N の張力を持つ）非物理的な状態から始まってしまう。結節点は軽く（0.5 g）、関節より
        桁違いに速く釣り合うので、姿勢を与えた時点で釣り合わせておくのが物理的に正しい初期条件になる。

        解き方: 関節に巨大な付加慣性を与えて動かなくし、速度 0 から陰的積分（discrete）の 1 ステップを
        繰り返す。速度 0 からの陰的 1 ステップは Δq = (M/h² + C/h + K)⁻¹ f、つまり減衰付きニュートン法の
        1 反復に等しい。エンジン本体と同じ力の計算（引っ張り専用の索・筋力・重力）をそのまま使う。
        索がすべてたるんでいる結節点には自重程度の力しか掛からないので、その場に残す
        （レール上を滑っていくのは動力学に任せる）。
        """
        m, d = self.model, self.data
        if not self._node_q.size:
            self._check_pose_strain(cable_tensions(m, d))  # 結節点の無いモデル（関節の受動組織だけ、など）でも姿勢は点検する
            return None
        opt = m.opt
        saved = (opt.integrator, opt.timestep, m.dof_armature[self._joint_v].copy())
        q_joint, v_all, time = d.qpos[self._joint_q].copy(), d.qvel.copy(), float(d.time)
        start = d.qpos[self._node_q].copy()
        opt.integrator, opt.timestep = mujoco.mjtIntegrator.mjINT_DISCRETE, RELAX_STEP
        m.dof_armature[self._joint_v] = RELAX_ARMATURE
        iterations, converged = 0, False
        try:
            for iterations in range(RELAX_MAX_ITER + 1):
                d.qvel[:] = 0.0
                mujoco.mj_forward(m, d)
                if float(np.abs(d.qfrc_smooth[self._node_v]).max()) < RELAX_FORCE_TOL:
                    converged = True
                    break
                if iterations == RELAX_MAX_ITER:
                    break
                before = d.qpos[self._node_q].copy()
                mujoco.mj_step(m, d)
                d.qpos[self._joint_q] = q_joint
                if not np.isfinite(d.qpos).all():
                    d.qpos[self._node_q] = start  # 収束しない特異な配置: 元の位置から動力学に任せる
                    break
                move = d.qpos[self._node_q] - before
                biggest = float(np.abs(move).max())
                if biggest > RELAX_MAX_MOVE:
                    # 索がたるんでいて一定の筋力だけが掛かる結節点は、剛性が無いので 1 反復で数十 mm 飛ぶ。
                    # レール端を飛び越えないよう歩幅を抑える（端に着けば係留索の剛性でニュートン法が効く）。
                    d.qpos[self._node_q] = before + move * (RELAX_MAX_MOVE / biggest)
                if float(np.abs(d.qpos[self._node_q] - before).max()) < RELAX_TOL:
                    converged = True
                    break
        finally:
            opt.integrator, opt.timestep = saved[0], saved[1]
            m.dof_armature[self._joint_v] = saved[2]
        d.qvel[:] = v_all
        d.qvel[self._node_v] = 0.0
        d.time = time
        d.qacc_warmstart[:] = 0.0
        mujoco.mj_forward(m, d)
        self._health.reset(d)  # 反復中にエンジンが出した警告は、本番の発散検出に数えない
        moved = float(np.abs(d.qpos[self._node_q] - start).max())
        tension = cable_tensions(m, d)
        info = {"iterations": iterations, "converged": converged, "moved_mm": moved * 1e3,
                "residual_N": float(np.abs(d.qfrc_smooth[self._node_v]).max()),
                "max_tension_N": float(tension.max()) if tension.size else 0.0}
        self._check_pose_strain(tension)
        return info

    def _check_pose_strain(self, tension: np.ndarray) -> None:
        """与えられた姿勢（初期姿勢、set_pose）で、索が大きく引き伸ばされたままになっていないか。"""
        worst = float(tension.max()) if tension.size else 0.0
        # 実行中の点検は、この姿勢から数え直す。いまの張力を既に知らせた値として覚えておく（同じことを繰り返し
        # 知らせない。倍になったら知らせ直す）。姿勢を戻して張力が消えたなら、次に超えたときはすぐ知らせる。
        self._strain_seen = 0
        self._strain_told = worst if worst > STRAIN_RUN_N else 0.0
        if worst > STRAIN_WARN_N:
            self._emit("overstretched", max_tension_N=worst,
                       string=self._string_by_tid[int(tension.argmax())].name, phase="pose")

    def _apply_initial_conditions(self) -> None:
        sc, b, d = self.scenario, self.built, self.data
        mujoco.mj_resetData(self.model, d)
        self._lock_now = {j: math.radians(deg) for j, deg in sc.locked_joints_deg.items()}
        self._lock_rate = {}
        for joint, rad in self._lock_now.items():  # 保持する関節は保持角から始める
            d.qpos[b.joint_qpos[joint]] = rad
        self._unwound: dict[str, int] = {}
        for joint, deg in sc.initial_pose_deg.items():
            if joint not in self._lock_now:
                d.qpos[b.joint_qpos[joint]] = self._imposed_angle(joint, math.radians(deg), self._unwound)
        for joint, deg_s in sc.initial_velocity_deg_s.items():
            if joint not in self._lock_now:
                d.qvel[b.joint_dof[joint]] = math.radians(deg_s)
        self._act_goal = {}
        for muscle, force in sc.muscle_forces.items():
            if muscle in b.muscles:
                d.ctrl[b.muscles[muscle]] = min(force, b.strings[muscle].fmax)
        mujoco.mj_forward(self.model, d)
        self._relaxed = self._relax_nodes() if self.config.relax_nodes else None

    def _clear_counters(self) -> None:
        """診断の件数を 0 に戻す。時刻 0 からやり直すとき（リセット、シナリオの読み込み）だけ呼ぶ。

        組織の張り付けや設定変更（モデルの作り直し）では戻さない: 同じ実行の中で起きた異常は見え続けるべきなので。
        """
        self.path_jumps = 0
        self.unresolved_steps = 0
        self._unresolved_run = False
        self._jumps.count = 0
        self._chatter.count = 0
        self._strain_seen = 0
        self._strain_told = 0.0
        self._lock_settle = -math.inf  # 時刻が 0 に戻るので、前の実行の「落ち着くまで」を持ち越さない
        self._refine = 1
        self.substeps = 1

    def _observe_reset(self) -> None:
        self._multistage = self.built.integrator == "RK4"
        self._good_state = np.empty(mujoco.mj_stateSize(self.model, _STATE_SPEC))
        mujoco.mj_getState(self.model, self.data, self._good_state, _STATE_SPEC)
        self._health.reset(self.data)
        self._ledger.reset(self.model, self.data)
        self._ledger_since = self.time
        self._jumps.reset(self.model, self.data)
        self._q_seen = self.data.qpos.copy()
        self._energy_warned = False
        self._energy_paused = False
        self._refine_base = 0.0
        self._chatter.reset(self.model, self.data)
        # 最初の観測で、端に当たっている結節点を 1 回ずつ知らせる
        self._stop_last = [-math.inf] * len(self._stop_names)
        self._stop_active = [False] * len(self._stop_names)
        self._stop_any = False

    def _stops_taut(self) -> set[str]:
        """いま張っているレール端の係留索（= 端に当たっている結節点）の名前。"""
        if not self._stop_ids.size:
            return set()
        taut = self.data.ten_length[self._stop_ids] > self._stop_rest
        return {self._stop_names[i] for i in np.flatnonzero(taut)}

    def _report_jumps(self, candidates) -> None:
        """一次判定が挙げた候補を、前の姿勢から今の姿勢までを細分して確かめ、本当の不連続だけを報告する。"""
        m, d = self.model, self.data
        if self._q_seen is None or self._q_seen.shape != d.qpos.shape:
            return
        if self._scratch_model is not m:
            self._scratch, self._scratch_model = mujoco.MjData(m), m
        tids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TENDON, ev.tendon) for ev in candidates]
        sizes = path_discontinuity(m, self._scratch, self._q_seen, d.qpos, tids)
        for ev, size in zip(candidates, sizes, strict=True):
            if abs(size) > PATH_JUMP_CONFIRM:
                self.path_jumps += 1
                self._emit("path_jump", tendon=ev.tendon, size_mm=float(size) * 1e3, length_mm=ev.length * 1e3,
                           **self._jump_cause(ev.tendon))

    def _jump_cause(self, string_name: str) -> dict:
        """経路が跳んだ索について、原因になった結節点が分かれば返す（分からなければ空）。

        結節点はレール端の索（端止め）で止めているだけなので、端止めが負荷に負けて数 mm 伸びると、結節点が
        モデルの想定していない場所に出る。経路が不連続になるのは次の 2 通りで、どちらもモデルの適用範囲の外である。

        * その索が巻くドラムの円筒の内側に結節点が入る（``drum``）。MuJoCo は経由点が円筒の内側にあると巻き付けを
          やめるので、そこで腱長が数 mm 跳ぶ。
        * 同じ索の隣の経由点を結節点が通り抜ける（``via``）。その区間の長さが 0 を通って折れ、引く向きが反転する。

        関節の粘性を付けていれば、筋力を上限にしても届かない（無作為な 210 組で、余裕の 4 割ほどまで）。
        粘性を付けずに屈筋を上限の力でいきなり引くと、既定の減衰でも届くことがある（B が経由点を 0.2〜0.8 mm
        通り抜ける。T がドラムに入るのは、初期姿勢を選んだ場合に限られた）。索・端止め・筋の減衰をすべて 0 に
        すると、もっと簡単に起こる。跳ぶ直前と直後の姿勢の両方で調べる。
        """
        m, b = self.model, self.built
        string = b.strings.get(string_name)
        if string is None:
            return {}
        nodes = {info.site: info for info in b.nodes.values()}
        path = list(string.path)
        drums = [b.drums[target] for kind, target in path if kind == "spool" and target in b.drums]
        on_path = [(i, nodes[target]) for i, (kind, target) in enumerate(path) if kind == "site" and target in nodes]
        if not on_path:
            return {}

        def site_id(name: str) -> int:
            return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, name)

        cause: dict = {}
        along: dict[tuple[str, str], float] = {}  # (結節点, 経由点) -> レール方向に測った経由点までの距離（前の姿勢）
        for first, q in ((True, self._q_seen), (False, self.data.qpos)):
            self._scratch.qpos[:] = q
            mujoco.mj_kinematics(m, self._scratch)
            for index, node in on_path:
                x = node.x0 + float(q[b.node_qpos[node.name]])
                overrun_mm = max(node.lo - x, x - node.hi) * 1e3
                site = self._scratch.site_xpos[site_id(node.site)]
                for drum in drums:
                    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, drum.geom)
                    rel = site - self._scratch.geom_xpos[gid]
                    axis = self._scratch.geom_xmat[gid].reshape(3, 3)[:, 2]
                    radial = rel - axis * float(rel @ axis)
                    if float(np.linalg.norm(radial)) < float(m.geom_size[gid, 0]) and overrun_mm > cause.get("overrun_mm", -math.inf):
                        cause = {"node": node.name, "drum": drum.name, "overrun_mm": overrun_mm}
                rail = self._scratch.xaxis[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, node.joint)]
                for neighbour in (index - 1, index + 1):
                    if not 0 <= neighbour < len(path) or path[neighbour][0] != "site" or path[neighbour][1] in nodes:
                        continue
                    rel = self._scratch.site_xpos[site_id(path[neighbour][1])] - site
                    ahead = float(rel @ rail)
                    key = (node.name, path[neighbour][1])
                    if first:
                        along[key] = ahead
                    elif (along.get(key, ahead) * ahead < 0.0 and float(np.linalg.norm(rel - rail * ahead)) < 1.0e-3
                          and not cause):
                        cause = {"node": node.name, "via": path[neighbour][1], "overrun_mm": overrun_mm}
        return cause

    def _after_state_edit(self) -> None:
        """状態を外から書き換えた後、収支と経路監視の基準を取り直す。"""
        mujoco.mj_getState(self.model, self.data, self._good_state, _STATE_SPEC)
        self._ledger.rebase(self.model, self.data)
        self._ledger_since = self.time
        self._jumps.reset(self.model, self.data)
        self._q_seen = self.data.qpos.copy()
        self._energy_warned = False
        self._refine_base = 0.0
        self._chatter.reset(self.model, self.data)

    # ------------------------------------------------------------------ ステップ
    def step(self, n: int = 1) -> int:
        """最大 ``n`` ステップ進める。発散を検出したらその場で止まる。実行したステップ数を返す。

        integrator="auto" のときは、関節が速く回っている間と、数値誤差でエネルギーが湧いた後、1 ステップを
        何回かに分けて積分する（:meth:`_substep_count`）。ステップの数え方と時刻の進み方は変わらない。
        状態だけから決めるので、同じ操作列は同じ結果になる。
        """
        m = self.model
        done = 0
        for _ in range(n):
            if self.halted:
                break
            k = self._substep_count() if self._adaptive else 1
            self.substeps = k
            mark = self._mark_step()
            try:
                # try の中で書き換える（外だと、その直後の割り込みで刻みが細分のまま残る）。細分しないステップでも
                # 書く: 下の finally の途中で中断されて細分の値が残っていても、次のステップがここで正す
                m.opt.timestep = self._dt / k
                self._act_alpha_now = self._act_alpha if k == 1 else 1.0 - (1.0 - self._act_alpha) ** (1.0 / k)
                if not all(self._advance(i == 0, i == k - 1) for i in range(k)):
                    break
            except BaseException:
                # ステップの途中で例外（監視の不具合、割り込みなど）: ステップの切れ目に戻してから上げ直す。
                # 戻さないと、時刻だけが刻みの途中まで進み、以後の全ステップが切れ目からずれる。
                m.opt.timestep = self._dt
                self._rewind_step(mark)
                raise
            finally:
                if k > 1:
                    m.opt.timestep = self._dt
                    self._act_alpha_now = self._act_alpha
            done += 1
        return done

    def _mark_step(self) -> tuple[Any, ...]:
        """ステップの始めに、状態（_good_state）の外に持っている「途中まで進めるもの」を控える。"""
        ramps = (dict(self._ramps), self.model.tendon_stiffness.copy(), self.model.tendon_damping.copy()) if self._ramps else None
        return (self.step_count, float(self.data.time), dict(self._lock_now), dict(self._lock_rate), dict(self._act_goal),
                self._lock_settle, ramps, len(self.events), self.dropped_events, self.built.model_hash)

    def _rewind_step(self, mark: tuple[Any, ...]) -> None:
        """例外で中断したステップを、その切れ目に戻す。

        最後の積分まで済んでいれば（状態を控え終えていれば）、そのステップは完了したものとして数える。済んでいなければ
        ステップごと巻き戻し、状態の外に持っているもの（保持角の駆動、筋力の指令の残り、立ち上げ中の索の剛性、
        このステップが出したイベント）も、ステップの始めの値に戻す。戻さないと、時間が進まないのに保持角だけが進み、
        やり直したステップが同じイベントをもう一度出す。
        """
        m, d = self.model, self.data
        count, start, lock_now, lock_rate, act_goal, settle, ramps, events, dropped, model_hash = mark
        mujoco.mj_setState(m, d, self._good_state, _STATE_SPEC)
        completed = float(d.time) > start + 0.5 * self._dt
        self.step_count = count + (1 if completed else 0)
        if not completed:
            for kept, saved in ((self._lock_now, lock_now), (self._lock_rate, lock_rate), (self._act_goal, act_goal)):
                kept.clear()
                kept.update(saved)
            self._lock_settle = settle
            for joint, now in lock_now.items():
                m.eq_data[self.built.lock_eq[joint], 0] = now
            if ramps is not None:
                self._ramps.clear()
                self._ramps.update(ramps[0])
                m.tendon_stiffness[:] = ramps[1]
                m.tendon_damping[:] = ramps[2]
                self._refresh_cable_lists()
            del self.events[events:]
            self.dropped_events = dropped
            self.built.model_hash = model_hash  # 巻き戻したステップの中で着いた・立ち上げが済んだ場合に取り直した分
        mujoco.mj_forward(m, d)
        with contextlib.suppress(Exception):  # 監視そのものが壊れていても、元の例外を上げる
            self._after_state_edit()

    def _substep_count(self) -> int:
        """次の 1 ステップを何回に分けて積分するか（2 の冪）。"""
        k = self._refine
        qvel, qacc, dt = self.data.qvel, self.data.qacc, self._dt
        # このステップの終わりの速さの見積もり（いまの加速度が続くとして）で測る。静止から強い力で動き出す
        # 最初のステップは、いまの速さ（0）だけ見ていると粗いまま積分してしまう。
        if self._act_goal and self._act_alpha * self._muscle_cap * dt * dt > AUTO_MUSCLE_ESTIMATE_MIN * k:
            # 筋力が指令値へ向かっている途中: いまの加速度は「前のステップまでの筋力」のもので、このステップは
            # それより大きい力を掛ける。増える分の加速度を足した値と、いまの値の、大きいほうで見積もる。
            # 保持している関節は除く: 増える力は保持（拘束）が受け止めるので、関節は回らない。入れると、全部の関節を
            # 保持した指でも筋力を指令するたびに細分が働く（粗い刻みでは、細分の有無で結果が変わっていた）。
            # 一部だけ保持した指では、残りの関節の見積もりは向きまで外れることがある（隣が動かないぶん、逆向きに
            # 強く回る）。いまの加速度と打ち消し合わせず、大きさを足す
            more = self._muscle_step_acceleration()
            held = {self.built.joint_dof[j] for j in self._lock_now}
            if held:
                rotation = max(
                    abs(qvel[i]) + (abs(qacc[i]) if i in held else abs(qacc[i]) + abs(more[i])) * dt for i in self._joint_v_list
                ) * dt / k
            else:
                rotation = max(
                    abs(qvel[i]) + max(abs(qacc[i]), abs(qacc[i] + more[i])) * dt for i in self._joint_v_list
                ) * dt / k
        else:
            rotation = max(abs(qvel[i]) + abs(qacc[i]) * dt for i in self._joint_v_list) * dt / k
        while rotation > AUTO_MAX_ROTATION and k < AUTO_MAX_SUBSTEPS:
            k *= 2
            rotation *= 0.5
        if k == self._refine and self._cab_idx:
            # 張った直後（またはこのステップの中で張る）の索が速く伸びているか。AUTO_TANGENT_RATIO の注記を参照。
            # 条件: このステップの終わりには張っていて（x + v·dt > 0）、減衰の力 c·v がばねの力 k·x の定数倍より大きい
            # （まだたるんでいる索は k·x を 0 と数える。減衰が 0 の索は c·v = 0 なので当たらない）
            length, velocity = self.data.ten_length.tolist(), self.data.ten_velocity.tolist()
            rest, damping, limit = self._cab_rest, self._cab_c, self._cab_rk
            for i in self._cab_idx:
                v = velocity[i]
                if v > 0.0:
                    x = length[i] - rest[i]
                    if x + v * dt > 0.0:
                        force = damping[i] * v
                        if force > 0.0 and force > limit[i] * x:
                            k *= 2
                            break
        return k

    def _muscle_step_acceleration(self) -> np.ndarray:
        """このステップで増える筋力ぶんの加速度 M⁻¹ Jᵀ ΔF [rad/s², m/s²]（指令値へ 1 次遅れで近づいている途中だけ呼ぶ）。

        筋は状態に依らない力源なので、滑らかな運動方程式は筋力について 1 次式で、増分だけを質量行列で割ればよい
        （``mj_forward`` をやり直さない）。保持（拘束）が受け止める分は差し引かない。保持された関節の値は使わない
        （呼ぶ側で除く）。ほかの関節が保持されていると、保持されていない関節の値は実際と大きさも向きも違うことが
        ある（FDP だけの指で DIP を保持すると、PIP は見積もりと逆向きに回る）。呼ぶ側は大きさだけを目安に使う。
        """
        m, d = self.model, self.data
        force = np.zeros((1, m.nv))
        ctrl, alpha = d.ctrl, self._act_alpha
        for act, goal in self._act_goal.items():
            delta = (goal - float(ctrl[act])) * alpha * float(m.actuator_gainprm[act, 0])
            adr = int(d.moment_rowadr[act])
            end = adr + int(d.moment_rownnz[act])
            force[0, d.moment_colind[adr:end]] += d.actuator_moment[adr:end] * delta
        out = np.zeros((1, m.nv))
        mujoco.mj_solveM(m, d, out, force)
        return out[0]

    def _muscle_acceleration_cap(self) -> float:
        """筋力を上限まで一度に掛けたときの関節の角加速度の目安 [rad/s²]（基準姿勢での値の 10 倍。筋が無ければ 0）。

        _substep_count が「筋力の増分を見積もる必要があるか」を決めるのに使う。姿勢によって質量行列とモーメント
        アームが変わる分は、10 倍の余裕で見ている。モデルだけで決まる（状態に依らない）。
        """
        m = self.model
        if not self.built.muscles:
            return 0.0
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        total = np.zeros(m.nv)
        for muscle, act in self.built.muscles.items():
            force = np.zeros((1, m.nv))
            adr = int(d.moment_rowadr[act])
            end = adr + int(d.moment_rownnz[act])
            scale = float(m.actuator_gainprm[act, 0]) * float(self.built.strings[muscle].fmax)
            force[0, d.moment_colind[adr:end]] = d.actuator_moment[adr:end] * scale
            out = np.zeros((1, m.nv))
            mujoco.mj_solveM(m, d, out, force)
            total += np.abs(out[0])
        return 10.0 * max(float(total[i]) for i in self._joint_v_list)

    def _refresh_cable_lists(self) -> None:
        """索の減衰と（AUTO_TANGENT_RATIO × 剛性）を、モデルから読み直す（組み立て時と、立ち上げで値を変えたとき）。"""
        m = self.model
        self._cab_c = m.tendon_damping.tolist()
        self._cab_rk = (AUTO_TANGENT_RATIO * m.tendon_stiffness).tolist()

    def _advance(self, first: bool, last: bool) -> bool:
        """積分を 1 回進める（細分していなければ 1 ステップそのもの）。発散して停止したら False。"""
        m, d = self.model, self.data
        if self._ramps:
            self._update_ramps()
        self._driven = bool(self._lock_rate)
        if self._driven:
            self._drive_locks()
        if self._act_goal:
            self._drive_muscles()
        mujoco.mj_step(m, d)
        reason = self._health.check(d)
        if reason:
            # 発散した値を配信しない: 直前の健全な状態（ステップの切れ目）に戻して停止する（自動で再開はしない）
            warnings = self._health.warnings(d)
            bad_time = float(d.time)
            mujoco.mj_setState(m, d, self._good_state, _STATE_SPEC)
            mujoco.mj_forward(m, d)
            if not first:
                self.step_count -= 1  # 細分の途中で止まった: このステップは完了していない
            self.halted = reason
            self._emit("halted", reason=reason, warnings=warnings, at_time=bad_time)
            return False
        if first:
            self.step_count += 1
        if last:
            mujoco.mj_getState(m, d, self._good_state, _STATE_SPEC)
        monitor = self.config.monitor
        if monitor and not self._multistage and self._lock_now:
            # 1 段法では、保持の拘束がした仕事を「この刻みで実際に掛かった力」から厳密に数えられる
            self._ledger.capture_step_force(d)
        # 派生量（腱長・エネルギー・受動力）を新しい状態に揃える。mj_step 直後は 1 段前の値のため。
        mujoco.mj_forward(m, d)
        if monitor:
            self._observe(last)
        return True

    def _observe(self, last: bool = True) -> None:
        """積分 1 回ぶんの監視。``last`` は、ステップの最後の積分か（細分していなければ常に真）。"""
        m, d = self.model, self.data
        ledger = self._ledger
        # 保持角を動かした刻み: 1 段法は実際に掛かった拘束力から厳密に数える（step で採取済み）。
        # RK4 は刻みの中の拘束力の変化を外から追えないので、その刻みの拘束の仕事は収支から逆算する。
        # 保持を掛けた・止めた直後は、拘束が関節の運動エネルギーを 2 ms ほどで吸い取る。その仕事は刻み両端の
        # 仕事率からは 0.1 % ほどしか合わず、減衰の無い指では「湧いたエネルギー」に見える（細分が誤って働く）。
        # 保持が 1 つも無ければ、逆算する拘束の仕事も無い（保持を解いた直後に、収支の残差を拘束の仕事に付け替えない）
        self._energy_paused = self._multistage and bool(self._lock_now) and (self._driven or d.time <= self._lock_settle)
        ledger.update(m, d, infer_constraint=self._energy_paused)
        if self._adaptive:
            grown = ledger.created - self._refine_base
            if grown < 0.0:
                self._refine_base = ledger.created  # 収支を取り直した
            elif (grown > AUTO_REFINE_ABS and grown > AUTO_REFINE_REL * ledger.scale
                  and self._refine < AUTO_MAX_REFINE):
                self._refine_base = ledger.created
                self._refine *= 2
                self.substeps = max(self.substeps, self._refine)  # 表示が「固定した倍率より粗い」と食い違わないように
                self._emit("step_refined", factor=self._refine, timestep=self._dt / self._refine,
                           created_mJ=ledger.created * 1e3, relative=ledger.created / ledger.scale)
        if (not self._energy_warned and ledger.created > ENERGY_WARN_ABS
                and ledger.created > ENERGY_WARN_REL * ledger.scale):
            # 数値誤差で力学的エネルギーが増えた。減衰の無い系を強い力で振り回すと、1 次精度の陰解法で起きる。
            self._energy_warned = True
            self._emit("energy_created", created_mJ=ledger.created * 1e3, relative=ledger.created / ledger.scale,
                       integrator=self.built.integrator)
        if m.ntendon and float(np.abs(d.qvel[self._joint_v]).max()) * m.opt.timestep > UNRESOLVED_ROTATION:
            # 1 ステップで関節が大きく回ると経路長の変化を線形に追えず、連続性の判定ができない。
            # 飛びとして誤って数えず、「刻みが粗すぎる」ことを別のイベントで知らせる（連続する間は 1 回だけ）。
            if not self._unresolved_run:
                self._emit("unresolved_step", deg_per_step=math.degrees(
                    float(np.abs(d.qvel[self._joint_v]).max()) * m.opt.timestep))
            self._unresolved_run = True
            self.unresolved_steps += 1
            self._jumps.reset(m, d)
        else:
            self._unresolved_run = False
            candidates = self._jumps.update(m, d, self.step_count)
            if candidates:
                self._report_jumps(candidates)
        self._q_seen = d.qpos.copy()
        for tid in self._chatter.update(m, d):
            self._emit("tension_chatter", tendon=self._string_by_tid[tid].name)
        if self._stop_ids.size:
            # たるんだ結節点は、指が振れるたびにレール端で跳ね返る（毎秒 10〜40 回）。1 回の接触の間は
            # 知らせを繰り返さない: 係留索が STOP_REARM_TIME たるみ続けるまでは「当たっている最中」とみなす。
            # シミュレーションの時刻だけで決めるので、同じ操作列なら同じイベント列になる（刻みを変えても窓の長さは同じ）。
            hit = d.ten_length[self._stop_ids] > self._stop_rest
            if self._stop_any or hit.any():
                now, last, active = float(d.time), self._stop_last, self._stop_active
                still = False
                for i, taut in enumerate(hit.tolist()):
                    if taut:
                        if not active[i]:
                            active[i] = True
                            self._emit("node_stop", string=self._stop_names[i])
                        last[i] = now
                        still = True
                    elif active[i]:
                        if now - last[i] > STOP_REARM_TIME - 1.0e-9:
                            active[i] = False
                        else:
                            still = True
                self._stop_any = still
        if self._limit_at:
            # 端止めが負荷に負けて、結節点がモデルの成り立たない場所まで出ていないか（出たら、それ以降の結果は信頼できない）
            qpos = d.qpos
            for name, end in self._travel.update([x0 + qpos[i] for x0, i in self._limit_at]):
                node = self.built.nodes[name]
                position = node.x0 + float(d.qpos[self.built.node_qpos[name]])
                _, kind, target = self._limits[name][end]
                overrun = position - node.hi if end == "hi" else node.lo - position
                self._emit("node_overrun", node=name, end=end, overrun_mm=overrun * 1e3, **{kind: target})
        if last and self.step_count % self._strain_every == 0 and m.ntendon:
            # 何周も回した関節に索を張り付けた・保持角の駆動で索を巻き取った、などで張力が桁違いになっていないか。
            # 点検は STRAIN_CHECK_TIME ごと（細分していても 1 ステップに 1 回まで）。続けて 2 回超えていたら知らせる（掌側板に一瞬ぶつかっただけの
            # 張力は、点検がたまたま重なったときだけ知らせることになるので数えない）。知らせた後は、張力が倍に
            # なるたびに知らせ直す（巻き取りが続いているのに、最初の値のまま黙らない）。
            tension = cable_tensions(m, d)
            worst = float(tension.max())
            if worst > STRAIN_RUN_N:
                self._strain_seen += 1
                if self._strain_seen >= 2 and (self._strain_told == 0.0 or worst >= 2.0 * self._strain_told):
                    self._strain_told = worst
                    self._emit("overstretched", max_tension_N=worst,
                               string=self._string_by_tid[int(tension.argmax())].name, phase="run")
            else:
                self._strain_seen = 0
                if worst < 0.5 * STRAIN_RUN_N:
                    self._strain_told = 0.0

    def _drive_muscles(self) -> None:
        """能動張力を指令値へ 1 次遅れで近づける（筋力は瞬時には変わらない）。"""
        ctrl, a = self.data.ctrl, self._act_alpha_now
        for act in list(self._act_goal):
            goal = self._act_goal[act]
            now = float(ctrl[act])
            now += (goal - now) * a
            if abs(goal - now) <= 1e-6 * max(1.0, abs(goal)):
                now = goal
                del self._act_goal[act]
            ctrl[act] = now

    def _set_muscle_goal(self, act: int, goal: float) -> None:
        if self._act_alpha >= 1.0 or float(self.data.ctrl[act]) == goal:
            self.data.ctrl[act] = goal
            self._act_goal.pop(act, None)
        else:
            self._act_goal[act] = goal

    def _drive_locks(self) -> None:
        """保持角を目標へ一定角速度で動かす（保持したまま関節を他動的に動かす操作）。"""
        m, h = self.model, float(self.model.opt.timestep)  # 細分して積分している間は、細分 1 回ぶんの時間
        goals = self.scenario.locked_joints_deg
        arrived = False
        for joint in list(self._lock_rate):
            goal, now, rate = math.radians(goals[joint]), self._lock_now[joint], self._lock_rate[joint]
            step = rate * h
            if abs(goal - now) <= step:
                now = goal
                del self._lock_rate[joint]
                arrived = True
                self._lock_settle = float(self.data.time) + LOCK_SETTLE_TIME
                self._emit("lock_reached", joint=joint, deg=goals[joint])
            else:
                now += math.copysign(step, goal - now)
            self._lock_now[joint] = now
            m.eq_data[self.built.lock_eq[joint], 0] = now
        if arrived:
            self._refresh_hash_if_idle()

    def _refresh_hash_if_idle(self) -> None:
        """保持角の駆動も索の立ち上げも無いとき、モデルの識別子をいまのモデルから取り直す。

        保持角（eq_data）と立ち上げ中の剛性はモデルの一部。どちらも落ち着いた時点で、モデルはいまの
        シナリオから作り直したものと同じになる（途中の値で取ったハッシュを残さない）。
        """
        if not self._lock_rate and not self._ramps:
            opt = self.model.opt
            now, opt.timestep = float(opt.timestep), self._dt  # 細分して積分している最中でも、1 ステップの刻みで取る
            try:
                self.built.model_hash = model_digest(self.model, self.built.params)
            finally:
                opt.timestep = now

    def _update_ramps(self) -> None:
        m, d, t, ramp = self.model, self.data, self.time, self.config.ramp_time
        finished = []
        work = 0.0
        for name, (t0, k, c) in self._ramps.items():
            s = _smoothstep((t - t0) / ramp) if ramp > 0 else 1.0
            tid = self.built.strings[name].tendon_id
            # 伸びている索の剛性を上げると、その場でばねの位置エネルギーが ½·Δk·(伸び)² だけ増える。
            # これは「張り付け」という操作が系にした仕事なので、収支には外からの仕事として入れる
            # （入れないと、立ち上げのたびに「エネルギーが湧いた」と誤って数えてしまう）。
            lo, hi = m.tendon_lengthspring[tid]
            stretch = max(float(d.ten_length[tid] - hi), float(lo - d.ten_length[tid]), 0.0)
            work += 0.5 * (k * s - float(m.tendon_stiffness[tid])) * stretch * stretch
            m.tendon_stiffness[tid] = k * s
            m.tendon_damping[tid] = c * math.sqrt(s)
            if s >= 1.0:
                finished.append(name)
        self._refresh_cable_lists()
        if work:
            self._ledger.add_external_work(work)
        for name in finished:
            del self._ramps[name]
        if finished and not self._ramps:
            # 立ち上げが済んだら収支を取り直す（以後の「湧いた量」「散逸した量」は、出来上がった系について数える）
            mujoco.mj_forward(m, d)
            self._ledger.rebase(m, d)
            self._ledger_since = t
            self._energy_warned = False  # 新しい区間でまた湧いたら、もう一度知らせる
            self._refresh_hash_if_idle()  # 立ち上げ途中の剛性で取ったハッシュを残さない
            self._emit("ramp_done", strings=finished)

    # ------------------------------------------------------------------ コマンド
    def apply(self, command: dict[str, Any]) -> dict[str, Any]:
        """コマンドを 1 つ適用する。不正なら :class:`CommandError`（状態は変わらない）。"""
        if not isinstance(command, dict) or not isinstance(command.get("type"), str):
            raise CommandError("command must be an object with a 'type' field (a string)")
        kind = command["type"]
        handler = getattr(self, f"_cmd_{kind}", None)
        if handler is None:
            raise CommandError(f"unknown command type: {brief(kind)}")
        args = {k: v for k, v in command.items() if k != "type"}
        # 引数の名前は呼ぶ前に確かめる（Python の TypeError の文面は、送られてきた名前と内部の関数名を含む）
        known, required = _command_arguments(type(self), kind)
        unknown = [k for k in args if not isinstance(k, str) or k not in known]
        if unknown:
            raise CommandError(f"bad arguments for {kind}: unknown argument {brief(unknown[0])}")
        missing = [k for k in required if k not in args]
        if missing:
            raise CommandError(f"bad arguments for {kind}: missing argument {missing[0]}")
        self._cause = kind
        # エラーの文には、送られてきた値を長々と書き戻さない（長さに上限を付け、UTF-8 にできない文字を残さない）。
        # 各ハンドラは値を検査し終えてから状態を書き換えるので、ここで拾った時点では状態は変わっていない。
        try:
            result = handler(**args)
        except CommandError as e:
            raise CommandError(_clip_text(str(e))) from None
        except ModelBuildError as e:
            raise CommandError(_clip_text(str(e))) from None
        except RecursionError:
            raise CommandError(f"bad arguments for {kind}: values are nested too deeply") from None
        except (TypeError, ValueError, AttributeError, OverflowError) as e:
            # 型の合わない引数（辞書のはずが配列、float に入らない巨大な整数、名前の違う引数など）。
            # Python の文面に出る内部の関数名（Engine._cmd_xxx()）は取り除く。
            text = re.sub(r"^[\w.]*_cmd_\w+\(\) ", "", str(e))
            raise CommandError(_clip_text(f"bad arguments for {kind}: {text}")) from None
        return result or {}

    def _joint(self, joint: str) -> str:
        if not isinstance(joint, str) or joint not in JOINTS:
            raise CommandError(f"unknown joint: {brief(joint)}")
        return joint

    def _cmd_set_muscle_force(self, muscle: str, force: float) -> dict[str, Any]:
        if not isinstance(muscle, str) or muscle not in self.built.muscles:
            raise CommandError(f"muscle not attached: {brief(muscle)}")
        fmax = self.built.strings[muscle].fmax
        force = _number(force, "force")
        if not math.isfinite(force) or force < 0.0 or force > fmax:
            raise CommandError(f"force for {muscle} must be within [0, {fmax}] N")
        self._set_muscle_goal(self.built.muscles[muscle], force)
        self._remember_muscle(muscle, force)
        if self._act_alpha >= 1.0:
            # 遅れなしの設定（muscle_tau = 0）では、力は次のステップから丸ごと掛かる。加速度を取り直しておく
            # （刻みの細分は、いまの加速度から「このステップでどれだけ回るか」を見積もるため）。
            mujoco.mj_forward(self.model, self.data)
            self._keep_inputs()
        return {"muscle": muscle, "force": force}

    def _keep_inputs(self) -> None:
        """外から与える力（筋力 ctrl・外部トルク qfrc_applied）を書き換えた後、「戻り先の状態」にも写す。

        この 2 つは MuJoCo の積分状態に含まれる。発散で止まったときや、ステップの途中で中断されたときは、最後の健全な
        状態（_good_state）へ戻すので、写しておかないと、受け付けたはずの命令が取り消される（イベントも出ない）。

        エネルギー収支が控えている「ステップの始めの仕事率」も、新しい荷重での値に取り直す（呼び出し側は直前に
        mj_forward を済ませている）。取り直さないと、保持した関節の荷重を短い間隔で切り替えたときに、保持の仕事の
        数え違いが積もって、偽の step_refined や energy_created が出る（:meth:`EnergyLedger.refresh_power`）。
        """
        mujoco.mj_getState(self.model, self.data, self._good_state, _STATE_SPEC)
        self._ledger.refresh_power(self.data)

    def _remember_muscle(self, muscle: str, force: float) -> None:
        forces = dict(self.scenario.muscle_forces)
        forces[muscle] = force
        self.built.scenario = self.scenario.model_copy(update={"muscle_forces": forces})

    def _cmd_attach(self, tissue: str) -> dict[str, Any]:
        return self._cmd_set_tissues(tissues=[*self.scenario.tissues, tissue])

    def _cmd_detach(self, tissue: str) -> dict[str, Any]:
        if not isinstance(tissue, str) or tissue not in CATALOG_BY_ID:
            raise CommandError(f"unknown tissue id: {brief(tissue)}")
        return self._cmd_set_tissues(tissues=[t for t in self.scenario.tissues if t != tissue])

    def _cmd_set_tissues(self, tissues: list[str]) -> dict[str, Any]:
        if not isinstance(tissues, (list, tuple)) or not all(isinstance(t, str) for t in tissues):
            # 空文字列や空の辞書を「組織なし」と読んで全部外してしまわないよう、型を確かめる
            raise CommandError("tissues must be a list of tissue ids")
        try:
            new = list(canonical_tissues(tissues))
        except ValueError as e:
            raise CommandError(_reason(e)) from None
        if new == self.scenario.tissues:
            return {"changed": False}
        self._rebuild(self.scenario.model_copy(update={"tissues": new}))
        return {"changed": True, "tissues": new}

    def _cmd_set_tissue_setting(self, tissue: str, slack_mm: float | None = None,
                                stiffness_scale: float | None = None) -> dict[str, Any]:
        if not isinstance(tissue, str) or tissue not in CATALOG_BY_ID:
            raise CommandError(f"unknown tissue id: {brief(tissue)}")
        tunable = CATALOG_BY_ID[tissue].tunable
        for key, value in (("slack_mm", slack_mm), ("stiffness_scale", stiffness_scale)):
            if value is not None and key not in tunable:
                raise CommandError(f"{key} is not adjustable for {tissue} (adjustable: {', '.join(tunable) or 'none'})")
            if value is not None:
                _number(value, key)
        cur = self.scenario.tissue_settings.get(tissue, TissueSetting())
        try:
            new = TissueSetting(
                slack_mm=cur.slack_mm if slack_mm is None else slack_mm,
                stiffness_scale=cur.stiffness_scale if stiffness_scale is None else stiffness_scale,
            )
        except ValueError as e:
            raise CommandError(_reason(e)) from None
        settings = {**self.scenario.tissue_settings, tissue: new}
        scenario = self.scenario.model_copy(update={"tissue_settings": settings})
        if tissue in self.scenario.tissues:
            self._rebuild(scenario, ramp_tissues=())
        else:
            self.built.scenario = scenario
        return {"tissue": tissue, **new.model_dump()}

    def _cmd_set_options(self, integrator: str | None = None, timestep: float | None = None,
                         gravity: list[float] | None = None) -> dict[str, Any]:
        cur = self.scenario.options
        if integrator is not None and not isinstance(integrator, str):
            raise CommandError("integrator must be a string")
        if timestep is not None:
            _number(timestep, "timestep")
        if gravity is not None and (not isinstance(gravity, (list, tuple)) or len(gravity) != 3
                                    or any(isinstance(g, bool) or not isinstance(g, Real) for g in gravity)):
            raise CommandError("gravity must be a list of three numbers")
        try:
            opts = SimOptions(
                integrator=cur.integrator if integrator is None else integrator,
                timestep=cur.timestep if timestep is None else timestep,
                gravity=cur.gravity if gravity is None else tuple(gravity),
            )
        except ValueError as e:
            raise CommandError(_reason(e)) from None
        self._rebuild(self.scenario.model_copy(update={"options": opts}), ramp_tissues=())
        self._refine = 1  # 数値の設定を変えたので、実行中に決めた細分はやり直す
        self.substeps = 1  # 新しい設定ではまだ 1 ステップも進めていない（リセット直後と同じ表示にする）
        # 指定値（auto や粗い刻み）と、実際に使う積分器・刻み（auto が決めた結果）の両方を返す
        return {**opts.model_dump(), "effective_integrator": self.built.integrator, "effective_timestep": self.timestep}

    def _cmd_reset(self) -> dict[str, Any]:
        """時刻 0・シナリオの初期姿勢に戻す（張り付けた組織と筋力は保持）。"""
        self._ramps.clear()
        self._install(build_model(self.scenario))
        self.epoch += 1
        self.step_count = 0
        self.halted = None
        self._clear_counters()
        self._apply_initial_conditions()
        self._observe_reset()
        self._emit("reset", relaxed=self._relaxed, unwound_turns=self._unwound, **self._build_info())
        return {}

    def _cmd_load_scenario(self, scenario: dict[str, Any]) -> dict[str, Any]:
        try:
            new = Scenario.model_validate(scenario)
        except ValueError as e:
            raise CommandError(_reason(e)) from None
        built = build_model(new)
        self._ramps.clear()
        self._install(built)
        self.epoch += 1
        self.step_count = 0
        self.halted = None
        self._clear_counters()
        self._apply_initial_conditions()
        self._observe_reset()
        self._emit("built", relaxed=self._relaxed, unwound_turns=self._unwound, **self._build_info())
        return {"name": new.name}

    def _cmd_set_pose(self, pose_deg: dict[str, float], zero_velocity: bool = True) -> dict[str, Any]:
        if not isinstance(pose_deg, dict):
            raise CommandError("pose_deg must be an object of joint angles")
        if not isinstance(zero_velocity, bool):
            raise CommandError("zero_velocity must be true or false")
        for joint, deg in pose_deg.items():
            self._joint(joint)
            deg = _number(deg, "pose_deg")
            if not math.isfinite(deg) or abs(deg) > POSE_LIMIT_DEG:
                raise CommandError(f"pose must be finite and within ±{POSE_LIMIT_DEG:g} deg")
        for joint in pose_deg:
            if joint in self._lock_now:
                raise CommandError(f"joint {joint} is locked; unlock it or use lock_joint to move it")
        unwound: dict[str, int] = {}
        for joint, deg in pose_deg.items():
            self.data.qpos[self.built.joint_qpos[joint]] = self._imposed_angle(joint, math.radians(float(deg)), unwound)
        if zero_velocity:
            self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        relaxed = self._relax_nodes() if self.config.relax_nodes else None
        self._after_state_edit()
        return {"relaxed": relaxed, "unwound_turns": unwound}

    def _cmd_kick(self, joint: str, deg_s: float) -> dict[str, Any]:
        """関節に角速度を加える（指をはじく操作）。"""
        self._joint(joint)
        deg_s = _number(deg_s, "deg_s")
        if not math.isfinite(deg_s) or abs(deg_s) > 20000.0:
            raise CommandError("deg_s must be finite and within ±20000")
        if joint in self._lock_now:
            raise CommandError(f"joint {joint} is locked")
        self.data.qvel[self.built.joint_dof[joint]] += math.radians(deg_s)
        mujoco.mj_forward(self.model, self.data)
        self._after_state_edit()
        return {}

    def _cmd_lock_joint(self, joint: str, deg: float | None = None, rate_deg_s: float = 90.0) -> dict[str, Any]:
        """関節を保持する。``deg`` を省略すると現在の角度で固定。指定すると現在角（保持中なら現在の
        保持角）から ``rate_deg_s`` の一定角速度で ``deg`` まで動かして保持する。"""
        self._joint(joint)
        if joint in self._lock_now and joint not in self._lock_rate:
            # 止まって保持されている関節: 保持している角度（度で持っている値そのもの）から数える。ラジアンに直した値を
            # 度に戻すと 1 桁ずれることがあり（30° → 29.999999999999996°）、同じ角度の送り直しが「動かす」命令に見える
            current = float(self.scenario.locked_joints_deg[joint])
        else:
            current = math.degrees(self._lock_now.get(joint, float(self.data.qpos[self.built.joint_qpos[joint]])))
        goal = current if deg is None else _number(deg, "deg")
        rate = _number(rate_deg_s, "rate_deg_s")
        # 現在角での保持は、何周回っていても受け付ける（組織の無い関節は際限なく回る）。指定した角度だけ範囲を見る。
        if deg is not None and (not math.isfinite(goal) or abs(goal) > POSE_LIMIT_DEG):
            raise CommandError(f"deg must be finite and within ±{POSE_LIMIT_DEG:g}")
        if not math.isfinite(rate) or not (LOCK_RATE_MIN <= rate <= 3600.0):
            raise CommandError(f"rate_deg_s must be within [{LOCK_RATE_MIN:g}, 3600]")
        if deg is not None and joint in self.built.turn_holding and _winds_further(goal, current):
            # ドラムに巻く索や関節ばねの付いた関節では、角度は基準姿勢から数えた絶対的な量になる（索の自然長は
            # 基準姿勢で決まる）。1 周を超える角度は、索をその周回数ぶん巻き取る（数十 mm 引き伸ばす）ことを意味する
            # ので受け付けない。「いまの角度から 1 周以内」で判定すると、小刻みに何度も送れば何周でも巻き取れてしまう。
            # いまの角度での保持（deg の省略）と、いまの角度より基準姿勢に近い目標は、いま何周回っていても受け付ける
            # （関節ばねだけの関節は自由に何周も回るので、そこからは戻せなければならない）。
            text = f"joint {joint} carries tissue that winds with it; deg must be within one turn (±360°) of the reference pose"
            if abs(current) > 360.0:
                text += f", or between it and the current angle ({current:.1f}°)"
            raise CommandError(text)
        moving = goal != current
        # 拘束が実際に変わるか（新しく保持する、保持角を動かし始める、動かしている途中で止める）。既に止まって
        # 保持されている関節への「そのまま保持」は何も変えない
        changes = joint not in self._lock_now or moving or joint in self._lock_rate
        locks = {**self.scenario.locked_joints_deg, joint: goal}
        scenario = self.scenario.model_copy(update={"locked_joints_deg": locks})
        if joint in self._lock_now:
            self.built.scenario = scenario  # 既に保持中: 目標だけ更新（モデルは同じ）
        else:
            self._lock_now[joint] = math.radians(current)
            try:
                self._rebuild(scenario, ramp_tissues=())
            except Exception:
                self._lock_now.pop(joint, None)  # 失敗時は何も変えない
                raise
        if changes:
            # 何も変えない命令では延ばさない: 延ばすと、同じ命令を 20 ms より短い間隔で送り続けるだけで、
            # エネルギーの検査（energy_created、刻みの細分）をいつまでも止めておけてしまう
            self._lock_settle = self.time + LOCK_SETTLE_TIME
        if moving:
            self._lock_rate[joint] = math.radians(rate)
        else:
            # その場で止める（駆動の途中で「いまの角度で保持」した場合を含む）。保持角を目標の値そのものに
            # 揃えておく（度⇔ラジアンの丸めを残さない）と、モデルはいまのシナリオから作り直したものと一致する。
            self._lock_rate.pop(joint, None)
            rad = math.radians(self.scenario.locked_joints_deg[joint])
            self._lock_now[joint] = rad
            self.model.eq_data[self.built.lock_eq[joint], 0] = rad
            self._refresh_hash_if_idle()
        # 周回を畳んだ場合（_rebuild）は、畳んだ後の値を返す
        return {"joint": joint, "deg": self.scenario.locked_joints_deg[joint],
                "from_deg": math.degrees(self._lock_now[joint])}

    def _cmd_unlock_joint(self, joint: str) -> dict[str, Any]:
        self._joint(joint)
        if joint not in self._lock_now:
            return {"changed": False}
        locks = {j: v for j, v in self.scenario.locked_joints_deg.items() if j != joint}
        saved = self._lock_now.pop(joint)
        try:
            self._rebuild(self.scenario.model_copy(update={"locked_joints_deg": locks}), ramp_tissues=())
        except Exception:
            self._lock_now[joint] = saved
            raise
        self._lock_rate.pop(joint, None)
        return {"changed": True}

    def _cmd_set_joint_torque(self, joint: str, torque: float) -> dict[str, Any]:
        """関節に外部トルク [N m] を与え続ける（正 = 屈曲方向）。"""
        self._joint(joint)
        torque = _number(torque, "torque")
        if not math.isfinite(torque) or abs(torque) > 5.0:
            raise CommandError("torque must be finite and within ±5 N m")
        # 保持している指に荷重を階段状に掛けても、エネルギーの検査は休ませない（荷重を変えるたびに休ませると、
        # 変化する荷重の下では検査が働かなくなる）。代わりに、収支の「ステップの始めの仕事率」を取り直す（_keep_inputs）
        self.data.qfrc_applied[self.built.joint_dof[joint]] = torque
        mujoco.mj_forward(self.model, self.data)  # 保持トルクなどの派生量を、新しい外力に揃える
        self._keep_inputs()
        return {}

    # ------------------------------------------------------------------ 作り直し
    def _rebuild(self, scenario: Scenario, ramp_tissues: tuple[str, ...] | None = None) -> None:
        """シナリオからモデルを作り直し、状態を関節名で引き継ぐ。失敗時は何も変えない。"""
        old, old_data = self.built, self.data
        outside = self._travel.outside
        stops = dict(zip(self._stop_names, zip(self._stop_last, self._stop_active, strict=True), strict=True))
        old_names = old.qpos_names()
        qpos = {n: float(old_data.qpos[i]) for i, n in enumerate(old_names)}
        qvel = {n: float(old_data.qvel[i]) for i, n in enumerate(old_names)}
        # 何周も回った関節に組織を張り付けるとき、新しい索が「回った周回数ぶん巻き付いた状態」で
        # 生まれないよう、周回を保持する要素がまだ無い関節の角度は主値 (-180°, 180°] に畳む。
        # 周回を保持する要素 = ドラムに巻く索・関節ばね（線形で周期性が無い）。
        # 関節の保持（ロック）は周回を保持しない: 組織の無い関節を何周も回った角度で保持していても、それは
        # 1 周以内の同じ姿勢と区別がつかない。保持角（駆動途中ならその時点の値）と目標角を、関節角と同じ
        # 周回数だけ畳む（目標までの残りの角度は変わらない）。畳まないと、そこへ張り付けた索が周回数ぶん
        # 引き伸ばされた状態で生まれる（21 周で中央索に 13 kN）。
        wrapped = {}
        lock_now = dict(self._lock_now)
        locks = dict(scenario.locked_joints_deg)
        for joint in JOINTS:
            if joint in old.turn_holding:
                continue
            if joint in lock_now:
                ref = lock_now[joint]
                turns = round((ref - math.remainder(ref, 2.0 * math.pi)) / (2.0 * math.pi))
                if turns:
                    wrapped[joint] = turns
                    qpos[joint] -= 2.0 * math.pi * turns
                    lock_now[joint] = ref - 2.0 * math.pi * turns
                    if joint in locks:
                        locks[joint] -= 360.0 * turns
                        if abs(lock_now[joint] - math.radians(locks[joint])) < 1.0e-9:
                            # 目標に着いている保持: 度とラジアンで別々に畳んだ丸め誤差を残さない
                            # （保持角はモデルの一部なので、シナリオから作り直したモデルと一致させる）
                            lock_now[joint] = math.radians(locks[joint])
                continue
            a = qpos[joint]
            principal = math.remainder(a, 2.0 * math.pi)
            if principal != a:
                wrapped[joint] = round((a - principal) / (2.0 * math.pi))
                qpos[joint] = principal
        if locks != scenario.locked_joints_deg:
            scenario = scenario.model_copy(update={"locked_joints_deg": locks})
        new = build_model(scenario)  # ここで失敗すれば例外が出て現状維持
        for joint in sorted(self._lock_rate):  # 駆動中の保持角
            if (joint in new.turn_holding and joint in locks
                    and _winds_further(locks[joint], math.degrees(lock_now[joint]))):
                # 1 周より先の目標へ駆動している最中の関節に、関節と一緒に巻き取られる組織が付く。そのまま続けると
                # 駆動が索を巻き取り続け、張力が kN 台まで上がる。lock_joint が受け付けないのと同じ状態なので、
                # ここでも受け付けない（何も変えない）。目標は、上で畳んだ後の値（基準姿勢から数えた角度）で見る。
                raise CommandError(
                    f"joint {joint} is being driven to a goal more than one turn (±360°) from the reference pose "
                    f"({locks[joint]:.0f}°); tissue that winds with the joint cannot be attached during this drive "
                    "(hold the joint first)"
                )
        self._lock_now = {j: lock_now[j] for j in self._lock_now}  # 畳んだ値に置き換える（キーは変えない）
        added = [t for t in new.tissue_ids if t not in old.tissue_ids]
        removed = [t for t in old.tissue_ids if t not in new.tissue_ids]
        time, ctrl = self.time, {m: float(old_data.ctrl[a]) for m, a in old.muscles.items()}
        torque = {j: float(old_data.qfrc_applied[a]) for j, a in old.joint_dof.items()}
        old_ramps = dict(self._ramps)

        self._install(new)
        self.epoch += 1
        d = self.data
        for i, n in enumerate(new.qpos_names()):
            if n in qpos:  # 新しく生まれたノードは基準位置・相対速度 0 から始める
                d.qpos[i] = qpos[n]
                d.qvel[i] = qvel[n]
        d.time = time
        self._act_goal = {}
        for muscle, a in new.muscles.items():
            # 引き継いだ筋はいまの能動張力から、新しく張り付けた筋は 0 から、指令値へ向かう
            d.ctrl[a] = ctrl.get(muscle, 0.0)
            self._set_muscle_goal(a, min(scenario.muscle_forces.get(muscle, 0.0), new.strings[muscle].fmax))
        for joint, a in new.joint_dof.items():
            d.qfrc_applied[a] = torque[joint]
        for joint, rad in self._lock_now.items():  # 駆動途中の保持角を新しいモデルへ引き継ぐ
            self.model.eq_data[new.lock_eq[joint], 0] = rad

        ramp_set = set(added if ramp_tissues is None else ramp_tissues)
        self._ramps = {}
        for s in new.strings.values():
            if s.stiffness <= 0.0:
                continue
            if s.name in old_ramps and s.name in old.strings:
                self._ramps[s.name] = (old_ramps[s.name][0], s.stiffness, s.damping)
            elif s.tissue in ramp_set and self.config.ramp_time > 0:
                self._ramps[s.name] = (time, s.stiffness, s.damping)
        if self._ramps:
            self._update_ramps()
        mujoco.mj_forward(self.model, d)
        self._observe_reset()
        # モデルを作り直しても端に当たったまま（または跳ね返りの最中）の結節点は、「新たに当たった」とは
        # 数えない（node_stop を繰り返さない）。無くなった係留索の記録は捨てる。
        for i, name in enumerate(self._stop_names):
            if name in stops:
                self._stop_last[i], self._stop_active[i] = stops[name]
        self._stop_any = any(self._stop_active)
        self._travel.reset(outside)  # 出たままの結節点を、組み立て直しのたびに知らせ直さない
        self._emit("rebuilt", cause=self._cause, added=added, removed=removed, unwound_turns=wrapped,
                   **self._build_info())

    # ------------------------------------------------------------------ 観測
    def tensions(self) -> dict[str, float]:
        """索・筋の張力 [N]。"""
        t = cable_tensions(self.model, self.data)
        out = {}
        for s in self.built.strings.values():
            out[s.name] = float(t[s.tendon_id]) + (float(self.data.ctrl[s.actuator_id]) if s.kind == "muscle" else 0.0)
        return out

    def joint_angles_deg(self) -> dict[str, float]:
        return {j: math.degrees(float(self.data.qpos[a])) for j, a in self.built.joint_qpos.items()}

    def scene(self) -> dict[str, Any]:
        """現在のモデル（エポック）の静的な描画・UI 情報。"""
        m, b = self.model, self.built
        geoms = []
        for g in range(m.ngeom):
            gtype = GEOM_TYPE_NAMES.get(int(m.geom_type[g]))
            if gtype is None:
                continue
            geoms.append({
                "name": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g), "body": int(m.geom_bodyid[g]),
                "type": gtype, "size": m.geom_size[g].tolist(), "pos": m.geom_pos[g].tolist(),
                "quat": m.geom_quat[g].tolist(), "rgba": m.geom_rgba[g].tolist(), "group": int(m.geom_group[g]),
            })
        sites = [
            {"name": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, s), "body": int(m.site_bodyid[s]),
             "pos": m.site_pos[s].tolist()}
            for s in range(m.nsite)
        ]
        strings = [
            {"name": s.name, "tissue": s.tissue, "kind": s.kind, "structural": s.structural, "id": s.tendon_id,
             "rgba": list(s.rgba), "stiffness": s.stiffness, "damping": s.damping,
             "rest_length_mm": s.rest_length * 1e3, "fmax": s.fmax}
            for s in b.strings.values()
        ]
        return {
            **self._build_info(),
            "scenario": self.scenario.model_dump(mode="json"),
            "bodies": [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(m.nbody)],
            "geoms": geoms, "sites": sites, "strings": strings,
            "joints": list(JOINTS),
            "nodes": [{"name": n.name, "bone": n.bone, "x0_mm": n.x0 * 1e3, "lo_mm": n.lo * 1e3, "hi_mm": n.hi * 1e3,
                       "z_mm": n.z * 1e3} for n in b.nodes.values()],
            "muscles": [{"name": name, "fmax": b.strings[name].fmax, "tissue": b.strings[name].tissue} for name in b.muscles],
        }

    def snapshot(self, *, paths: bool = True) -> dict[str, Any]:
        """現在の状態 1 フレーム分。配信・記録・検証で共通に使う。"""
        m, d, b = self.model, self.data, self.built
        tension = cable_tensions(m, d)
        hi = m.tendon_lengthspring[:, 1] if m.ntendon else np.zeros(0)
        strings = {}
        for s in b.strings.values():
            i = s.tendon_id
            length = float(d.ten_length[i])
            if s.kind == "muscle":
                active, passive = float(d.ctrl[s.actuator_id]), float(tension[i])
                strings[s.name] = {
                    "tension": active + passive, "active": active, "passive": passive,
                    "target": self._act_goal.get(s.actuator_id, active), "length_mm": length * 1e3,
                    "taut": active + passive > 0.0, "ramp": s.name in self._ramps,
                }
            else:
                strings[s.name] = {
                    "tension": float(tension[i]), "length_mm": length * 1e3,
                    "stretch_mm": (length - float(hi[i])) * 1e3, "taut": bool(length > hi[i]),
                    "ramp": s.name in self._ramps,
                }
        margin = stiffness_margin(m, d, self._dt / self._refine)  # 固定して細分している間は、実際の刻みで見る
        stops = self._stops_taut()  # 監視を切っていても、いまの状態から直接求める
        frame: dict[str, Any] = {
            "epoch": self.epoch, "step": self.step_count, "time": self.time,
            "joints": {
                j: {"deg": math.degrees(float(d.qpos[b.joint_qpos[j]])),
                    "deg_s": math.degrees(float(d.qvel[b.joint_dof[j]])),
                    "torque_ext": float(d.qfrc_applied[b.joint_dof[j]]),
                    "locked": j in self._lock_now,
                    # 保持に要しているトルク [N m]（正 = 屈曲方向に支えている）
                    "lock_torque": float(d.qfrc_constraint[b.joint_dof[j]]) if j in self._lock_now else 0.0,
                    "lock_deg": math.degrees(self._lock_now[j]) if j in self._lock_now else None,
                    # 保持角の指令値（lock_deg はそこへ向かって動いている途中の値）
                    "lock_goal_deg": self.scenario.locked_joints_deg[j] if j in self._lock_now else None}
                for j in JOINTS
            },
            "nodes": {
                n: {"x_mm": (info.x0 + float(d.qpos[b.node_qpos[n]])) * 1e3,
                    "at_stop": any(s.startswith(f"rein_{n}_") for s in stops)}
                for n, info in b.nodes.items()
            },
            "strings": strings,
            "muscles": {name: float(d.ctrl[a]) for name, a in b.muscles.items()},
            # check_paused: 保持角を動かしている間とその直後（RK4 のみ）は、保持の仕事を収支から逆算するので、
            # 残差と「湧いたエネルギー」は増えない（検査が休んでいる）。その間の値を「異常なし」と読まないための印
            "energy": {**self._ledger.as_dict(), "since": self._ledger_since, "check_paused": self._energy_paused,
                       "potential": float(d.energy[0]), "kinetic": float(d.energy[1])},
            "diag": {
                "integrator": b.integrator, "timestep": self.timestep, "omega_max": margin["omega_max"],
                # auto が実行中に決めた刻みの細分: 直前のステップの分割数と、そのうち湧いたエネルギーで固定された倍率
                "substeps": self.substeps, "refine": self._refine,
                "omega_dt": margin["omega_dt"], "explicit_limit": margin["limit"],
                # 減衰を含めた最速モード |λ|×dt と、いまの積分器で安定か（陰解法は None）。陽解法の余裕はこちらで見る
                "rate_max": margin["rate_max"], "rate_dt": margin["rate_dt"], "rate_limit": margin["rate_limit"],
                "stable": margin["stable"],
                "path_jumps": self.path_jumps, "chatter_events": self._chatter.count,
                "unresolved_steps": self.unresolved_steps,
                "chattering": [self._string_by_tid[int(i)].name for i in np.flatnonzero(self._chatter.active)],
                "halted": self.halted, "ramping": sorted(self._ramps),
                # 立ち上げや保持角の駆動が終わると、エポックはそのままで取り直される（シーンの値より新しいことがある）
                "model_hash": b.model_hash,
            },
            # 以下は描画用（表示精度に丸める）。検証には joints / strings / state_vector() を使うこと。
            "body_pos": d.xpos.round(6).ravel().tolist(),
            "body_quat": d.xquat.round(6).ravel().tolist(),
        }
        if paths:
            segs = self._paths.segments(m, d)
            frame["paths"] = {
                self._string_by_tid[i].name: [round(x, 6) for x in v] for i, v in segs.items() if i in self._string_by_tid
            }
        return frame

    def state_vector(self) -> np.ndarray:
        """積分状態の完全なコピー（ビット単位の比較・再開に使う）。"""
        out = np.empty(mujoco.mj_stateSize(self.model, _STATE_SPEC))
        mujoco.mj_getState(self.model, self.data, out, _STATE_SPEC)
        return out
