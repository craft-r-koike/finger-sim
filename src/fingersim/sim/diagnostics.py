"""シミュレーションの健全性診断。

「それらしく動いている」ことと「物理的に正しい」ことを区別するための計器類。
いずれもステップごと（または数ステップごと）に呼ばれ、結果はフレームとイベントに載って
UI と記録に流れる。毎ステップ走るので NumPy 呼び出し回数を絞ってある。

* :class:`EnergyLedger`    … 力学的エネルギー収支。残差は数値誤差と非物理イベントの総量。
* :class:`JumpDetector`    … 腱経路の不連続（巻き付きの飛び）検出。
* :class:`ChatterDetector` … 索の張り／たるみが高速に切り替わり続ける状態の検出。
* :func:`stiffness_margin` … 陽的積分の安定限界に対する余裕（最高固有振動数 × dt）。
* :func:`cable_tensions`   … 索ごとの張力（MuJoCo は出力しないので同じ式で再計算）。
* :class:`HealthMonitor`   … 発散・エンジン警告の監視。
"""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass

import mujoco
import numpy as np

from ..model.kinematics import tendon_jacobian  # noqa: F401  (ここからも使えるよう再公開する)
from ..model.stability import (
    EXPLICIT_JOINT_DAMPING,
    ONE_STEP_LIMIT,
    RK4_RADIUS,
    first_order_eigenvalues,
    one_step_reliable,
    rk4_stable,
)

# 無減衰の振動モードに対する陽的積分器の理論上の安定限界（ω_max×dt の上限）。RK4 は 2√2≈2.83、半陰的 Euler 系は 2。
# このモデルで実際に刻み幅を決めるのは減衰の速いモードなので、判定には stiffness_margin の "stable" を使うこと。
EXPLICIT_LIMIT = {
    mujoco.mjtIntegrator.mjINT_RK4: 2.78,
    mujoco.mjtIntegrator.mjINT_EULER: 2.0,
    mujoco.mjtIntegrator.mjINT_IMPLICITFAST: 2.0,
    mujoco.mjtIntegrator.mjINT_IMPLICIT: 2.0,
}


_INTEGRATOR_NAMES = {
    mujoco.mjtIntegrator.mjINT_RK4: "RK4",
    mujoco.mjtIntegrator.mjINT_EULER: "Euler",
    mujoco.mjtIntegrator.mjINT_IMPLICITFAST: "implicitfast",
}


@dataclass
class EnergyLedger:
    """力学的エネルギー収支  ΔE = W_actuator + W_damper + W_constraint + W_applied + 残差。

    ``mjData.energy``（位置エネルギー[重力+ばね] と運動エネルギー）の変化から、非保存力の仕事を
    差し引く。残差がエネルギースケールに対して小さいことが、積分の正しさの直接的な証拠になる。
    腱経路が飛ぶと残差も段差状に動く。

    仕事の求め方:
    - 筋の能動張力と外力トルクは、ステップの間は一定（コマンドはステップ境界でしか入らない）なので
      「力 × その間の変位」で厳密に求める（求積誤差なし。刻みで分解できない速い振動があっても正しい）。
    - 減衰と拘束（関節の保持）の仕事は、ステップ両端の仕事率の台形則で近似する（O(h) の誤差）。
      動いている関節を保持した直後は、拘束が運動エネルギーを 2 ms ほどで吸い取る。台形則ではこの仕事に
      (h/τ)²/12 程度（0.2 ms で約 0.1 %）の誤差が残って「湧いたエネルギー」に見えるので、呼び出し側は
      その間の刻みを ``update(infer_constraint=True)`` で検査の対象から外す（エンジンの LOCK_SETTLE_TIME）。

    指標は 3 つある:
    - ``residual``: 上の式の残差。RK4 のように全モードを分解する積分では数値誤差そのもの（ほぼ 0）。
      ``discrete`` 積分器は剛性・減衰を陰的に扱うので、刻み幅で分解できない速いモード（筋力を
      階段状に変えた直後の結節点の振動など）では「減衰の仕事」の見積もりが実際と合わず、参考値になる。
    - ``dissipated``: 外からの仕事（筋・外力・拘束）のうち力学的エネルギーとして残らなかった量。
      減衰の見積もりを使わないので積分器に依らず意味を持つ（物理的な減衰 + 数値減衰）。
    - ``created``: ``dissipated`` の累積が減った分の最大値。受動的な系では散逸の累積は単調に増える
      はずなので、これが有意に正なら「どこからともなくエネルギーが湧いた」ことを意味する
      （腱経路の飛び、積分の不安定、陽解法の誤差の蓄積）。信頼性の監視にはこれを使う。

    前提: ``mjENBL_ENERGY`` が有効で、``data`` の派生量が現在の状態に揃っていること。
    """

    e0: float = 0.0
    energy: float = 0.0
    work_actuator: float = 0.0
    work_damper: float = 0.0
    work_constraint: float = 0.0
    work_applied: float = 0.0
    scale: float = 1e-9
    created: float = 0.0
    throughput: float = 0.0  # 収支を通った仕事の総量 Σ|各項の 1 刻みの仕事| [J]
    _d_max: float = 0.0
    _p_damp: float = 0.0
    _p_con: float = 0.0
    _len_act: np.ndarray | None = None
    _qpos: np.ndarray | None = None
    _qvel: np.ndarray | None = None
    _f_step: np.ndarray | None = None

    def reset(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self.e0 = self.energy = float(data.energy[0] + data.energy[1])
        self.work_actuator = self.work_damper = self.work_constraint = self.work_applied = 0.0
        self.scale = max(abs(float(data.energy[0])), abs(float(data.energy[1])), 1e-9)
        self.created = self._d_max = self.throughput = 0.0
        self._p_damp, self._p_con = self._power(data)
        self._len_act = data.actuator_length.copy()
        self._qpos = data.qpos.copy()
        self._qvel = data.qvel.copy()
        self._f_step = None

    # 保持角の目標を動かしている間は、拘束力が刻みごとに鋸歯状に変わる（目標を 1 刻みぶん進めた瞬間に跳ね、
    # 関節が追いつくにつれて戻る）。ふだんの「刻み両端の仕事率の台形則」ではこれを追えない。
    # 1 段法では下の capture_step_force で厳密に数え、多段法（RK4）では update(infer_constraint=True) で
    # その刻みを検査の対象から外す。

    def capture_step_force(self, data: mujoco.MjData) -> None:
        """1 段法（Euler・implicitfast・discrete）用。``mj_step`` の直後、``mj_forward`` の前に呼ぶ。

        この時点の ``qfrc_constraint`` は、いま終えた刻みの間ずっと掛けられていた拘束力そのもの。
        1 段法では運動エネルギーの変化が「力 × 刻み × 両端の速度の平均」に厳密に等しいので、その形で数える
        （保持角を毎秒 3600° で動かしても、拘束の仕事は力学的エネルギーの変化と 1e-4 以内で一致する）。
        """
        self._f_step = data.qfrc_constraint.copy() if data.nefc else np.zeros(data.qvel.size)

    def add_external_work(self, work: float) -> None:
        """モデルの書き換えが系にした仕事（索の剛性を立ち上げたときの位置エネルギーの増分など）を収支に入れる。"""
        self.work_applied += work
        self.throughput += abs(work)

    def rebase(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """モデル構造や状態を外から変えた後に呼ぶ。収支を新しい基準で取り直す。"""
        self.reset(model, data)

    def refresh_power(self, data: mujoco.MjData) -> None:
        """ステップの合間に外からの力（外部トルク・遅れなしの筋力）を変え、``mj_forward`` を済ませた後に呼ぶ。

        保持の仕事は「刻み両端の仕事率の台形則」で数える。始めの仕事率は前のステップの終わりに控えた値なので、
        その後で荷重が変わると、保持トルクが変わる前の値のままになる。取り直さないと、次の 1 ステップを
        刻み/2 ×（保持トルクの変化）×（保持した関節の速度）だけ数え違える。保持がまだ動いている間（前の変化から
        約 20 ms 以内）に荷重を戻したり逆にしたりすると、この誤差が「湧いたエネルギー」の向きに積もる。
        """
        self._p_damp, self._p_con = self._power(data)

    @staticmethod
    def _power(data: mujoco.MjData) -> tuple[float, float]:
        v = data.qvel
        return float(data.qfrc_damper @ v), (float(data.qfrc_constraint @ v) if data.nefc else 0.0)

    def update(self, model: mujoco.MjModel, data: mujoco.MjData, infer_constraint: bool = False) -> None:
        """1 ステップ進めた直後（派生量を揃えた後、次のコマンドを入れる前）に呼ぶ。

        このモデルの関節はすべてヒンジかスライダなので、一般化座標の差がそのまま変位になる。
        アクチュエータは状態に依らない力源（motor）なので、いまの ``actuator_force`` が
        このステップの間ずっと掛かっていた力に等しい。

        ``infer_constraint=True`` は、この刻みの拘束の仕事を収支から逆算する（= この刻みを検査の対象から外す）。
        多段法（RK4）で保持角を動かした刻みと、保持を掛けた・止めた直後の刻みに使う: 拘束力は刻みの中で
        大きく変わり（目標を進めた瞬間に跳ね、2 ms ほどで戻る）、両端の仕事率からの見積もりには駆動の角速度に
        比例する誤差が残って、残差や「湧いたエネルギー」に見えてしまうため。1 段法は :meth:`capture_step_force` で厳密に数えられるので使わない。
        """
        w_act = w_app = 0.0
        if model.nu:
            w_act = float(data.actuator_force @ (data.actuator_length - self._len_act))
            self._len_act[:] = data.actuator_length
        w_app = float(data.qfrc_applied @ (data.qpos - self._qpos))
        self._qpos[:] = data.qpos
        p_damp, p_con = self._power(data)
        h = 0.5 * model.opt.timestep
        w_damp = h * (p_damp + self._p_damp)
        e_pot, e_kin = float(data.energy[0]), float(data.energy[1])
        if infer_constraint:
            w_con = (e_pot + e_kin - self.energy) - (w_act + w_app + w_damp)
            self._f_step = None
        elif self._f_step is None:
            w_con = h * (p_con + self._p_con)
        else:
            w_con = h * float(self._f_step @ (self._qvel + data.qvel))
            self._f_step = None
        self.work_actuator += w_act
        self.work_applied += w_app
        self.work_damper += w_damp
        self.work_constraint += w_con
        self.throughput += abs(w_act) + abs(w_app) + abs(w_damp) + abs(w_con)
        self._qvel[:] = data.qvel
        self._p_damp, self._p_con = p_damp, p_con
        self.energy = e_pot + e_kin
        if abs(e_pot) > self.scale:
            self.scale = abs(e_pot)
        if abs(e_kin) > self.scale:
            self.scale = abs(e_kin)
        d = self.work_actuator + self.work_applied + self.work_constraint - (self.energy - self.e0)
        if d > self._d_max:
            self._d_max = d
        elif self._d_max - d > self.created:
            self.created = self._d_max - d

    @property
    def residual(self) -> float:
        """説明のつかないエネルギー変化 [J]。正なら非物理的なエネルギー流入。"""
        return (self.energy - self.e0) - (
            self.work_actuator + self.work_damper + self.work_constraint + self.work_applied
        )

    @property
    def residual_rel(self) -> float:
        """残差の相対値。分母は、エネルギーの大きさと、収支を通った仕事の総量の大きい方。

        残差は通した仕事に比例して積もる（求積誤差）ので、エネルギーの大きさだけで割ると、筋力を何度も
        切り替える長い実行では健全でも大きく見えてしまう。
        """
        return self.residual / max(self.scale, self.throughput)

    @property
    def dissipated(self) -> float:
        """外からの仕事のうち力学的エネルギーとして残らなかった量 [J]（物理減衰 + 数値減衰）。"""
        return self.work_actuator + self.work_applied + self.work_constraint - (self.energy - self.e0)

    def as_dict(self) -> dict:
        return {
            "energy": self.energy,
            "delta": self.energy - self.e0,
            "work_actuator": self.work_actuator,
            "work_damper": self.work_damper,
            "work_constraint": self.work_constraint,
            "work_applied": self.work_applied,
            "residual": self.residual,
            "residual_rel": self.residual_rel,
            "dissipated": self.dissipated,
            "created": self.created,
            "created_rel": self.created / self.scale,
            "scale": self.scale,
        }


@dataclass(frozen=True)
class JumpEvent:
    time: float
    step: int
    tendon: str
    size: float  # 説明のつかない長さ変化 [m]（符号付き）
    length: float  # 飛んだ後の長さ [m]

    def as_dict(self) -> dict:
        return {"time": self.time, "step": self.step, "tendon": self.tendon, "size": self.size, "length": self.length}


class JumpDetector:
    """腱長の不連続（巻き付き経路の飛び）を検出する。

    腱長は一般化座標の連続関数であるべきで、時間 ``h`` の間の変化は速度の台形積分
    ``0.5·(v_old+v_new)·h`` にほぼ一致する。そこから外れた分が閾値

        tol = abs_tol + rel_tol · (|v_old| + |v_new|) · h

    を超えたら「飛び」と判定する。rel_tol = 1 は、力が階段状に変わった直後の 1 ステップ
    （陰的積分では ΔL = h·v_new となり台形則から 0.5·h·v_new ずれる）を誤検出しない余裕。
    実際の経路スナップは mm オーダなので、この余裕を見込んでも十分に検出できる。巻き付き面からの離接は MuJoCo では長さ・モーメントアームとも
    連続なので検出されない（してはならない）。検出されるのは、サイドサイトの反対側の半直線を
    端点が横切ったときのスナップなど、経路のホモトピー類が切り替わる非物理イベント。
    本モデルの経路要素（ドラム・弦）は全周で連続なので、発火したらモデルかエンジンの異常。

    これは 1 ステップごとに回せる安価な一次判定で、「速度で説明できない長さの変化」を拾う。結節点がレール端に
    激しくぶつかる瞬間のように、1 ステップの中で速度が大きく変わると、経路が連続でも候補に挙がることがある。
    エンジンは候補を :func:`path_discontinuity` で確かめてから ``path_jump`` として報告する。
    """

    def __init__(self, abs_tol: float = 2.0e-5, rel_tol: float = 1.0):
        self.abs_tol = abs_tol
        self.rel_tol = rel_tol
        self.count = 0
        self._len: np.ndarray | None = None
        self._vel: np.ndarray | None = None
        self._names: list[str] = []

    def reset(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self._len = data.ten_length.copy()
        self._vel = data.ten_velocity.copy()
        self._names = [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_TENDON, i) or f"tendon{i}" for i in range(model.ntendon)
        ]

    def update(self, model: mujoco.MjModel, data: mujoco.MjData, step: int, interval: int = 1) -> list[JumpEvent]:
        """前回の呼び出しから ``interval`` ステップ進んだ状態で呼ぶ。"""
        if self._len is None or self._len.shape[0] != model.ntendon:
            self.reset(model, data)
            return []
        if model.ntendon == 0:
            return []
        h = model.opt.timestep * interval
        length, vel = data.ten_length, data.ten_velocity
        vsum = vel + self._vel
        unexplained = length - self._len - (0.5 * h) * vsum
        tol = self.abs_tol + (self.rel_tol * h) * (np.abs(vel) + np.abs(self._vel))
        bad = np.abs(unexplained) > tol
        events: list[JumpEvent] = []
        if bad.any():
            events = [
                JumpEvent(float(data.time), step, self._names[i], float(unexplained[i]), float(length[i]))
                for i in np.flatnonzero(bad)
            ]
            self.count += len(events)
        self._len[:] = length
        self._vel[:] = vel
        return events


def path_discontinuity(
    model: mujoco.MjModel, scratch: mujoco.MjData, q0: np.ndarray, q1: np.ndarray, tendon_ids, n: int = 64
) -> np.ndarray:
    """姿勢 ``q0`` から ``q1`` へ直線で動かしたとき、各腱の長さに残る不連続の大きさ [m]（符号つき）。

    区間を ``n`` 等分して腱長の増分を並べる。経路が連続なら隣り合う増分はほぼ等しく（差は曲率 × 区間幅² で、
    本モデルの 1 ステップでは 0.1 µm 程度）、不連続があればその区間の増分だけが飛びの大きさぶん外れる。
    各区間の増分を近くの 2 区間（内側の区間は両隣、両端の区間は内側の 2 つ）と比べて「差の小さい方」を取り、
    その最大のものを返す。2 区間と比べるのは、飛びのある区間の隣を誤って指さないため（隣の区間は、片方の
    相手とは飛びのぶん違うが、もう片方とは違わない）。端の区間を隣の 1 区間だけと比べると、飛びが端から
    2 番目の区間にあるときに端の区間が逆符号で選ばれてしまう。運動学だけを計算するので、``scratch`` には
    中身を壊してよい作業用データを渡すこと。
    """
    if n < 3:
        raise ValueError("n must be at least 3")
    tids = np.asarray(list(tendon_ids), dtype=int)
    dq = np.zeros(model.nv)
    mujoco.mj_differentiatePos(model, dq, 1.0, q0, q1)
    lengths = np.empty((n + 1, tids.size))
    for i in range(n + 1):
        scratch.qpos[:] = q0
        mujoco.mj_integratePos(model, scratch.qpos, dq, i / n)
        mujoco.mj_kinematics(model, scratch)
        mujoco.mj_comPos(model, scratch)
        mujoco.mj_tendon(model, scratch)
        lengths[i] = scratch.ten_length[tids]
    inc = np.diff(lengths, axis=0)  # (n, 腱)

    def nearer(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.where(np.abs(a) < np.abs(b), a, b)

    excess = np.empty_like(inc)
    excess[1:-1] = nearer(inc[1:-1] - inc[:-2], inc[1:-1] - inc[2:])
    excess[0] = nearer(inc[0] - inc[1], inc[0] - inc[2])
    excess[-1] = nearer(inc[-1] - inc[-2], inc[-1] - inc[-3])
    worst = np.abs(excess).argmax(axis=0)
    return excess[worst, np.arange(tids.size)]


class RangeMonitor:
    """名前の付いた値が、それぞれの範囲 [lo, hi] の外へ出た瞬間を、1 回の逸脱につき 1 度だけ知らせる。

    結節点が端止めを越えて、モデルの成り立たない場所（ドラムの円筒の内側・隣の経由点の向こう）へ出たことの
    検出に使う。境界の上を行き来しても繰り返さないよう、外へ出たあとは ``rearm`` だけ内側へ戻るまで
    「出たまま」とみなす。範囲の片側に限界が無いときは ±inf を渡す。

    見張る値は多くて 3 個（結節点の数）で、毎ステップ呼ぶ。配列演算より素のループの方が速い
    （3 個で 1 µs 未満。NumPy だと 5 µs で、1 ステップの計算の 5 % になる）。
    """

    def __init__(self, names: Sequence[str], lo: Sequence[float], hi: Sequence[float], rearm: float):
        self.names = list(names)
        self.lo = [float(v) for v in lo]
        self.hi = [float(v) for v in hi]
        self.rearm = float(rearm)
        self._outside = [False] * len(self.names)

    def reset(self, outside: Collection[str] = ()) -> None:
        """すべて「範囲内」に戻す。``outside`` に挙げた名前は、すでに知らせた逸脱の最中として扱う。"""
        self._outside = [name in outside for name in self.names]

    @property
    def outside(self) -> set[str]:
        """逸脱を知らせたあと、まだ ``rearm`` だけ内側へ戻っていないものの名前。"""
        return {name for name, flag in zip(self.names, self._outside, strict=True) if flag}

    def update(self, values: Sequence[float]) -> list[tuple[str, str]]:
        """新しく範囲の外へ出たものを (名前, "lo" | "hi") で返す。"""
        fresh: list[tuple[str, str]] = []
        lo, hi, flags = self.lo, self.hi, self._outside
        for i, value in enumerate(values):
            if value > hi[i] or value < lo[i]:
                if not flags[i]:
                    flags[i] = True
                    fresh.append((self.names[i], "hi" if value > hi[i] else "lo"))
            elif flags[i] and lo[i] + self.rearm < value < hi[i] - self.rearm:
                flags[i] = False
        return fresh


class ChatterDetector:
    """索の「張る／たるむ」が、刻み幅で分解できない速さで切り替わり続ける状態（張力チャタリング）を検出する。

    刻み幅が粗いと、硬い索が数ステップごとに張ったりたるんだりするリミットサイクルに入ることがある。
    このとき MuJoCo は警告を出さず関節角もそれらしく見えるが、張力は桁違いに振動している。

    判定はステップ数で行う: 直近 ``window_steps`` ステップ（既定 32）のうち ``max_toggles`` 回（既定 8）を超えて
    切り替わった索を報告する。つまり平均して 4 ステップ未満の間隔で切り替わり続ける場合で、これは 1 周期が
    8 ステップ未満の振動にあたり、どの積分器でも分解できていない。時間（秒）で数えると、刻みが粗いときは窓に
    入るステップ数が足りずに見逃し、細かいときは軽い結節点の本物の振動（刻みで十分に分解できている）まで
    拾ってしまう。
    """

    def __init__(self, window_steps: int = 32, max_toggles: int = 8):
        if not 0 < max_toggles < window_steps:
            raise ValueError("max_toggles must be within (0, window_steps)")
        self.window_steps = window_steps
        self.max_toggles = max_toggles
        self.count = 0
        self._rest = np.zeros(0)
        self._taut = np.zeros(0, dtype=bool)
        self._hist = np.zeros((window_steps, 0), dtype=bool)
        self._count = np.zeros(0, dtype=np.int32)
        self._pending = 0  # 窓内に残っている切り替えの総数
        self._pos = 0
        self._active = np.zeros(0, dtype=bool)

    def reset(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        lo, hi = model.tendon_lengthspring[:, 0], model.tendon_lengthspring[:, 1]
        # ケーブル（引っ張り専用）でない腱は「決して張らない」扱いにして数えない
        self._rest = np.where((lo == 0.0) & (hi > 0.0), hi, np.inf)
        self._taut = data.ten_length > self._rest
        self._hist = np.zeros((self.window_steps, model.ntendon), dtype=bool)
        self._count = np.zeros(model.ntendon, dtype=np.int32)
        self._pending = 0
        self._pos = 0
        self._active = np.zeros(model.ntendon, dtype=bool)

    def update(self, model: mujoco.MjModel, data: mujoco.MjData) -> list[int]:
        """新たにチャタリングに入った腱 id のリストを返す。毎ステップ呼ぶ。"""
        if self._rest.shape[0] != model.ntendon:
            self.reset(model, data)
            return []
        if model.ntendon == 0:
            return []
        taut = data.ten_length > self._rest
        toggled = taut != self._taut
        n_new = int(toggled.sum())
        if n_new == 0 and self._pending == 0:
            return []  # 窓の中にも今回も切り替えなし（通常時はここで終わる）
        old = self._hist[self._pos]
        self._pending += n_new - int(old.sum())
        self._count -= old
        self._count += toggled
        self._hist[self._pos] = toggled
        self._pos = (self._pos + 1) % self._hist.shape[0]
        self._taut = taut
        chattering = self._count > self.max_toggles
        new = np.flatnonzero(chattering & ~self._active)
        self._active = chattering
        self.count += len(new)
        return [int(i) for i in new]

    @property
    def active(self) -> np.ndarray:
        return self._active


def stiffness_margin(model: mujoco.MjModel, data: mujoco.MjData, timestep: float | None = None) -> dict:
    """張っている索が作る最高固有振動数 ω_max と、陽的積分の安定限界に対する比を返す。

    一般化固有値問題  K v = ω² M v,  K = 関節ばね + Σ_i k_i J_iᵀ J_i（張っている索のみ）を解く。
    幾何剛性は無視した近似だが、軽いノード + 硬い索が作る速い振動の支配項を捉える。

    Returns: {"omega_max", "dt", "omega_dt", "limit", "ratio", "rate_max", "rate_dt", "rate_limit", "stable"}

    * ``omega_max`` は無減衰の最高固有角振動数。``limit`` はそれに対する理論上の限界、``ratio`` = ω dt / limit。
      ``discrete`` 積分器は位置についても陰的なので limit は None（線形には無条件安定）。
    * ``rate_max`` は減衰も含めた 1 階の系の最大固有値 |λ| [1/s]。このモデルで陽解法の刻み幅を決めるのは、
      軽い結節点に付く索の減衰が作る速い実固有値なので、判定はこちらで行う。張っている索だけを数え、
      その積分器が陰的に扱う項（Euler / implicitfast の関節粘性）は除く。
    * ``stable`` は、いまの状態でその積分器が安定に（Euler / implicitfast は信用できる精度で）進められるか。
      陰解法（discrete）は None。``rate_limit`` は表示用の目安（RK4 2.6、Euler / implicitfast 1.2）。
    * ``timestep`` を渡すと、モデルの刻みの代わりにその値で判定する（エンジンが 1 ステップを細分して積分している間は、
      実際に使っている刻みで見ないと、余裕を小さく見積もる）。
    """
    nv, nt = model.nv, model.ntendon
    dt = float(model.opt.timestep) if timestep is None else float(timestep)
    integrator = mujoco.mjtIntegrator(model.opt.integrator)
    limit = EXPLICIT_LIMIT.get(integrator)
    name = _INTEGRATOR_NAMES.get(integrator)
    explicit = name in EXPLICIT_JOINT_DAMPING
    out = {
        "omega_max": 0.0, "dt": dt, "omega_dt": 0.0, "limit": limit, "ratio": 0.0, "rate_max": 0.0, "rate_dt": 0.0,
        "rate_limit": (RK4_RADIUS if name == "RK4" else ONE_STEP_LIMIT) if explicit else None,
        "stable": True if explicit else None,
    }
    if nv == 0:
        return out
    mass = np.zeros((nv, nv))
    mujoco.mj_fullM(model, data, mass)  # 4.x の署名: (m, d, dst)
    stiff = np.diag(np.asarray(model.jnt_stiffness, dtype=float)[model.dof_jntid]).copy()
    damp = np.zeros((nv, nv))
    if explicit and EXPLICIT_JOINT_DAMPING[name]:
        damp += np.diag(np.asarray(model.dof_damping, dtype=float))
    if nt:
        jac = tendon_jacobian(model, data)
        lo, hi = model.tendon_lengthspring[:, 0], model.tendon_lengthspring[:, 1]
        is_cable = (lo == 0.0) & (hi > 0.0)
        engaged = np.where(is_cable, data.ten_length > hi, True)  # ケーブルは伸びている間だけ剛性と減衰を持つ
        k = np.where(engaged, model.tendon_stiffness, 0.0)
        stiff += (jac.T * k) @ jac
        damp += (jac.T * np.where(engaged, model.tendon_damping, 0.0)) @ jac
    try:
        minv = np.linalg.inv(mass)
        w2 = np.linalg.eigvals(minv @ stiff).real
        lam = first_order_eigenvalues(minv, stiff, damp) if explicit else np.zeros(0, dtype=complex)
    except np.linalg.LinAlgError:
        return out
    omega = float(np.sqrt(max(w2.max(), 0.0)))
    out["omega_max"] = omega
    out["omega_dt"] = omega * dt
    out["ratio"] = (omega * dt / limit) if limit else 0.0
    if lam.size and np.all(np.isfinite(lam)):
        out["rate_max"] = float(np.max(np.abs(lam)))
        out["rate_dt"] = out["rate_max"] * dt
        out["stable"] = rk4_stable(lam, dt) if name == "RK4" else one_step_reliable(lam, dt)
    return out


def cable_tensions(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """各腱の受動張力 T [N] を MuJoCo のケーブル則から計算する（ケーブルでない腱は 0）。

    伸び x = L - L0、ばね力 S = k x (x > 0)、粘性力 D = c v として

        T = S (1 + D / sqrt(S² + D²))      (D <= 0)
        T = S (1 + 2D / sqrt(4S² + D²))    (D > 0)

    たるんでいれば 0。MuJoCo は腱ごとの張力を出力しないため、ここで同じ式を再計算する
    （tests で一般化力 Jᵀ(-T) が qfrc_spring + qfrc_damper に一致することを確認している）。
    """
    if model.ntendon == 0:
        return np.zeros(0)
    lo, hi = model.tendon_lengthspring[:, 0], model.tendon_lengthspring[:, 1]
    is_cable = (lo == 0.0) & (hi > 0.0)
    x = data.ten_length - hi
    s = np.where(is_cable & (x > 0.0), model.tendon_stiffness * x, 0.0)
    d = model.tendon_damping * data.ten_velocity
    with np.errstate(divide="ignore", invalid="ignore"):
        neg = s * (1.0 + d / np.sqrt(s * s + d * d))
        pos = s * (1.0 + 2.0 * d / np.sqrt(4.0 * s * s + d * d))
    t = np.where(d <= 0.0, neg, pos)
    return np.where(s > 0.0, t, 0.0)


_BAD_WARNINGS = (
    mujoco.mjtWarning.mjWARN_BADQPOS,
    mujoco.mjtWarning.mjWARN_BADQVEL,
    mujoco.mjtWarning.mjWARN_BADQACC,
)


class HealthMonitor:
    """発散とエンジン警告の監視。MuJoCo の自動リセットは無効化しておき、ここで検出して止める。"""

    def __init__(self, max_speed: float = 2.0e4, warning_interval: int = 32):
        self.max_speed = max_speed  # 一般化速度のノルムがこれを超えたら発散とみなす [rad/s or m/s]
        self.warning_interval = warning_interval
        self._warn_base = np.zeros(int(mujoco.mjtWarning.mjNWARNING), dtype=int)
        self._calls = 0

    def reset(self, data: mujoco.MjData) -> None:
        self._warn_base = np.array([w.number for w in data.warning], dtype=int)
        self._calls = 0

    def check(self, data: mujoco.MjData) -> str | None:
        """問題があれば理由を返す。なければ None。毎ステップ呼ぶので軽く保つ。"""
        q2 = float(data.qpos @ data.qpos)
        v2 = float(data.qvel @ data.qvel)
        if not (math.isfinite(q2) and math.isfinite(v2)):
            return "non_finite_state"
        if v2 > self.max_speed * self.max_speed:
            return "runaway_velocity"
        self._calls += 1
        if self._calls % self.warning_interval == 0:
            return self.check_warnings(data)
        return None

    def check_warnings(self, data: mujoco.MjData) -> str | None:
        warning = data.warning
        for kind in _BAD_WARNINGS:
            if warning[kind].number > self._warn_base[kind]:
                return f"mujoco_{kind.name.lower()}"
        return None

    def warnings(self, data: mujoco.MjData) -> dict[str, int]:
        counts = np.array([w.number for w in data.warning], dtype=int)
        new = counts - self._warn_base
        return {mujoco.mjtWarning(i).name: int(n) for i, n in enumerate(new) if n > 0}
