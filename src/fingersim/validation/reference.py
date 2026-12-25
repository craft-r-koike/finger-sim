"""MuJoCo から独立した解析参照モデル。

検証の「答え合わせ」に使う。エンジン（MuJoCo）の計算結果をそのまま期待値にすると同語反復になるので、
同じ設計値（骨長・質量・経由点の座標・ドラム半径・剛性・自然長）から、腱長・モーメントアーム・
一般化力・エネルギーを **自前の閉形式** で計算する。MuJoCo の運動学・巻き付き計算・受動力・
拘束ソルバには一切依存しない（使うのは NumPy と math だけ）。

対象は本シミュレータの平面モデルそのもの:
    * 3 つのヒンジ（MP・PIP・DIP、軸 +y、正 = 屈曲）でつながった 3 節 + レール上を滑るノード。
    * 索の経路要素は「サイト間の直線（弦）」と「ドラム（係留点 -> 円筒 -> フェアリード）」の 2 種類。

座標の約束（params.py と同じ）
    骨の座標 (x, z): 原点 = 近位関節中心、+x = 遠位、+z = 背側。世界座標は MP 関節中心を原点とし、
    累積屈曲角 Θ の骨上の点 (x, z) は  世界 = 原点 + (x cosΘ + z sinΘ, -x sinΘ + z cosΘ)。
    ヒンジ角 q が増えると、骨上の点 p は関節中心 C のまわりに  ∂p/∂q = perp(p - C),  perp(x, z) = (z, -x)
    で動く。極角を ψ = atan2(x, z) と取ると、屈曲で ψ が増える。

ドラム（spool）の長さ則（MuJoCo 4.2 の文書 modeling.rst「Spools」を読んで独立に実装）
    係留点の極角 ψ_A = ψ_A0 + q（ヒンジ角がそのまま巻き数の記憶）、フェアリードの極角 ψ_F・距離 d、
    β = acos(r / d) として巻き角  u = ψ_A - ψ_F - β + 2πk0  を定義すると
        u >= 0          : 巻き付き        L = sqrt(d² - r²) + r·u           （dL/dq = +r）
        -2β <= u <= 0   : 繰り出し切り    L = |A - F|（係留点からの直線）
        u < -2β         : 逆向きに巻く    L = sqrt(d² - r²) + r·(-2β - u)   （dL/dq = -r）
    k0 は基準姿勢（全座標 0）で巻き数が 0 に最も近くなる整数。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from ..model.build import BuiltModel
from ..model.builder import JOINT_BONES, JOINTS

TWO_PI = 2.0 * math.pi
BONE_CHAIN = ("mc", "pp", "mp", "dp")
#: 骨 -> その骨を動かすヒンジ（近位から順）
BONE_JOINTS = {"mc": (), "pp": ("mcp",), "mp": ("mcp", "pip"), "dp": ("mcp", "pip", "dip")}


class PathError(ValueError):
    """経路の前提が崩れた姿勢（フェアリードがドラムの内側に入った等）。"""


def _perp(v: np.ndarray) -> np.ndarray:
    return np.array([v[1], -v[0]])


@dataclass(frozen=True)
class RefPoint:
    """骨に固定された点、またはノード（レール上を滑る点）。座標は骨座標 (x, z)。"""

    bone: str
    x: float
    z: float
    node: str = ""  # ノードのサイトなら、そのノード名（x はスライド 0 のときの値）


@dataclass
class SpoolState:
    """ドラム 1 つの巻き付き状態（診断用）。"""

    u: float  # 巻き角 [rad]（定義はモジュールの説明を参照）
    beta: float
    regime: str  # "wound" | "paid_out" | "reverse"


class ReferenceModel:
    """:class:`BuiltModel` の設計値から作る解析モデル。座標の並びは MuJoCo の qpos と同じ。"""

    def __init__(self, built: BuiltModel):
        self.built = built
        p = built.params
        m = built.model
        self.names: list[str] = built.qpos_names()
        self.index = {n: i for i, n in enumerate(self.names)}
        self.nv = len(self.names)
        self.bone_length = {"mc": p.mc_length, "pp": p.pp.length, "mp": p.mp.length, "dp": p.dp.length}
        self.segments = {"pp": p.pp, "mp": p.mp, "dp": p.dp}
        self.gravity = np.array([built.scenario.options.gravity[0], built.scenario.options.gravity[2]])
        self.gravity_y = float(built.scenario.options.gravity[1])
        self.nodes = dict(built.nodes)
        self.node_slide = {n: self.index[info.joint] for n, info in self.nodes.items()}
        self.joint_index = {j: self.index[j] for j in JOINTS}

        # --- サイトの設計座標（コンパイル済みモデルの「入力値」= ローカル座標だけを読む） ---------
        node_body = {f"node_{n}": n for n in self.nodes}
        self.points: dict[str, RefPoint] = {}
        for sid in range(m.nsite):
            sname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, sid)
            bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.site_bodyid[sid]))
            x, _, z = (float(v) for v in m.site_pos[sid])
            if bname in node_body:
                info = self.nodes[node_body[bname]]
                self.points[sname] = RefPoint(info.bone, info.x0 + x, info.z + z, node=info.name)
            elif bname in BONE_CHAIN:
                self.points[sname] = RefPoint(bname, x, z)

        # --- 関節の受動特性（線形ばね・粘性）と筋の張力は「与えられた係数」として読む ------------
        self.joint_k = np.zeros(self.nv)
        self.joint_ref = np.zeros(self.nv)
        self.joint_c = np.zeros(self.nv)
        for j in JOINTS:
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
            i = self.index[j]
            self.joint_k[i] = float(m.jnt_stiffness[jid])
            self.joint_ref[i] = float(m.qpos_spring[m.jnt_qposadr[jid]])
            self.joint_c[i] = float(m.dof_damping[m.jnt_dofadr[jid]])

        self.strings = dict(built.strings)
        self.string_names = [s.name for s in sorted(self.strings.values(), key=lambda s: s.tendon_id)]
        self._spool_k0: dict[tuple[str, str], int] = {}
        self._spool_psi_f0: dict[tuple[str, str], float] = {}
        zero = np.zeros(self.nv)
        for name in self.string_names:  # 基準姿勢で巻き数の整数部を確定させる
            self._evaluate(name, zero, init=True)

    # ------------------------------------------------------------------ 運動学
    def coords(self, q) -> np.ndarray:
        """dict（名前 -> 値。関節は rad、ノードは m）または配列を座標ベクトルにする。"""
        if isinstance(q, dict):
            out = np.zeros(self.nv)
            for k, v in q.items():
                out[self.index[k]] = v
            return out
        return np.asarray(q, dtype=float)

    def frames(self, q: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        """各骨の原点（世界座標）と累積屈曲角。"""
        ang = {"mc": 0.0}
        org = {"mc": np.array([-self.bone_length["mc"], 0.0])}
        prev = "mc"
        for bone, joint in zip(BONE_CHAIN[1:], JOINTS, strict=True):
            a = ang[prev]
            org[bone] = org[prev] + self.bone_length[prev] * np.array([math.cos(a), -math.sin(a)])
            ang[bone] = a + float(q[self.index[joint]])
            prev = bone
        return org, ang

    def _world(self, pt: RefPoint, q: np.ndarray, org, ang) -> np.ndarray:
        x = pt.x + (float(q[self.node_slide[pt.node]]) if pt.node else 0.0)
        c, s = math.cos(ang[pt.bone]), math.sin(ang[pt.bone])
        return org[pt.bone] + np.array([x * c + pt.z * s, -x * s + pt.z * c])

    def _velocity(self, world: np.ndarray, bone: str, node: str, org, ang) -> np.ndarray:
        """点の世界座標の各座標に対する偏微分（2 × nv）。"""
        jac = np.zeros((2, self.nv))
        for joint in BONE_JOINTS[bone]:
            centre = org[JOINT_BONES[joint][1]]
            jac[:, self.index[joint]] = _perp(world - centre)
        if node:
            jac[:, self.node_slide[node]] = (math.cos(ang[bone]), -math.sin(ang[bone]))
        return jac

    def point(self, site: str, q) -> np.ndarray:
        q = self.coords(q)
        org, ang = self.frames(q)
        return self._world(self.points[site], q, org, ang)

    # ------------------------------------------------------------------ 索の長さとモーメントアーム
    def _chord(self, pa, ja, pb, jb) -> tuple[float, np.ndarray]:
        d = pb - pa
        length = float(math.hypot(d[0], d[1]))
        e = d / length
        return length, e @ (jb - ja)

    def _evaluate(self, name: str, q: np.ndarray, init: bool = False):
        """索 ``name`` の長さ・勾配 dL/dq・ドラムの状態を返す。"""
        s = self.strings[name]
        org, ang = self.frames(q)
        length, grad = 0.0, np.zeros(self.nv)
        spools: dict[str, SpoolState] = {}
        path = s.path
        i = 0
        while i < len(path) - 1:
            kind, target = path[i]
            nkind, ntarget = path[i + 1]
            if kind != "site":
                raise ValueError(f"{name}: unexpected path element {kind} at {i}")
            pa_ref = self.points[target]
            pa = self._world(pa_ref, q, org, ang)
            ja = self._velocity(pa, pa_ref.bone, pa_ref.node, org, ang)
            if nkind == "site":
                pb_ref = self.points[ntarget]
                pb = self._world(pb_ref, q, org, ang)
                jb = self._velocity(pb, pb_ref.bone, pb_ref.node, org, ang)
                seg, g = self._chord(pa, ja, pb, jb)
                length += seg
                grad += g
                i += 1
                continue
            # --- 係留点 -> ドラム -> フェアリード -----------------------------------------
            drum = self.built.drums[ntarget]
            fkind, ftarget = path[i + 2]
            if fkind != "site":
                raise ValueError(f"{name}: spool must be followed by a fairlead site")
            pf_ref = self.points[ftarget]
            pf = self._world(pf_ref, q, org, ang)
            jf = self._velocity(pf, pf_ref.bone, pf_ref.node, org, ang)
            prox, dist = JOINT_BONES[drum.joint]
            if pa_ref.bone != dist or pa_ref.node:
                raise ValueError(f"{name}: anchor of drum {drum.name} is not on the drum body")
            centre, a_par, r = org[dist], ang[prox], drum.radius
            psi_a0 = math.atan2(pa_ref.x, pa_ref.z)
            rel = pf - centre
            c, sn = math.cos(a_par), math.sin(a_par)
            fx, fz = rel[0] * c - rel[1] * sn, rel[0] * sn + rel[1] * c  # 近位骨（ヒンジの親）座標
            d = math.hypot(fx, fz)
            if d <= r:
                raise PathError(f"{name}: fairlead inside drum {drum.name}")
            psi_f = math.atan2(fx, fz)
            beta = math.acos(r / d)
            key = (name, drum.name)
            if init:
                # フェアリードの基準極角を覚え、巻き数が 0 に最も近い枝 k0 を選ぶ
                u_raw = psi_a0 - psi_f - beta
                best = None
                for k in range(-3, 4):
                    u = u_raw + TWO_PI * k
                    turns = u if u > 0.0 else (0.0 if u >= -2.0 * beta else u + 2.0 * beta)
                    if best is None or abs(turns) < best[0]:
                        best = (abs(turns), k)
                self._spool_k0[key] = best[1]
                self._spool_psi_f0[key] = psi_f
            psi_f0 = self._spool_psi_f0[key]
            psi_f = psi_f0 + math.remainder(psi_f - psi_f0, TWO_PI)  # 基準から半周以内（文書の前提）
            u = psi_a0 + float(q[self.index[drum.joint]]) - psi_f - beta + TWO_PI * self._spool_k0[key]
            tangent = math.sqrt(d * d - r * r)
            if u >= 0.0 or u < -2.0 * beta:
                wound = u if u >= 0.0 else -2.0 * beta - u
                psi_t = (psi_f + beta if u >= 0.0 else psi_f - beta) + a_par  # 接点の世界極角
                pt = centre + r * np.array([math.sin(psi_t), math.cos(psi_t)])
                jt = self._velocity(pt, dist, "", org, ang)  # 接点にあるドラム側の物質点の動き
                _, g = self._chord(pt, jt, pf, jf)
                length += tangent + r * wound
                grad += g
                spools[drum.name] = SpoolState(u, beta, "wound" if u >= 0.0 else "reverse")
            else:
                seg, g = self._chord(pa, ja, pf, jf)
                length += seg
                grad += g
                spools[drum.name] = SpoolState(u, beta, "paid_out")
            i += 2
        return length, grad, spools

    def length(self, name: str, q) -> float:
        return self._evaluate(name, self.coords(q))[0]

    def lengths(self, q) -> np.ndarray:
        q = self.coords(q)
        return np.array([self._evaluate(n, q)[0] for n in self.string_names])

    def jacobian(self, q) -> np.ndarray:
        """dL/dq（索 × 座標）。ヒンジ列がモーメントアーム [m]。並びは MuJoCo の腱 id 順。"""
        q = self.coords(q)
        return np.array([self._evaluate(n, q)[1] for n in self.string_names])

    def spool_states(self, name: str, q) -> dict[str, SpoolState]:
        return self._evaluate(name, self.coords(q))[2]

    def is_chord_only(self, name: str) -> bool:
        return all(kind == "site" for kind, _ in self.strings[name].path)

    def rest_length(self, name: str) -> float:
        """自然長の独立計算: 自然長を定義する姿勢での経路長 + slack。"""
        s = self.strings[name]
        if s.structural:
            return s.rest_length
        q = np.zeros(self.nv)
        for joint, deg in s.rest_pose_deg.items():
            q[self.index[joint]] = math.radians(deg)
        return self._evaluate(name, q)[0] + s.slack

    # ------------------------------------------------------------------ 力・エネルギー
    @staticmethod
    def cable_tension(stretch: float, stiffness: float, damping: float, rate: float) -> float:
        """引っ張り専用ケーブルの張力（computation/index.rst「Cables」の式を独立に実装）。"""
        if stretch <= 0.0 or stiffness <= 0.0:
            return 0.0
        s = stiffness * stretch
        d = damping * rate
        if d <= 0.0:
            return s * (1.0 + d / math.hypot(s, d))
        return s * (1.0 + 2.0 * d / math.hypot(2.0 * s, d))

    def _masses(self, q: np.ndarray, org, ang):
        """(質量, 重心の世界座標, その偏微分, 重心まわり慣性, 骨) の列。"""
        out = []
        for bone, seg in self.segments.items():
            c, s = math.cos(ang[bone]), math.sin(ang[bone])
            pos = org[bone] + seg.com * np.array([c, -s])
            out.append((seg.mass, pos, self._velocity(pos, bone, "", org, ang), seg.inertia_flex, bone))
        # 結節点の質量は設計値（params.node_mass）を使う。builder が NodeInfo.mass に控えた値は読まない:
        # builder が質量を誤って書けば控えも同じだけ誤るので、控えを読むと参照モデルが誤りを写してしまう
        node_mass = self.built.params.node_mass
        for n, info in self.nodes.items():
            pt = RefPoint(info.bone, info.x0, info.z, node=n)
            pos = self._world(pt, q, org, ang)
            r_g = 1.0e-3  # builder.py の node(): 慣性 0.4 m r_g²
            out.append((node_mass, pos, self._velocity(pos, info.bone, n, org, ang), 0.4 * node_mass * r_g * r_g,
                        info.bone))
        return out

    def gravity_force(self, q) -> np.ndarray:
        """重力の一般化力 Σ m g·∂p/∂q（ヒンジ成分が重力トルク [N m]、正 = 屈曲方向）。"""
        q = self.coords(q)
        org, ang = self.frames(q)
        out = np.zeros(self.nv)
        for mass, _, jac, _, _ in self._masses(q, org, ang):
            out += mass * (self.gravity @ jac)
        return out

    def gravity_energy(self, q) -> float:
        q = self.coords(q)
        org, ang = self.frames(q)
        return -sum(mass * float(self.gravity @ pos) for mass, pos, _, _, _ in self._masses(q, org, ang))

    def kinetic_energy(self, q, qd) -> float:
        q, qd = self.coords(q), self.coords(qd)
        org, ang = self.frames(q)
        total = 0.0
        for mass, _, jac, inertia, bone in self._masses(q, org, ang):
            v = jac @ qd
            omega = sum(float(qd[self.index[j]]) for j in BONE_JOINTS[bone])
            total += 0.5 * mass * float(v @ v) + 0.5 * inertia * omega * omega
        return total

    def mass_matrix(self, q) -> np.ndarray:
        """質量行列 M。運動エネルギー T = ½ q̇ᵀ M q̇ が速度の 2 次形式であることから、単位速度での T の値で組み立てる。"""
        unit = np.eye(self.nv)
        alone = [self.kinetic_energy(q, unit[i]) for i in range(self.nv)]
        out = np.zeros((self.nv, self.nv))
        for i in range(self.nv):
            out[i, i] = 2.0 * alone[i]
            for j in range(i + 1, self.nv):
                out[i, j] = out[j, i] = self.kinetic_energy(q, unit[i] + unit[j]) - alone[i] - alone[j]
        return out

    def tensions(self, q, qd=None, muscle_forces: dict[str, float] | None = None, *,
                 stiffness: dict[str, float] | None = None, passive_only: bool = False) -> np.ndarray:
        """索ごとの張力 [N]（腱 id 順）。筋は 受動（ケーブル則）+ 能動（与えた力）。"""
        q = self.coords(q)
        qd = np.zeros(self.nv) if qd is None else self.coords(qd)
        forces = muscle_forces or {}
        out = np.zeros(len(self.string_names))
        for i, name in enumerate(self.string_names):
            s = self.strings[name]
            length, grad, _ = self._evaluate(name, q)
            k = s.stiffness if stiffness is None else stiffness.get(name, s.stiffness)
            t = self.cable_tension(length - s.rest_length, k, s.damping, float(grad @ qd))
            if s.kind == "muscle" and not passive_only:
                t += float(forces.get(name, 0.0))
            out[i] = t
        return out

    def generalized_force(self, q, qd=None, muscle_forces: dict[str, float] | None = None, *,
                          gravity: bool = True) -> dict[str, np.ndarray]:
        """独立計算した一般化力の内訳。total = 0 が（保持されていない座標の）静的平衡条件。"""
        q = self.coords(q)
        qd_v = np.zeros(self.nv) if qd is None else self.coords(qd)
        jac = self.jacobian(q) if self.string_names else np.zeros((0, self.nv))
        passive = self.tensions(q, qd_v, None, passive_only=True)
        active = np.array([
            float((muscle_forces or {}).get(n, 0.0)) if self.strings[n].kind == "muscle" else 0.0
            for n in self.string_names
        ])
        out = {
            "cable": -(jac.T @ passive) if len(passive) else np.zeros(self.nv),
            "actuator": -(jac.T @ active) if len(active) else np.zeros(self.nv),
            "joint_spring": -self.joint_k * (q - self.joint_ref),
            "joint_damper": -self.joint_c * qd_v,
            "gravity": self.gravity_force(q) if gravity else np.zeros(self.nv),
        }
        out["total"] = sum(out.values())
        return out

    def potential_energy(self, q, muscle_forces: dict[str, float] | None = None) -> float:
        """位置エネルギー: 重力 + 関節ばね + 索の弾性 + 一定筋力のポテンシャル F·L。"""
        q = self.coords(q)
        total = self.gravity_energy(q) + 0.5 * float(self.joint_k @ (q - self.joint_ref) ** 2)
        forces = muscle_forces or {}
        for name in self.string_names:
            s = self.strings[name]
            length = self._evaluate(name, q)[0]
            x = length - s.rest_length
            if x > 0.0 and s.stiffness > 0.0:
                total += 0.5 * s.stiffness * x * x
            if s.kind == "muscle":
                total += float(forces.get(name, 0.0)) * length
        return total

    # ------------------------------------------------------------------ 静的平衡（独立ソルバ）
    def solve_equilibrium(self, q0, free: list[str], muscle_forces: dict[str, float] | None = None, *,
                          tol: float = 1.0e-10, max_iter: int = 400) -> tuple[np.ndarray, dict]:
        """``free`` に挙げた座標について Σ力 = 0 を満たす姿勢を求める（他の座標は q0 のまま固定）。

        位置エネルギーの減少を保証する減衰ニュートン法。ヘッセ行列は自前の一般化力の中心差分。
        索の張り／たるみの切り替わりで力は C0 なので、直線探索で頑健にしている。
        """
        q = self.coords(q0).copy()
        idx = np.array([self.index[n] for n in free], dtype=int)
        # 座標の代表スケール（ヒンジ: rad、ノード: m）。残差は N m と N が混ざるので、この尺度で無次元化して判定する
        scale = np.array([1.0 if n in JOINTS else 1.0e-2 for n in free])

        def grad(qv: np.ndarray) -> np.ndarray:
            return -self.generalized_force(qv, None, muscle_forces)["total"][idx]

        def energy(qv: np.ndarray) -> float:
            try:
                return self.potential_energy(qv, muscle_forces)
            except PathError:  # 試行ステップが経路の前提を壊す位置に出た: 採用しない
                return float("inf")

        info = {"iterations": 0, "converged": False, "residual": float("inf")}
        g = grad(q)
        e = energy(q)
        lam = 0.0
        for it in range(max_iter):
            res = float(np.max(np.abs(g * scale)))
            info.update(iterations=it, residual=res)
            if res < tol:
                info["converged"] = True
                break
            n = len(idx)
            hess = np.zeros((n, n))
            for a in range(n):
                h = 1.0e-7 * scale[a]
                qp, qm = q.copy(), q.copy()
                qp[idx[a]] += h
                qm[idx[a]] -= h
                hess[:, a] = (grad(qp) - grad(qm)) / (2.0 * h)
            hess = 0.5 * (hess + hess.T)
            stepped = False
            for _ in range(40):
                try:
                    damp = lam * np.diag(1.0 / (scale * scale))
                    step = -np.linalg.solve(hess + damp, g)
                except np.linalg.LinAlgError:
                    lam = max(lam * 10.0, 1.0e-6)
                    continue
                if float(g @ step) >= 0.0:  # 下り方向でない（不定のヘッセ行列）: 減衰を強める
                    lam = max(lam * 10.0, 1.0e-6)
                    continue
                t = 1.0
                for _ in range(30):
                    qn = q.copy()
                    qn[idx] += t * step
                    en = energy(qn)
                    if en <= e + 1.0e-4 * t * float(g @ step) or abs(en - e) <= 1.0e-15 * max(1.0, abs(e)):
                        gn = grad(qn)
                        # エネルギーが丸め誤差の水準に入ったら、残差が減ることを条件にする
                        if en < e or float(np.max(np.abs(gn * scale))) < res:
                            q, g, e = qn, gn, en
                            stepped = True
                            break
                    t *= 0.5
                if stepped:
                    lam *= 0.3
                    break
                lam = max(lam * 10.0, 1.0e-6)
            if not stepped:
                break
        return q, info
