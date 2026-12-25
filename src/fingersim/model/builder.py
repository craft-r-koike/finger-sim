"""MjSpec を組み立てる低レベル部品（骨格・ノード・ドラム・索・筋）。

モデル化の原則（docs/model.md に根拠を記載）
    * 関節は可動域制限のない 1 自由度ヒンジ。無限回転しても腱長が不連続にならないよう、
      関節をまたぐ経路は次の 2 種類だけを使う。
        - ドラム（MuJoCo の spool）: 遠位骨に固定した関節同軸の円筒に腱を係留して巻き取る。
          モーメントアーム一定。何回転でも巻き取り、巻き戻し切ると係留点への直線に連続に移行する。
        - 弦: 近位骨上の経由点と遠位骨上の経由点を結ぶ直線。姿勢依存のモーメントアームを持ち、
          関節角について周期的かつ滑らか（両端が関節中心から等距離でない限り）。
      sidesite 付きの通常の巻き付けは 1 回転ごとに腱長が跳ぶため使わない。
    * 組織は「引っ張りのみ」の索（springlength="0 L" のケーブル）。たるめば力はゼロ。
    * 腱膜の分岐・合流はノード（骨背面のレール上を滑る小質点）で表す。
      レール端の係留も索で表し、指そのものには MuJoCo の拘束（関節リミット・接触）を使わない。
      したがって全ての力が滑らかな受動要素か筋力で、エネルギー収支を厳密に追跡できる。
    * 唯一の拘束は「関節の保持」（実験用の外部固定具）。関節ごとに等式拘束を用意しておき、
      シナリオで保持を指定した関節だけ有効にする。無効な拘束は計算に一切関与しない。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import mujoco

from .params import MM, FingerParams

JOINTS: tuple[str, ...] = ("mcp", "pip", "dip")
BONES: tuple[str, ...] = ("mc", "pp", "mp", "dp")
#: 関節 -> (近位骨, 遠位骨)
JOINT_BONES: dict[str, tuple[str, str]] = {"mcp": ("mc", "pp"), "pip": ("pp", "mp"), "dip": ("mp", "dp")}

GROUP_BONE, GROUP_SITE, GROUP_DRUM = 0, 2, 3

#: 関節保持（等式拘束）の硬さ。MuJoCo の柔らかい拘束は、保持する自由度の有効慣性が小さいほど柔らかくなる
#: （ずれ ∝ (1-d)/d × 時定数² × 負荷 / 有効慣性）ので、いちばん軽い DIP で決める。時定数 2 ms・
#: インピーダンス 0.9999（MuJoCo の上限）で、0.05 N m の負荷に対するずれは MCP 約 0.0001°、PIP 約 0.002°、
#: DIP 約 0.013°。時定数は 2×dt 以上が必要（dt <= 1 ms で成立）。
LOCK_SOLREF = (0.002, 1.0)
LOCK_SOLIMP = (0.9999, 0.9999, 0.001, 0.5, 2.0)


def lock_name(joint: str) -> str:
    return f"lock_{joint}"

PathElem = tuple[Literal["site", "spool"], str]


@dataclass
class StringInfo:
    """索 1 本（MuJoCo の spatial tendon 1 本に対応）。"""

    name: str
    tissue: str
    kind: Literal["cable", "muscle"]
    path: tuple[PathElem, ...]
    stiffness: float = 0.0  # [N/m]
    damping: float = 0.0  # [N s/m]
    slack: float = 0.0  # 自然長の上乗せ [m]（正 = たるみ、負 = 予張力）
    rest_pose_deg: dict[str, float] = field(default_factory=dict)  # 自然長を定義する姿勢（既定は全関節 0°）
    fmax: float = 0.0  # 筋の最大（能動）張力 [N]
    tone: float = 0.0  # 筋: 基準姿勢での受動張力 [N]
    structural: bool = False  # ノードのレール端係留など、解剖学的組織ではない補助索
    rgba: tuple[float, float, float, float] = (0.85, 0.2, 0.2, 1.0)
    width: float = 0.6 * MM
    # ビルド後に埋まる
    rest_length: float = 0.0
    tendon_id: int = -1
    actuator_id: int = -1


@dataclass
class NodeInfo:
    name: str
    bone: str
    x0: float
    lo: float
    hi: float
    z: float
    mass: float
    site: str = ""
    joint: str = ""


@dataclass
class DrumInfo:
    name: str
    joint: str
    side: Literal["dorsal", "volar"]
    radius: float
    advance_deg: float
    geom: str = ""
    anchor: str = ""


class SpecBuilder:
    """FingerParams から MjSpec を組み立てる。組織定義 (tissues.py) がこの部品を呼ぶ。"""

    def __init__(self, params: FingerParams):
        self.p = params
        self.spec = mujoco.MjSpec()
        self.spec.modelname = f"fingersim_{params.name}"
        self.bodies: dict[str, mujoco.MjsBody] = {}
        self.bone_length: dict[str, float] = {
            "mc": params.mc_length,
            "pp": params.pp.length,
            "mp": params.mp.length,
            "dp": params.dp.length,
        }
        self.sites: dict[str, tuple[str, float, float]] = {}
        self.nodes: dict[str, NodeInfo] = {}
        self.drums: dict[str, DrumInfo] = {}
        self.strings: dict[str, StringInfo] = {}
        self.joint_damping: dict[str, float] = dict.fromkeys(JOINTS, 0.0)
        self.joint_stiffness: dict[str, float] = dict.fromkeys(JOINTS, 0.0)
        self.joint_springref_deg: dict[str, float] = dict.fromkeys(JOINTS, 0.0)
        self._joints: dict[str, mujoco.MjsJoint] = {}
        self.locks: dict[str, float] = {}  # 保持する関節 -> 角度 [rad]
        self._configure_options()
        self._add_skeleton()

    # ------------------------------------------------------------------ 基本設定
    def _configure_options(self) -> None:
        opt = self.spec.option
        opt.timestep = 2.0e-4
        opt.integrator = mujoco.mjtIntegrator.mjINT_RK4
        opt.gravity = [0.0, 0.0, -9.81]
        opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_ENERGY)
        # 接触は使わない。発散を自動リセットで隠さない（HealthMonitor が検出して止める）。
        opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT) | int(mujoco.mjtDisableBit.mjDSBL_AUTORESET)
        self.spec.compiler.autolimits = True
        self.spec.compiler.degree = False  # 角度は全てラジアンで渡す

    def _add_skeleton(self) -> None:
        p = self.p
        cap = mujoco.mjtGeom.mjGEOM_CAPSULE
        sph = mujoco.mjtGeom.mjGEOM_SPHERE
        bone_rgba = [0.93, 0.90, 0.82, 1.0]

        def visual(body, name, gtype, rgba=bone_rgba, **kw):
            body.add_geom(name=name, type=gtype, rgba=rgba, contype=0, conaffinity=0, density=0.0, group=GROUP_BONE, **kw)

        mc = self.spec.worldbody.add_body(name="mc", pos=[-p.mc_length, 0.0, 0.0])
        visual(mc, "mc_shaft", cap, fromto=[0, 0, 0, p.mc_length, 0, 0], size=[p.mc_radius, 0, 0])
        visual(mc, "mc_head", sph, pos=[p.mc_length, 0, 0], size=[p.mcp.head_radius, 0, 0])
        self.bodies["mc"] = mc

        parent = mc
        chain = (("pp", "mcp", p.pp, p.pip.head_radius), ("mp", "pip", p.mp, p.dip.head_radius), ("dp", "dip", p.dp, 0.0))
        for bone, joint, seg, head_r in chain:
            body = parent.add_body(name=bone, pos=[self.bone_length[parent.name], 0.0, 0.0])
            body.mass = seg.mass
            body.ipos = [seg.com, 0.0, 0.0]
            body.inertia = [seg.inertia_long, seg.inertia_flex, seg.inertia_flex]
            body.explicitinertial = True
            j = body.add_joint(name=joint, type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0], pos=[0, 0, 0])
            self._joints[joint] = j
            visual(body, f"{bone}_shaft", cap, fromto=[0, 0, 0, seg.length, 0, 0], size=[seg.radius, 0, 0])
            if head_r > 0:
                visual(body, f"{bone}_head", sph, pos=[seg.length, 0, 0], size=[head_r, 0, 0])
            else:
                visual(body, f"{bone}_tip", sph, pos=[seg.length, 0, 0], size=[seg.radius * 1.15, 0, 0])
            self.bodies[bone] = body
            parent = body

    # ------------------------------------------------------------------ 部品
    def site(self, name: str, bone: str, x: float, z: float) -> str:
        """骨 ``bone`` の座標 (x, 0, z) にサイトを置く。同名で同じ定義なら再利用する。"""
        if name in self.sites:
            if self.sites[name] != (bone, x, z):
                raise ValueError(f"site {name} redefined with a different position")
            return name
        self.bodies[bone].add_site(
            name=name, pos=[x, 0.0, z], size=[0.5 * MM, 0, 0], rgba=[0.2, 0.2, 0.2, 1.0], group=GROUP_SITE
        )
        self.sites[name] = (bone, x, z)
        return name

    def joint_site(self, name: str, joint: str, side: Literal["prox", "dist"], xz: tuple[float, float]) -> str:
        """関節中心を原点とした座標で経由点を置く（prox: 近位骨上で x<0、dist: 遠位骨上で x>0）。"""
        prox, dist = JOINT_BONES[joint]
        x, z = xz
        if side == "prox":
            return self.site(name, prox, self.bone_length[prox] + x, z)
        return self.site(name, dist, x, z)

    def node(self, name: str, bone: str, x0: float, lo: float, hi: float, z: float, *, rein_stiffness: float) -> str:
        """骨背面のレール（骨長軸方向の 1 自由度）を滑るノードを作り、そのサイト名を返す。

        レール範囲 [lo, hi] の端は拘束ではなく引っ張り専用の係留索で表す（近位端の係留は
        矢状索・腱膜の骨付着に相当）。
        """
        if name in self.nodes:
            return self.nodes[name].site
        mass = self.p.node_mass
        body = self.bodies[bone].add_body(name=f"node_{name}", pos=[x0, 0.0, z])
        body.mass = mass
        body.ipos = [0.0, 0.0, 0.0]
        r_g = 1.0 * MM
        body.inertia = [0.4 * mass * r_g * r_g] * 3
        body.explicitinertial = True
        jname = f"rail_{name}"
        body.add_joint(name=jname, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0], pos=[0, 0, 0])
        body.add_geom(
            name=f"node_{name}_g", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.9 * MM, 0, 0],
            rgba=[0.95, 0.75, 0.1, 1.0], contype=0, conaffinity=0, density=0.0, group=GROUP_SITE,
        )
        sname = f"n_{name}"
        body.add_site(name=sname, pos=[0, 0, 0], size=[0.6 * MM, 0, 0], rgba=[0.95, 0.75, 0.1, 1.0], group=GROUP_SITE)
        info = NodeInfo(name, bone, x0, lo, hi, z, mass, site=sname, joint=jname)
        self.nodes[name] = info
        margin = 6.0 * MM
        # 下限係留: 遠位側のアンカーから張る索。ノードが lo より近位へ行くと張る。
        a_lo = self.site(f"rein_{name}_lo_a", bone, hi + margin, z)
        a_hi = self.site(f"rein_{name}_hi_a", bone, lo - margin, z)
        c = 2.0 * self.p.rein_damping_ratio * math.sqrt(rein_stiffness * mass)
        for tag, anchor, rest in (("lo", a_lo, (hi + margin) - lo), ("hi", a_hi, hi - (lo - margin))):
            s = StringInfo(
                name=f"rein_{name}_{tag}", tissue=f"node:{name}", kind="cable",
                path=(("site", sname), ("site", anchor)), stiffness=rein_stiffness, damping=c,
                structural=True, rgba=(0.6, 0.6, 0.6, 0.35), width=0.25 * MM,
            )
            s.rest_length = rest
            self.strings[s.name] = s
        return sname

    def drum(self, name: str, joint: str, side: Literal["dorsal", "volar"], radius: float, advance_deg: float) -> DrumInfo:
        """関節 ``joint`` と同軸のドラムを遠位骨に作る。係留点は頂点（背側）/底点（掌側）から
        ``advance_deg`` だけ遠位へ回り込んだ位置。"""
        if name in self.drums:
            return self.drums[name]
        _, dist = JOINT_BONES[joint]
        body = self.bodies[dist]
        gname = f"drum_{name}"
        body.add_geom(
            name=gname, type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[radius, 2.0 * MM, 0], pos=[0, 0, 0],
            quat=[math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0], rgba=[0.55, 0.7, 0.9, 0.25],
            contype=0, conaffinity=0, density=0.0, group=GROUP_DRUM,
        )
        a = math.radians(advance_deg)
        sign = 1.0 if side == "dorsal" else -1.0
        anchor = self.site(f"anchor_{name}", dist, radius * math.sin(a), sign * radius * math.cos(a))
        info = DrumInfo(name, joint, side, radius, advance_deg, geom=gname, anchor=anchor)
        self.drums[name] = info
        return info

    def spool(self, drum: DrumInfo) -> tuple[PathElem, PathElem]:
        """経路要素 (係留サイト, スプール)。直後にフェアリード（近位側のサイト）を続けること。"""
        return ("site", drum.anchor), ("spool", drum.name)

    def add_string(self, s: StringInfo) -> StringInfo:
        if s.name in self.strings:
            raise ValueError(f"duplicate string {s.name}")
        self.strings[s.name] = s
        return s

    def critical_damping(self, stiffness: float, mass: float) -> float:
        """減衰比 ``cable_damping_ratio`` を与える粘性係数 c = 2 ζ sqrt(k m)。"""
        return 2.0 * self.p.cable_damping_ratio * math.sqrt(max(stiffness, 0.0) * mass)

    def bone_reference_mass(self, joint: str, arm: float) -> float:
        """関節 ``joint`` より遠位の節の慣性をアーム ``arm`` の位置の等価質量に換算する（減衰設定用）。"""
        _, dist = JOINT_BONES[joint]
        seg = self.p.segment(dist)
        inertia = seg.inertia_flex + seg.mass * seg.com * seg.com
        return inertia / max(arm * arm, 1e-12)

    # ------------------------------------------------------------------ 関節の受動特性
    def set_joint_passive(self, joint: str, *, damping: float | None = None, stiffness: float | None = None,
                          rest_deg: float | None = None) -> None:
        if damping is not None:
            self.joint_damping[joint] = damping
        if stiffness is not None:
            self.joint_stiffness[joint] = stiffness
        if rest_deg is not None:
            self.joint_springref_deg[joint] = rest_deg

    def lock_joint(self, joint: str, angle_rad: float) -> None:
        self.locks[joint] = angle_rad

    # ------------------------------------------------------------------ 仕上げ
    def finalize(self) -> None:
        """登録済みの索・筋・関節特性を MjSpec に書き出す（自然長は後段で確定させる）。"""
        for joint, j in self._joints.items():
            j.damping = [self.joint_damping[joint], 0.0, 0.0]
            j.stiffness = [self.joint_stiffness[joint], 0.0, 0.0]
            j.springref = math.radians(self.joint_springref_deg[joint])
            eq = self.spec.add_equality()
            eq.name = lock_name(joint)
            eq.type = mujoco.mjtEq.mjEQ_JOINT
            eq.objtype = mujoco.mjtObj.mjOBJ_JOINT
            eq.name1 = joint
            data = [0.0] * len(eq.data)
            data[0] = self.locks.get(joint, 0.0)  # 目標角（qpos0 = 0 からの差）
            data[1] = 1.0
            eq.data = data
            eq.active = joint in self.locks
            eq.solref = list(LOCK_SOLREF)
            eq.solimp = list(LOCK_SOLIMP)
        for s in self.strings.values():
            t = self.spec.add_tendon(name=s.name)
            t.width = s.width
            t.rgba = list(s.rgba)
            t.group = 1 if s.structural else 0
            for kind, target in s.path:
                if kind == "site":
                    t.wrap_site(target)
                elif kind == "spool":
                    drum = self.drums[target]
                    w = t.wrap_geom(drum.geom, "")
                    # 基準姿勢で係留点からフェアリードまでに巻いている量（回転数）。係留点はドラムの頂点（掌側ドラムは
                    # 底点）から advance_deg だけ遠位へ回り込んでいるので、その角度ぶん巻いた状態から始まる。
                    # 0 のままでも 90° までは MuJoCo が正しい向きを選ぶが、100〜120° を超えると逆向きの巻き付きを
                    # 選び、モーメントアームの符号が黙って反転する。
                    w.turns = (1.0 if drum.side == "dorsal" else -1.0) * drum.advance_deg / 360.0
                else:  # pragma: no cover - 定義ミス
                    raise ValueError(f"unknown path element {kind}")
            if s.kind == "cable":
                t.stiffness = [s.stiffness, 0.0, 0.0]
                t.damping = [s.damping, 0.0, 0.0]
                # 仮の自然長。build.py が基準姿勢の経路長から確定値を入れ直す。
                t.springlength = [0.0, max(s.rest_length, 1.0e-4)]
            else:
                if s.stiffness > 0.0:  # 受動弾性（引っ張り専用）。自然長は build.py が確定させる
                    t.stiffness = [s.stiffness, 0.0, 0.0]
                    t.damping = [s.damping, 0.0, 0.0]
                    t.springlength = [0.0, 1.0]
                a = self.spec.add_actuator(name=f"m_{s.name}", trntype=mujoco.mjtTrn.mjTRN_TENDON, target=s.name)
                gain = [0.0] * len(a.gainprm)
                gain[0] = -1.0  # ctrl = 張力 [N]。負のゲインで腱を短縮方向に引く
                a.gainprm = gain
                a.ctrlrange = [0.0, s.fmax]
                a.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
