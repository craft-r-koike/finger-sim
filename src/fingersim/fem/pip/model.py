"""P01/P02 用の FEBio 4.13 R5 デッキ。骨の角度だけを指定し、腱の移動量は未知とする。"""

from __future__ import annotations

import hashlib
import json
import math
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, replace
from functools import cached_property

import numpy as np

from ..model import Deck, tag
from ..solid import end_weights, extrude
from . import CONTACT_TANGENTS, edge_spacing
from .distal import extend_fdp, terminal_tendon
from .geometry import bones, central_footprint, central_seat, contact_bone, dip_origin, footprints, rotate
from .ip_restraints import oblique_ligaments

VARIANTS = ("intact", "central-release", "triangle-release", "transverse-release", "flexors")
STOPS = (0, 15, 30, 40, 45, 60, 75, 90)
DENSITY = 1.1e-9
PLATE_TRAVEL = 3.3
CONTACT_POINTS = (4, 16, 64, 89, 233, 256, 625, 1597)
SUPPORT_PROFILES = ("uniform", "soft_rim", "stiff_rim", "proportional", "proximal", "distal")
SUPPORT_GRADES = ("constant", "bone", "tendon")
DISTORTION = (0.0, 0.0625, 0.25, 1.0, 4.0, 8.0)
COMPRESSION = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0)
RECESSES = (0.0, 0.0625, 0.125, 0.25, 0.5, 1.0)


@dataclass(frozen=True)
class PipCase:
    """負荷は背側で共通把持部、掌側で FDP に作用。左右の FDS は独立に指定する。"""

    variant: str = "intact"
    level: int = 0
    solid_layers: int = 0
    angle: int = 90
    increment: float = 2.0
    mu: float = 0.0
    load: float = 1.0
    fds_load: float = 0.35
    traction: str = "parametric"
    sheath_scale: float = 1.0
    slip_x: bool = False
    shift: float = 0.0
    plate_travel: float = PLATE_TRAVEL
    bone_level: int = 0
    central_grid: str = "nested"
    central_shell: str = "eas"
    peripheral_shell: str = "eas"
    central_mount: str = "clamp"
    mount_substeps: int = 1
    support_layers: int = 0
    support_modulus: int = 0
    support_resolution: int = 8
    support_profile: str = "uniform"
    support_grade: str = "constant"
    support_recess: float = 0.0
    support_compression: float = 0.0
    support_distortion: float = 0.0
    contact_points: int = 4
    closed_bone: bool = False
    section_order: int = 0
    tensor_penalty: bool = False
    nominal_penalty: bool = False
    paired_contact: bool = False
    contact_tangent: str = "standard"
    position_correction: bool = False
    fdp_width_factor: int = 1
    fdp_length_factor: int = 1
    a3_refinement: int = 1
    fdp_section: str = "mesh"
    fds_edges: str = "base"
    fds_edge_factor: int = 1
    volar_grid: str = "native"
    layer_spacing: str = "uniform"
    extensor_profile: str = "surface"
    extension: int = 0
    penalty: float = 1.0
    reverse: bool = False
    dynamic: bool = False
    test: str = "P01"
    ls_check_jacobians: bool = False
    max_augmentations = 40
    contact = requires_patch = True
    regularization = 0.12

    def __post_init__(self):
        if self.test != "P01" or self.variant not in VARIANTS:
            raise ValueError("未知の P01 条件です")
        if type(self.ls_check_jacobians) is not bool or (self.ls_check_jacobians and not self.layers):
            raise ValueError("反復中の体積比の検査は立体要素で真偽値を指定します")
        if type(self.mount_substeps) is not int or self.mount_substeps not in (1, 2, 4, 8, 16, 32):
            raise ValueError("付着変位の補間分割は 1、2、4、8、16、32 のいずれかです")
        if self.traction not in ("parametric", "area"):
            raise ValueError("P01 の端面荷重分布は parametric または area です")
        if self.central_shell not in ("eas", "standard") or (
            self.central_shell != "eas" and (self.volar or self.layers)
        ):
            raise ValueError("中央索のシェル形式は背側のシェルだけに指定できます")
        if self.peripheral_shell not in ("eas", "standard") or (
            self.peripheral_shell == "standard" and self.central_shell != "standard"
        ):
            raise ValueError("側索・靱帯の標準シェルは中央索も標準シェルの場合に指定できます")
        if self.central_mount not in ("clamp", "edge", "tail", "footprint") or (
            self.central_mount != "clamp" and (self.volar or self.variant == "central-release")
        ):
            raise ValueError("中央索の付着条件は中央索を固定した背側だけに指定できます")
        if bool(self.support_layers) != bool(self.support_modulus) or (
            self.support_layers
            and (
                self.variant != "intact"
                or self.central_mount != "footprint"
                or not self.layers
                or self.dynamic
                or self.reverse
                or self.increment > 2
            )
        ):
            raise ValueError("仮想付着層は全付着・中央索下面支持の準静的立体で、層数と弾性率を組にして指定します")
        if (
            type(self.support_resolution) is not int
            or self.support_resolution not in (8, 128, 2048)
            or (self.support_resolution != 8 and not self.support_layers)
        ):
            raise ValueError("骨面への適合分割は支持層がある場合に 8、128 または 2048 を指定します")
        if (
            self.support_profile not in SUPPORT_PROFILES
            or self.support_grade not in SUPPORT_GRADES
            or (not self.support_layers and (self.support_profile != "uniform" or self.support_grade != "constant"))
        ):
            raise ValueError("弾性率分布は仮想付着層を使用する場合だけ指定できます")
        if (
            type(self.support_recess) not in (int, float)
            or self.support_recess not in RECESSES
            or (self.support_recess and self.support_layers < 2)
        ):
            raise ValueError("近位壁を後退させるには支持層が 2 層以上必要です。後退量を確認してください")
        if (
            type(self.support_compression) not in (int, float)
            or self.support_compression not in COMPRESSION
            or (self.support_compression and not self.support_layers)
        ):
            raise ValueError("体積圧縮の指数は仮想付着層に対して指定してください")
        if (
            type(self.support_distortion) not in (int, float)
            or self.support_distortion not in DISTORTION
            or (self.support_distortion and not self.support_layers)
        ):
            raise ValueError("等容変形の係数は仮想付着層に対して指定してください")
        if self.footprint_cells and self.extensor_profile != "surface":
            raise ValueError("中央索の付着面の延長は骨表面を直接用いる場合だけ指定できます")
        if self.fdp_width_factor != 1 and not self.volar:
            raise ValueError("FDP の幅方向細分は掌側だけに指定できます")
        if self.fdp_length_factor != 1 and not (self.volar and self.layers):
            raise ValueError("FDP の長手方向の細分は掌側立体だけに指定できます")
        if self.a3_refinement != 1 and not (self.volar and self.layers):
            raise ValueError("両面の形を保つ A3 の細分は掌側立体だけに指定できます")
        if self.fdp_section not in ("mesh", "facets", "analytic", "analytic_profile", "analytic_offset") or (
            self.fdp_section != "mesh" and not (self.volar and self.layers)
        ):
            raise ValueError("FDP の外形の対照は掌側立体だけに指定できます")
        if self.fdp_section in ("facets", "analytic_profile", "analytic_offset") and self.fdp_width_factor == 1:
            raise ValueError("既存面の分割には FDP 幅方向の細分を指定してください")
        if self.fds_edge_factor != 1 and not (
            self.volar and self.layers and self.fds_edges == "base" and self.volar_grid == "native"
        ):
            raise ValueError("FDS の接触側の細分には掌側立体の元の外形と分割を指定してください")
        if self.fds_edges not in ("base", "refined", "rounded") or (
            self.fds_edges != "base" and not (self.volar and self.layers)
        ):
            raise ValueError("FDS の縁の対照は掌側立体だけに指定できます")
        if self.volar_grid not in ("native", "coarse", "fine") or (
            self.volar_grid != "native"
            and (
                not self.volar
                or not self.layers
                or self.fds_edges != "base"
                or self.fdp_section != "mesh"
                or self.fdp_width_factor != 1
                or self.fdp_length_factor != 1
                or self.a3_refinement != 1
                or self.traction != "parametric"
            )
        ):
            raise ValueError("共通の参照形状は掌側立体の基準断面・材料座標荷重に指定してください")
        if type(self.tensor_penalty) is not bool or (self.tensor_penalty and self.reverse and not self.volar):
            raise ValueError("法線コンプライアンスの補正は自動接触係数を用いる場合だけ指定できます")
        if type(self.nominal_penalty) is not bool or (
            self.nominal_penalty and (not self.volar or not self.layers or self.tensor_penalty)
        ):
            raise ValueError("公称厚さによる固定係数は掌側立体の自動接触係数と排他的です")
        if type(self.paired_contact) is not bool or (
            self.paired_contact and not (self.nominal_penalty and self.section_order)
        ):
            raise ValueError("両面からの接触積分には掌側立体の区間積分と公称係数が必要です")
        if self.contact_tangent not in CONTACT_TANGENTS or (
            self.contact_tangent != "standard" and not self.paired_contact
        ):
            raise ValueError("面内と移動する縁の接線は両面積分に指定してください")
        if type(self.position_correction) is not bool or (self.position_correction and not self.paired_contact):
            raise ValueError("座標の丸め残差は両面積分の対照試験に指定してください")
        if type(self.closed_bone) is not bool or (
            self.closed_bone
            and (
                self.volar or self.layers or self.reverse or self.mu or self.contact_points != 4 or self.tensor_penalty
            )
        ):
            raise ValueError("閉曲面での接触検査は背側シェル下面と剛体骨の片面・無摩擦接触に限ります")
        if self.contact_points != 4 and self.reverse and not self.volar:
            raise ValueError("主面が骨の三角形だけの条件に四角形の積分則は指定できません")
        if self.section_order and (not self.layers or self.contact_points != 4 or (self.reverse and not self.volar)):
            raise ValueError("接触区間の分割積分は四角形主面の立体に対して固定積分則と別に指定します")
        if self.extensor_profile not in ("surface", "fitted", "qian") or (
            self.volar and self.extensor_profile != "surface"
        ):
            raise ValueError("中央索と側索の厚み・断面の対照は背側 P01 だけに指定できます")
        if type(self.slip_x) is not bool or (self.slip_x and not self.volar):
            raise ValueError("滑走の x 成分は掌側 P01 だけに指定できます")
        if self.layer_spacing not in ("uniform", "graded") or (
            self.layer_spacing == "graded" and self.layers in (0, 2)
        ):
            raise ValueError("両表面に節点を寄せるには厚さ方向に 4 層以上が必要です")
        if (
            self.central_grid not in ("nested", "cosine", "uniform")
            or (self.volar and self.central_grid != "nested")
            or (self.central_grid == "cosine" and not self.level)
        ):
            raise ValueError("中央索の分割は背側だけに指定できます。旧分割 cosine は中・細メッシュが対象です")
        for key, choices in (
            ("angle", (15, 90)),
            ("level", (0, 1, 2)),
            ("bone_level", (0, 1, 2)),
            ("extension", (0, 4)),
            ("solid_layers", (0, 2, 4, 8, 16, 32, 64)),
            ("support_layers", (0, 1, 2, 4, 8)),
            ("support_modulus", (0, 3, 6, 12)),
            ("contact_points", CONTACT_POINTS),
            ("section_order", (0, 2, 4, 8)),
            ("fdp_width_factor", (1, 2, 4, 8, 16)),
            ("fdp_length_factor", (1, 2, 4, 8, 16)),
            ("fds_edge_factor", (1, 2, 4, 8, 16)),
            ("a3_refinement", (1, 2, 4)),
        ):
            if type(getattr(self, key)) is not int or getattr(self, key) not in choices:
                raise ValueError(f"P01 の {key} が範囲外です {choices}")
        if type(self.reverse) is not bool or type(self.dynamic) is not bool:
            raise ValueError("主従の入替と動解析の指定は bool です")
        if (self.volar_grid, self.level) in (("fine", 2), ("coarse", 0)):
            # 参照元そのものは同じデッキと同じ試行 ID を使う。
            object.__setattr__(self, "volar_grid", "native")
        for key, lo, hi in (
            ("load", 0.05, 5.0),
            ("fds_load", 0.01, 2.0),
            ("sheath_scale", 0.25, 4.0),
            ("mu", 0.0, 0.3),
            ("penalty", 0.125, 8.0),
            ("increment", 0.5, 2.0),
            ("shift", -0.5, 0.5),
            ("plate_travel", 2.8, 3.8),
        ):
            v = getattr(self, key)
            if type(v) not in (int, float) or not math.isfinite(v) or not lo <= v <= hi:
                raise ValueError(f"P01 の {key} は {lo}〜{hi} です")
            object.__setattr__(self, key, float(v))
        if self.increment not in (0.5, 1.0, 2.0):
            raise ValueError("角度刻みは 0.5、1、2 度から指定してください")
        if self.mu and not self.dynamic:
            raise ValueError("速度依存の動摩擦には --dynamic が必要です")
        if not self.volar and (self.fds_load != 0.35 or self.traction != "parametric" or self.sheath_scale != 1):
            raise ValueError("FDS 荷重、端面荷重分布、A3 の剛性は掌側の試験だけに指定できます")

    def input_parameters(self):
        """再検証で追加したオプションは既定値なら省略し、初回の case.json を保持する。"""
        params = asdict(self)
        if not self.ls_check_jacobians:
            params.pop("ls_check_jacobians")
        if self.central_shell == "eas":
            params.pop("central_shell")
        if self.peripheral_shell == "eas":
            params.pop("peripheral_shell")
        if self.central_mount == "clamp":
            params.pop("central_mount")
        if self.mount_substeps == 1:
            params.pop("mount_substeps")
        if self.support_resolution == 8:
            params.pop("support_resolution")
        if self.support_profile == "uniform":
            params.pop("support_profile")
        if self.support_grade == "constant":
            params.pop("support_grade")
        if self.support_recess:
            params["support_recess"] = float(self.support_recess)
        else:
            params.pop("support_recess")
        if self.support_compression:
            params["support_compression"] = float(self.support_compression)
        else:
            params.pop("support_compression")
        if self.support_distortion:
            params["support_distortion"] = float(self.support_distortion)
        else:
            params.pop("support_distortion")
        if not self.closed_bone:
            params.pop("closed_bone")
        if self.contact_points == 4:
            params.pop("contact_points")
        if not self.section_order:
            params.pop("section_order")
        if not self.tensor_penalty:
            params.pop("tensor_penalty")
        if not self.nominal_penalty:
            params.pop("nominal_penalty")
        if not self.paired_contact:
            params.pop("paired_contact")
        if self.contact_tangent == "standard":
            params.pop("contact_tangent")
        if not self.position_correction:
            params.pop("position_correction")
        if self.fdp_width_factor == 1:
            params.pop("fdp_width_factor")
        if self.fdp_length_factor == 1:
            params.pop("fdp_length_factor")
        if self.fds_edge_factor == 1:
            params.pop("fds_edge_factor")
        if self.a3_refinement == 1:
            params.pop("a3_refinement")
        if self.fdp_section == "mesh":
            params.pop("fdp_section")
        if self.fds_edges == "base":
            params.pop("fds_edges")
        if self.volar_grid == "native":
            params.pop("volar_grid")
        if self.layer_spacing == "uniform":
            params.pop("layer_spacing")
        for option in ("support_layers", "support_modulus"):
            if not params[option]:
                params.pop(option)
        return params

    @property
    def key(self):
        params = self.input_parameters()
        for option in ("bone_level", "extension"):
            if not params[option]:
                params.pop(option)
        if self.plate_travel == PLATE_TRAVEL:
            params.pop("plate_travel")
        if self.traction == "parametric":
            params.pop("traction")
        if self.sheath_scale == 1.0:
            params.pop("sheath_scale")
        if not self.slip_x:
            params.pop("slip_x")
        if self.extensor_profile == "surface":
            params.pop("extensor_profile")
        # 旧版は全レベルで cosine。基準の粗い格子と掌側はどちらの版も同じ。
        if self.central_grid == "cosine" or (self.central_grid == "nested" and (not self.level or self.volar)):
            params.pop("central_grid")
        digest = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:10]
        kind = f"hex{self.layers}" if self.layers else "shell"
        return f"P01-{self.variant}-L{self.level}-{kind}-{digest}"

    @property
    def layers(self):
        return self.solid_layers

    @property
    def thickness_coordinates(self):
        """下面から上面へ。表裏・厚さ中央を保った入れ子状の分割。"""
        t = np.linspace(0.0, 1.0, (self.layers or 1) + 1)
        if self.layer_spacing == "graded":
            return (t + 2 * t**2 * (3 - 2 * t)) / 3
        return t

    @property
    def footprint_cells(self):
        """中央索の停止の近位縁から遠位端までを中節骨の背側に沿わせる要素数。"""
        return 8 * 2**self.level if self.central_mount in ("tail", "footprint") else 0

    @property
    def volar(self):
        return self.variant == "flexors"

    @property
    def preload(self):
        return round(24 / self.increment)

    @cached_property
    def angles(self):
        stops = [0, 15] if self.angle == 15 else STOPS
        out = np.concatenate([np.arange(i, j, self.increment) for i, j in zip(stops[:-1], stops[1:], strict=True)])
        return np.r_[np.zeros(self.preload), out, stops[-1], out[::-1]]

    @cached_property
    def times(self):
        if self.dynamic and self.increment == 2:
            starts = np.arange(self.preload + 1) * self.increment
            travel = 24 + np.cumsum(abs(np.diff(self.angles[self.preload :])))
            return np.r_[starts, travel] / 90
        return np.arange(len(self.angles)) * (self.increment / 90 if self.dynamic else 1)

    @property
    def forces(self):
        x = np.minimum(np.arange(len(self.angles)) / self.preload, 1.0)
        return self.load * x**4

    @cached_property
    def mount_knots(self):
        """規定位置の時刻と回転角。ソルバの必須保存時刻・荷重・角度増分は変えない。"""
        if self.mount_substeps == 1:
            return self.times, self.angles
        fractions = np.arange(self.mount_substeps) / self.mount_substeps
        pairs = self.times[:-1, None] + np.diff(self.times)[:, None] * fractions
        # 予荷重の間は姿勢が変わらない。両端を含め指定点は全てそのままにする。
        mask = (np.diff(self.angles)[:, None] != 0) | (fractions == 0)
        times = np.r_[pairs[mask], self.times[-1]]
        return times, np.interp(times, self.times, self.angles)


def baselines():
    """P02 の基準。掌側のシェル、厚み方向の細分、負荷対照もこの 2 層条件から派生。"""
    return PipCase(), PipCase(variant="flexors", increment=1.0, dynamic=True, mu=0.04, solid_layers=2)


@dataclass
class Sheet:
    name: str
    h: float
    nodes: np.ndarray  # (through, width, length) 1-based, shell uses the upper nodes
    reference: np.ndarray  # node coordinates, including lower face of shell
    axis: int

    def surface(self, bottom=False):
        t = self.nodes[0 if bottom else -1]
        q = np.stack([t[:-1, :-1], t[:-1, 1:], t[1:, 1:], t[1:, :-1]], -1)
        return q[..., ::-1] if bottom and self.solid else q

    @property
    def solid(self):
        return len(self.nodes) > 1

    @property
    def dofs(self):
        return (False,) if self.solid else (False, True)


def mounting_path(point, angles, fraction, travel=PLATE_TRAVEL):
    moved = rotate(point, fraction * angles)
    if fraction == 0.5:
        # 掌側板上の支持。板の移動は角度に対する仮定で、腱鞘の伸びは拘束しない。
        move = travel * (1 - np.cos(np.deg2rad(angles)))
        moved += rotate(np.stack([move * 0, move * 0, -move], -1), fraction * angles)
    return moved


def traction_weights(section):
    """無荷重の端面に一定の x 方向表面力。双一次面の形状関数を 2×2 点で積分する。"""
    a, b, c, d = section[:-1, :-1], section[:-1, 1:], section[1:, 1:], section[1:, :-1]
    weights = np.zeros(section.shape[:2])
    gauss = 0.5 * (1 + np.array([-1, 1]) / np.sqrt(3.0))
    for u in gauss:
        for v in gauss:
            du = (1 - v) * (b - a) + v * (c - d)
            dv = (1 - u) * (d - a) + u * (c - b)
            area = 0.25 * np.linalg.norm(np.cross(du, dv), axis=-1)
            if np.any(area <= 0) or not np.isfinite(area).all():
                raise ValueError("端面の積分点で面積が不正です")
            weights[:-1, :-1] += area * (1 - u) * (1 - v)
            weights[:-1, 1:] += area * u * (1 - v)
            weights[1:, 1:] += area * u * v
            weights[1:, :-1] += area * (1 - u) * v
    return weights / weights.sum()


class PipDeck(Deck):
    def __init__(self, case, *, drive=None):
        clock = drive if drive is not None else case
        super().__init__(clock)
        self.case = case
        solver = self.root.find("Control/solver")
        if drive is None and case.dynamic and case.increment == 2:
            self.root.find("Control/time_steps").text = str(round(case.times[-1] / case.times[1]))
        tag(solver.find("qn_method"), "max_ups", 0)
        solver.find("max_refs").text = "60"
        if getattr(case, "ls_check_jacobians", False):
            tag(solver, "ls_check_jacobians", 1)
        stepper = tag(self.root.find("Control"), "time_stepper")
        tag(stepper, "max_retries", 6)
        tag(stepper, "dtmin", clock.times[1] / 64)
        tag(stepper, "dtmax", 0, lc=self.curve(clock.times, np.full(len(clock.times), clock.times[1])))
        tag(stepper, "aggressiveness", 1)
        tag(stepper, "dtforce", 1)
        self.rigid = tag(self.root, "Rigid")
        self.root.remove(self.rigid)
        self.root.insert(list(self.root).index(self.loads), self.rigid)
        self.ramp = self.curve(clock.times, clock.forces)
        self.sheets = {}
        self.attachment = None
        self.supports = []
        self.bone_ids = {}
        self.grips = []
        self.ties = []
        self.contacts = {}
        self.curve_cache = {}
        self.times = clock.times
        self.angles = case.angles if drive is None else None
        self.forces = clock.forces
        self.base_indices = np.arange(len(clock.times))

    def set_steps(self, times, indices):
        """追加された刻みでは、FEBio に渡した線形補間の境界条件を復元する。"""
        self.times, self.base_indices = times, indices
        self.angles = np.interp(times, self.case.times, self.case.angles)
        self.forces = np.interp(times, self.case.times, self.case.forces)

    def mesh_part(self, name, xyz, ids, elems, faces, kind, h):
        if (
            kind == "q4eas"
            and (self.case.central_shell if name == "central" else self.case.peripheral_shell) == "standard"
        ):
            # FEBio 4.13 は最初の q4eas を読んだ後で既定のシェル形式を変更する。
            if self.mesh.find("Elements[@type='q4eas']") is not None:
                raise ValueError("標準シェルの領域は EAS シェルより先に定義します")
            kind = "quad4"
        xyz = xyz.reshape(-1, 3).round(11)
        nodes = tag(self.mesh, "Nodes", name=name)
        for i, x in enumerate(xyz, self.n + 1):
            tag(nodes, "node", x, id=i)
        group = tag(self.mesh, "Elements", type=kind, name=name)
        for i, e in enumerate(elems, self.ne + 1):
            tag(group, "elem", e, id=i)
        if kind == "hex8":
            tag(self.domains, "SolidDomain", name=name, mat=name)
        else:
            domain = tag(self.domains, "ShellDomain", name=name, mat=name)
            tag(domain, "shell_thickness", h)
        self.pieces[name] = (xyz, ids, faces)
        self.n += len(xyz)
        self.ne += len(elems)

    def bone(self, bone):
        return self.bone_mesh(contact_bone(bone.name, self.case.bone_level))

    def bone_mesh(self, bone, *, prescribe=True):
        name = bone.name
        mid = len(self.mat) + 1
        mat = tag(self.mat, "material", type="rigid body", id=mid, name=name)
        tag(mat, "density", 1.8e-9)
        tag(mat, "E", 12000)
        tag(mat, "v", 0.3)
        tag(mat, "override_com", 1)
        tag(mat, "center_of_mass", getattr(self, "dip_axis", dip_origin()) if name == "p3" else "0,0,0")
        ids = np.arange(len(bone.vertices)) + self.n + 1
        tri = ids[bone.faces]
        self.mesh_part(name, bone.vertices, ids, tri, tri, "tri3", 0.05)
        self.bone_ids[name] = ids
        bc = tag(self.rigid, "rigid_bc", type="rigid_fixed")
        tag(bc, "rb", mid)
        # P3 の x,z 並進は P2 とともに移動する DIP 軸で受ける。
        free = {"p1": "", "p2": "v", "p3": "xzv"}[name]
        for axis in "xyzuvw":
            if axis not in free:
                tag(bc, f"R{axis}_dof", 1)
        if name == "p2" and prescribe:
            rot = tag(self.rigid, "rigid_bc", type="rigid_rotation")
            tag(rot, "rb", mid)
            tag(rot, "dof", "Rv")
            tag(rot, "value", 1, lc=self.curve(self.case.times, np.deg2rad(self.case.angles)))
        return tri

    def sheet(self, name, top, h, *, e=6.0, ksi=144.0, transverse=False, back=None, shared=None):
        mat = tag(self.mat, "material", type="solid mixture", id=len(self.mat) + 1, name=name)
        tag(mat, "density", DENSITY)
        matrix = tag(mat, "solid", type="neo-Hookean")
        tag(matrix, "E", e)
        tag(matrix, "v", 0.3)
        fiber = tag(mat, "solid", type="fiber-exp-pow")
        for key, v in dict(alpha=1, beta=3, ksi=ksi, lam0=1, mu=0).items():
            tag(fiber, key, v)
        tag(fiber, "fiber", "1,4" if transverse else "1,2", type="local")
        layers = self.case.layers
        if back is None:
            xyz = extrude(top.round(11), h, layers or 1)
            # 参照元で厚さ方向まで生成してから、上下面と各中間面を同じ規則で標本化。
            # 演算後に法線を再計算すると、比較したい共通節点まで動いてしまう。
            if self.case.volar_grid == "fine":
                step = 4 >> self.case.level
                xyz = xyz[:, ::step, ::step].copy()
            elif self.case.volar_grid == "coarse":
                factor = 2**self.case.level
                xyz = np.stack([subdivide(grid, factor, both=True) for grid in xyz])
                if name.startswith("fds_"):
                    # 新しい停止点は CT 表面に沿わせ、断面の各層を一緒に移す。
                    # 元の節点では移動させず、初期位置と 0.065 mm の離隔を維持する。
                    x, y, z = xyz[-1, :, -1].T
                    delta = bones()[1].surface(x, y, dorsal=False) - 0.065 - z
                    delta[::factor] = 0
                    xyz[:, :, -1, 2] += delta
        else:
            if not layers or top.shape != back.shape:
                raise ValueError("指定した下面は立体の上面と同じ分割が必要です")
            xyz = np.linspace(back.round(11), top.round(11), layers + 1)
        if self.case.layer_spacing == "graded":
            # 端と中央は保存。節点間を分割し直すときも初期表面の法線を引き直さない。
            inner = np.delete(np.arange(1, layers), layers // 2 - 1)
            t = self.case.thickness_coordinates[inner, None, None, None]
            xyz[inner] = xyz[0] + t * (xyz[-1] - xyz[0])
        if name == "fdp" and self.case.fdp_length_factor > 1:
            # 既存の材料線、断面と厚み方向の全節点を保って長手だけに節点を足す。
            # 端荷重を配る断面には節点が増えない。基準法線・厚さも再計算しない。
            xyz = np.stack(
                [subdivide(plane.swapaxes(0, 1), self.case.fdp_length_factor).swapaxes(0, 1) for plane in xyz]
            )
        if name.startswith("fds_") and getattr(self.case, "fds_edge_factor", 1) > 1:
            xyz = edge_spacing.registered(xyz, self.case.fds_edge_factor, name)
        nodes = xyz if layers else xyz[-1:]
        if shared is None:
            ids = np.arange(self.n + 1, self.n + 1 + nodes.size // 3).reshape(nodes.shape[:-1])
        else:
            # 既存の組織の縁へ直接接続。共有面に重複した自由度や質量を足さない。
            ids = np.zeros(nodes.shape[:-1], dtype=int)
            for index, other in shared:
                if ids[index].any() or ids[index].shape != other.shape or other.min() < 1 or other.max() > self.n:
                    raise ValueError("共有する節点列が不正です")
                ids[index] = other
            fixed = ids != 0
            ref = np.vstack([item[0] for item in self.pieces.values()])
            if not np.allclose(nodes[fixed], ref[ids[fixed] - 1], atol=1e-9, rtol=0):
                raise ValueError("共有節点の座標が一致しません")
            nodes = nodes[~fixed]
            ids[~fixed] = np.arange(self.n + 1, self.n + 1 + len(nodes))
        s = Sheet(name, h, ids, xyz, 1 if transverse else 2)
        faces = np.stack([ids[:, :-1, :-1], ids[:, :-1, 1:], ids[:, 1:, 1:], ids[:, 1:, :-1]], -1).reshape(
            len(ids), -1, 4
        )
        elems = np.concatenate([faces[:-1], faces[1:]], axis=-1).reshape(-1, 8) if layers else faces[0]
        self.mesh_part(name, nodes, ids, elems, faces, "hex8" if layers else "q4eas", h)
        self.sheets[name] = s
        return s

    @property
    def deformable(self):
        if self.attachment is None:
            return self.sheets
        return {**self.sheets, "interface": self.attachment}

    def anchor_name(self, ids):
        return next(k for k, sheet in self.deformable.items() if np.isin(ids[0], sheet.nodes))

    def mount(self, s, index, fraction, *, underside=False):
        """付着節点を骨に追随させる。骨側のみの対照では外表面の移動を拘束しない。"""
        layers = slice(1) if underside else slice(None)
        for bottom in s.dofs:
            if underside and not s.solid and not bottom:
                continue
            ids = s.nodes[(layers, *index)].ravel()
            coords = s.reference if s.solid else s.reference[[0 if bottom else -1]]
            xyz = coords[(layers, *index)].reshape(-1, 3)
            self.supports.append((ids, bottom, xyz, fraction, "xyz"))
            self.move(ids, "y", 0, (bottom,))
            if fraction == 0:
                for a in "xz":
                    self.move(ids, a, 0, (bottom,))
                continue
            support_times, support_angles = self.case.mount_knots
            for node, point in zip(ids, xyz, strict=True):
                path = mounting_path(point, support_angles, fraction, self.case.plate_travel) - point
                for j in (0, 2):
                    vals = tuple(path[:, j].round(11))
                    if vals not in self.curve_cache:
                        self.curve_cache[vals] = self.curve(support_times, vals)
                    self.move([node], "xyz"[j], 1, (bottom,), self.curve_cache[vals])

    def pull(self, s, share, *, param=None):
        ids = s.nodes[:, :, 0]
        for a in "yz":
            self.move(ids, a, 0, s.dofs)
        weights = (
            traction_weights(s.reference[:, :, 0])
            if self.case.traction == "area"
            else end_weights(self.case.layers or 1, ids.shape[1] - 1)
        )
        if self.case.layer_spacing == "graded" and self.case.traction == "parametric":
            # 幅の重みを保ち、厚さ方向も材料座標に対して一定の端面荷重を積分する。
            dz = np.diff(self.case.thickness_coordinates)
            wz = (np.r_[0, dz] + np.r_[dz, 0]) / 2
            weights = wz[:, None] * weights.sum(axis=0)
        if param is not None and self.case.traction == "parametric":
            # 非等間隔でも元と同じ材料座標あたりの分布荷重を積分する。
            lengths = np.diff(param) / (param[-1] - param[0])
            w = (np.r_[0, lengths] + np.r_[lengths, 0]) / 2
            weights = weights.sum(axis=1, keepdims=True) * w
        for bottom in s.dofs:
            w = weights if s.solid else weights[[int(not bottom)]]
            for value in np.unique(w):
                self.force(ids[w == value], -share * value, bottom)
            self.grips.append((ids, bottom, w * share))

    def pair(self, name, a, b, *, mu=0.0, reverse=False, penalty_scale=1.0):
        """接触の主面・相手面ごとに親要素と表裏を対応させる。"""
        factor = (9.0 if self.case.volar else 14.0) * self.case.penalty * penalty_scale
        # 自動係数は表面積 / 親要素体積に比例する。HEX8 の層数に依存しないよう補正。
        penalty = 1.5 * factor / max(1, self.case.layers)
        if self.case.layer_spacing == "graded":
            # 非等間隔でも、平板での k = 倍率 × E / 全厚 を保つ。
            penalty = 1.5 * factor * self.case.thickness_coordinates[1]
        if name == "fdp_a3" and not reverse:
            # A3 の材料倍率による自動ペナルティの比例変化を打ち消す。
            penalty /= self.case.sheath_scale
        if reverse:
            a, b = b, a
        self.contacts[name] = a, b
        self.interface(
            name,
            a[0].reshape(-1, a[0].shape[-1]),
            b[0].reshape(-1, b[0].shape[-1]),
            bottom=a[1],
            second_bottom=b[1],
            friction=mu,
            penalty=penalty,
            tolerance=0.005,
            gaptol=0.001,
            radius=1.2,
            search_tol=0.0001,
        )
        self.contact[-1].find("laugon").text = "0"
        if self.case.closed_bone:
            tag(self.contact[-1], "fs_closed_bone", 1)
        if self.case.contact_points != 4 and a[0].shape[-1] == 4:
            tag(self.contact[-1], "fs_quad_points", self.case.contact_points)
        if self.case.section_order:
            tag(self.contact[-1], "fs_section_order", self.case.section_order)
        if self.case.paired_contact and name != "fds_p2":
            # 両側の四角形から接触域を積分。面積重みを求解時に各 1/2 とする。
            tag(self.contact[-1], "two_pass", 1)
            variant = CONTACT_TANGENTS.index(self.case.contact_tangent)
            if variant:
                tag(self.contact[-1], "fs_variation", variant)
        if self.case.tensor_penalty and not reverse:
            tag(self.contact[-1], "fs_tensor_penalty", 1)
        if reverse or self.case.nominal_penalty:
            # 体積に依存しない対照。入替時は剛体から自動係数が得られないため従来も同じ式。
            # 係数倍率と E / 公称厚みだけで決まり、面の曲率や表層の体積に依存しない。
            h = 1.2 if self.case.extensor_profile == "qian" else 0.62
            stiffness = {"fdp_a3": 12 / 0.33, "p1_dorsal": 6 / h, "p2_dorsal": 6 / h}
            self.contact[-1].find("auto_penalty").text = "0"
            self.contact[-1].find("penalty").text = str(1.5 * factor * stiffness.get(name, 6 / 0.75))
        tag(self.contact[-1], "knmult", 1)

    def xml(self):
        if self.output.find("plotfile") is None:
            for key in self.surface_pairs:
                pair = tag(self.mesh, "SurfacePair", name=key)
                tag(pair, "primary", key + "a")
                tag(pair, "secondary", key + "b")
            plot = tag(self.output, "plotfile", type="febio")
            fields = [
                "displacement",
                "reaction forces",
                "stress",
                "contact force",
                "fs normal load",
                "fs shear load",
                "fs friction loss",
                "fs peak overlap",
                "fs contact area",
                "fs normal slip",
                "fs peak pressure",
                "fs front contact",
                "element kinetic energy",
            ]
            if "carriage" in self.pieces:
                fields += ["rigid force", "rigid torque"]
            if self.case.slip_x:
                fields.append("fs normal slip x")
            if self.case.layers or self.case.central_shell == "standard":
                fields += ["element strain energy"]
            if not self.case.layers:
                fields += [
                    "shell displacement",
                    "nodal shell director",
                    "fs shell reactions",
                    "fs back contact",
                ]
                if self.case.peripheral_shell == "eas":
                    fields.append("fs eas energy")
            if getattr(self.case, "position_correction", False):
                fields.append("fs position correction")
            for field in fields:
                tag(plot, "var", type=field)
            tag(plot, "compression", 0)
            if not len(self.loads):
                self.root.remove(self.loads)
            if not len(self.rigid):
                self.root.remove(self.rigid)
            ET.indent(self.root)
        return super().xml()


def face(s, bottom=False):
    return s.surface(bottom), bottom and not s.solid


def extend(sheet, case):
    """近位端のみに平行な試験片を足す。観察領域の形状と分割は同じまま。"""
    if not case.extension:
        return sheet
    n = case.extension * 2**case.level
    offsets = np.linspace(-case.extension, 0, n, endpoint=False)
    x = sheet[:, :1] + np.stack([offsets, 0 * offsets, 0 * offsets], -1)
    return np.concatenate([x, sheet], axis=1)


def subdivide(points, count, *, both=False):
    """既存の双一次面のまま各辺を等分。新しい法線で厚さを生成しない。"""
    u = np.arange((len(points) - 1) * count + 1) / count
    lo = np.minimum(u.astype(int), len(points) - 2)
    result = points[lo] + (points[lo + 1] - points[lo]) * (u - lo)[:, None, None]
    if both:
        return subdivide(result.swapaxes(0, 1), count).swapaxes(0, 1)
    return result


def fdp_section(c):
    """分割だけを変える対照と、解析的に法線を与える対照。"""
    if c.fdp_section in ("analytic_profile", "analytic_offset"):
        # 基準面の位置と、基準面から反対面までのベクトルを別々に交換する。
        # どちらでも面を丸め直したり、厚さ方向を再計算したりしない。
        u, v = fdp_section(replace(c, fdp_section="facets"))
        x, y = fdp_section(replace(c, fdp_section="analytic"))
        if c.fdp_section == "analytic_profile":
            return x, x + (v - u)
        return u, u + (y - x)
    k = 2**c.level
    factor = 1 if c.fdp_section == "facets" else c.fdp_width_factor
    x, t = np.meshgrid(np.linspace(-18, 21, 72 * k + 1), np.linspace(-np.pi / 2, np.pi / 2, 20 * k * factor + 1))
    y = 2.55 * np.sin(t)
    profile = 1 - np.cos(t)
    z = (
        -5.64
        - 2.6 * (np.minimum(x + 2, 0) / 16) ** 2
        - 0.35 * (np.maximum(x - 2, 0) / 19) ** 2
        + 0.49 * profile
        + 0.22 * profile**3
    )
    top = extend(np.stack([x, y, z], -1), c)
    if c.fdp_section == "mesh":
        return top, None
    if c.fdp_section == "facets":
        count = c.fdp_width_factor
        return subdivide(top, count), subdivide(extrude(top.round(11), 1.15, 1)[0], count)
    # (x,t) に関する偏微分の外積。左右端で dy/dt = 0 でも特異にならない。
    zx = -5.2 * np.minimum(x + 2, 0) / 16**2 - 0.7 * np.maximum(x - 2, 0) / 19**2
    yt = 2.55 * np.cos(t)
    zt = (0.49 + 0.66 * profile**2) * np.sin(t)
    normal = np.stack([-zx * yt, -zt, yt], -1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    bottom = np.stack([x, y, z], -1) - 1.15 * normal
    return top, extend(bottom, c)


def flexors(d, *, distal=False):
    c = d.case
    if c.volar_grid != "native":
        c = replace(c, level=2 if c.volar_grid == "fine" else 0, volar_grid="native")
    k = 2**c.level
    _, m = bones()
    # PIP 単独試験だけは A4 の遠位で切った試験片を P2 に固定する。
    top, back = fdp_section(c)
    if distal:
        top = extend_fdp(top)
    fdp = d.sheet("fdp", top, 1.15, back=back)
    if distal:
        d.anchor_distal(fdp)
    else:
        d.mount(fdp, (slice(None), -1), 1.0)
    d.pull(fdp, 1.0)
    sites = footprints(c.shift)
    slips = []
    for side, sign in (("radial", 1), ("ulnar", -1)):
        site = sites["fds_" + side]
        theta = np.linspace(-1.24, 1.24, 6 * k + 1)
        if c.fds_edges != "base":
            edge = np.linspace(theta[0], theta[k], 4 * k, endpoint=False)
            theta = np.r_[edge, theta[k:-k], -edge[::-1]]
        u, v = np.meshgrid(np.linspace(0, 1, 54 * k + 1), site.width / 2 * np.sin(theta) / np.sin(1.24))
        insertion = site.x
        x = -21 + (21 + insertion) * u
        y = sign * (1.18 + (abs(site.y) - 1.18) * np.maximum(0, x / insertion) ** 2) + v
        end = m.surface(insertion, y[:, -1:], dorsal=False) - 0.065
        z = (
            -4.7
            - 2.25 * (np.minimum(x + 2, 0) / 19) ** 2
            + (end + 4.7) * (np.maximum(x, 0) / insertion) ** 2
            + 0.32 * (y / 2.55) ** 2 * np.clip((4 - x) / 4, 0, 1)
        )
        z -= 0.08 * np.sin(np.pi * np.maximum(0, x / insertion)) ** 2
        top = extend(np.stack([x, y, z], -1), c)
        back = None
        if c.fds_edges == "rounded":
            # 厚さの 1/4 の範囲で滑らかな肩を付ける感度試験。P2 側と停止幅は維持。
            radius = 0.75 / 4
            depth = site.width / 2 - abs(v[:, :1])
            lift = np.maximum(0, radius - depth) ** 2 / (2 * radius)
            bottom = extrude(top.round(11), 0.75, 1)[0]
            back = bottom + (top - bottom) * (lift / 0.75)[..., None]
        s = d.sheet("fds_" + side, top, 0.75, back=back)
        d.mount(s, (slice(None), -1), 1.0)
        param = theta if c.fds_edges != "base" else None
        if c.fds_edge_factor > 1:
            param = edge_spacing.knots(6 * k, c.fds_edge_factor, edge_spacing.side(s.name))
        d.pull(s, c.fds_load / c.load, param=param)
        slips.append(s)
    # A3 の両端と FDP の角に沿って接触積分を細分する。
    half = np.r_[
        np.linspace(0, 2.4, 8 * k, endpoint=False),
        np.linspace(2.4, 3.9, 18 * k, endpoint=False),
        np.linspace(3.9, 4.7, 4 * k + 1),
    ]
    x, y = np.meshgrid(1.5 * np.sin(np.linspace(-1.38, 1.38, 14 * k + 1)) / np.sin(1.38), np.r_[-half[:0:-1], half])
    z = -6.89 + 0.82 * np.maximum(0, abs(y) - 3.0) ** 2
    scale = c.sheath_scale
    top = np.stack([x, y, z], -1)
    back = None
    if c.a3_refinement != 1:
        bottom = extrude(top.round(11), 0.33, 1)[0]
        top = subdivide(top.round(11), c.a3_refinement, both=True)
        back = subdivide(bottom, c.a3_refinement, both=True)
    pulley = d.sheet(
        "a3", top, 0.33, e=12.0 * scale, ksi=160 if scale == 1 else 160 * scale, transverse=True, back=back
    )
    d.mount(pulley, ([0, -1], slice(None)), 0.5)
    for s in slips:
        d.pair(s.name + "_fdp", face(s, True), face(fdp), mu=c.mu or 0, reverse=c.reverse)
    d.pair("fdp_a3", face(pulley), face(fdp, True), mu=c.mu or 0, reverse=c.reverse)
    p2 = d.bone(m)
    d.pair("fds_p2", (np.vstack([s.surface()[:, :-1].reshape(-1, 4) for s in slips]), False), (p2, False))


def sew(d):
    """連続する膜の縁を同じ節点にする。厚さ方向の節点位置も共有し直す。"""
    lookup = np.arange(d.n + 1)
    for ids, other in d.ties:
        if ids.shape != other.shape:
            raise ValueError("結合する節点数が異なります")
        lookup[ids] = other
    # Counts of neighbouring corners weight the shell directors at shared nodes (FEModel::InitShells).
    count = np.zeros(d.n + 1)
    total = np.zeros((d.n + 1, 3))
    for s in d.sheets.values():
        ids = lookup[s.nodes[-1]]
        n = np.full_like(ids, 4.0)
        n[:, [0, -1]] //= 2
        n[[0, -1], :] //= 2
        np.add.at(count, ids, n)
        np.add.at(total, ids, n[..., None] * (s.reference[-1] - s.reference[0]))
    indices = np.flatnonzero(lookup == np.arange(len(lookup)))
    reduced = np.searchsorted(indices, lookup)
    d.mesh.clear()
    d.domains.clear()
    d.pieces.clear()
    d.n = d.ne = 0
    for s in d.sheets.values():
        ids = lookup[s.nodes[-1]]
        normal = total[ids] / count[ids, None]
        for i, t in enumerate(d.case.thickness_coordinates[::-1]):
            s.reference[i] = s.reference[-1] - normal * t
        new = lookup[s.nodes] == s.nodes
        s.nodes = reduced[s.nodes]
        a = s.nodes
        faces = np.stack([a[:, :-1, :-1], a[:, :-1, 1:], a[:, 1:, 1:], a[:, 1:, :-1]], -1).reshape(len(a), -1, 4)
        elems = np.concatenate([faces[:-1], faces[1:]], axis=-1).reshape(-1, 8) if s.solid else faces[0]
        d.mesh_part(s.name, s.reference[-len(a) :][new], a, elems, faces, "hex8" if s.solid else "q4eas", s.h)


def carriage(d, parts, *, x=None):
    """近位の共通把持部は x 並進のみ自由。荷重を 1 回だけ与える。"""
    mid = len(d.mat) + 1
    name = "carriage"
    mat = tag(d.mat, "material", type="rigid body", id=mid, name=name)
    tag(mat, "density", 1e-12)
    tag(mat, "override_com", 1)
    if x is None:
        x = -21 - d.case.extension
    tag(mat, "center_of_mass", f"{x},0,5")
    idx = np.arange(d.n + 1, d.n + 4)
    d.mesh_part(name, np.array([[x, -1, 5], [x, 1, 5], [x, 0, 6]]), idx, idx[None], idx[None], "tri3", 0.05)
    group = tag(d.bc, "bc", type="rigid", node_set=d.nodeset(np.concatenate([s.nodes[:, :, 0].ravel() for s in parts])))
    tag(group, "rb", mid)
    tag(group, "clamp_shells", 1)
    fixed = tag(d.rigid, "rigid_bc", type="rigid_fixed")
    tag(fixed, "rb", mid)
    for axis in "yzuvw":
        tag(fixed, f"R{axis}_dof", 1)
    force = tag(d.rigid, "rigid_load", type="rigid_force")
    tag(force, "rb", mid)
    tag(force, "dof", "Rx")
    tag(force, "value", -1, lc=d.ramp)


def central_width(c, width):
    """基準格子の辺を二等分する。停止部を含め、各節点は改めて骨に投影する。"""
    k = 2**c.level
    if c.central_grid == "uniform":
        return np.linspace(-width / 2, width / 2, 12 * k + 1)
    if c.central_grid == "cosine":
        return width / 2 * np.sin(np.linspace(-np.pi / 2, np.pi / 2, 12 * k + 1))
    base = width / 2 * np.sin(np.linspace(-np.pi / 2, np.pi / 2, 13))
    return np.interp(np.arange(12 * k + 1) / k, np.arange(13), base)


def extensors(d, *, distal=False):
    c = d.case
    k = 2**c.level
    p, m = bones()
    # Middle phalanx dorsal base, central slip insertion.
    site = footprints(c.shift)["central"]
    insertion = site.x
    x, y = np.meshgrid(
        np.r_[np.linspace(-21, -9, 16 * k, endpoint=False), np.linspace(-9, insertion, 64 * k + 1)],
        central_width(c, site.width),
    )
    # Qian et al., table 1 (PMC5034858). 中央索と側索の厚さの平均値のみを採用。
    # 引張試験の接線係数を基質の E や線維の ksi に直接置換しない。
    hc, hb = (1.2, 1.2) if c.extensor_profile == "qian" else (0.62, 0.50)
    z_tip = central_seat(site, y[:, -1:], c.extensor_profile)
    u = (x + 21) / (21 + insertion)
    z = (6.12 - 0.055 * y**2) * (1 - u) + z_tip * u
    if c.footprint_cells:
        # 既存の停止縁以近を保ち、同じ仮定寸法の付着域を遠位に伸ばす。
        # tail も同じ形にし、延長そのものと支持部の変更を区別する。
        tx, ty = np.meshgrid(insertion + np.linspace(0, site.length, c.footprint_cells + 1)[1:], y[:, -1])
        tz = central_footprint(site, tx, ty, hc)
        x, y, z = np.c_[x, tx], np.c_[y, ty], np.c_[z, tz]
    cs = d.sheet("central", extend(np.stack([x, y, z + hc], -1), c), hc)
    bands = []
    retinacula = []
    for sign, label in [(1, "radial"), (-1, "ulnar")]:
        # Width follows the dorsal-lateral contour, ulnar and radial in anatomical order.
        axial = np.r_[
            np.linspace(-21, 4, 25 * k, endpoint=False),
            np.linspace(4, 10, 12 * k, endpoint=False),
            np.linspace(10, 19, 9 * k + 1),
        ]
        if distal:
            axial = np.r_[axial, np.linspace(19, 22, 6 * k + 1)[1:]]
        x, v = np.meshgrid(axial, np.linspace(-1, 1, 6 * k + 1))
        v = 0.85 * v * (1 + 0.2 * (1 - v**2))
        u = np.clip((x + 21) / 23, 0, 1)
        w = np.clip((x - 5) / 14, 0, 1)
        center_y = 4.1 + 2.4 * u * (2 - u) - 4.0 * (w**1.3) * (2 - w)
        center_z = 5.0 - 1.25 * u + 0.4 * w
        if distal:
            # 両側索を三角靱帯の両縁に沿わせて終止腱の近位縁まで寄せる。
            t = np.maximum(x - 19, 0) / 3
            center_y -= 0.95 * t
            center_z -= 0.10 * t
        phi = np.arctan2(center_y, center_z)
        y = sign * center_y + v * np.cos(phi)
        z = center_z - sign * v * np.sin(phi)
        q = np.stack([x, y, z], -1)
        if hb != 0.5:
            # 骨側の輪郭を基準に横断面の外向きに厚くする。把持端の x は共通。
            q += (hb - 0.5) * np.stack([np.zeros_like(x), sign * np.sin(phi), np.cos(phi)], -1)
        band = d.sheet("band_" + label, extend(q, c), hb)
        bands.append(band)

        # Transverse retinacular ligament, volar margin to the outer edge of each band.
        edge = -1 if sign == 1 else 0
        window = slice(19 * k, 22 * k + 1)
        line = q[edge, window]
        # 結合を外した側だけ切断端を 1.5 mm 後退させ、両面の初期重複を避ける。
        cut = c.variant == "transverse-release" and sign > 0
        t = np.linspace(0, 1, 10 * k + 1)[:, None, None]
        palm = line.copy()
        palm[:, 0] += 0.5
        palm[:, 1] = sign * 5.15
        palm[:, 2] = -4.65
        if cut:
            t = t + (1 - t) * 1.5 / np.linalg.norm(palm - line, axis=-1, keepdims=True)
        r = line + (palm - line) * t
        # 結合部で側索と横支靱帯の接平面を揃える。
        arch = ((line[:, 2] - palm[:, 2]) / np.tan(phi[edge, window]) + sign * (line[:, 1] - palm[:, 1])) / np.pi
        r[..., 1] += sign * arch * np.sin(np.pi * t[..., 0])
        if sign < 0:
            r = r[::-1]
        tr = d.sheet("retinaculum_" + label, r, 0.38, e=0.5, ksi=0.7, transverse=True)
        retinacula.append(tr)
        if c.variant != "transverse-release" or sign < 0:
            d.ties.append(
                (
                    tr.nodes[:, 0 if sign > 0 else -1, :],
                    band.nodes[:, edge, (19 + c.extension) * k : (22 + c.extension) * k + 1],
                )
            )

    # Triangular ligament spans the inner edges distal to the insertion of the central slip.
    window = slice(37 * k, None)
    radial, ulnar = bands
    slope = np.tan(phi[0, window])
    window = slice((37 + c.extension) * k, None)
    a, b = ulnar.reference[-1, -1, window], radial.reference[-1, 0, window]
    t = np.linspace(0, 1, 8 * k + 1)[:, None, None]
    if c.variant == "triangle-release":
        t = t * (1 - 1.5 / np.linalg.norm(b - a, axis=-1, keepdims=True))
    grid = a + t * (b - a)
    grid[..., 2] += (t * (1 - t))[..., 0] * (b[:, 1] - a[:, 1]) * slope
    tr = d.sheet("triangle", grid, 0.38, e=0.5, ksi=1, transverse=True)
    for band, i, j in ((ulnar, 0, -1), (radial, -1, 0)):
        if c.variant == "triangle-release" and band is radial:
            continue
        d.ties.append((tr.nodes[:, i, :], band.nodes[:, j, window]))
    if distal:
        terminal = terminal_tendon(d, ulnar, tr, radial)
        oblique_ligaments(d, radial, ulnar)
    sew(d)
    if c.variant != "central-release":
        rim = -1 - c.footprint_cells
        stop = slice(rim, None) if c.central_mount == "footprint" else rim
        if c.support_layers:
            from .support import add_layer

            d.attachment = add_layer(
                d,
                cs,
                rim,
                c.support_layers,
                c.support_modulus,
                fitted=True,
                subdivisions=c.support_resolution,
                profile=c.support_profile,
                grade=c.support_grade,
                recess=c.support_recess,
                compression=c.support_compression,
                distortion=c.support_distortion,
            )
            d.mount(d.attachment, (slice(None), slice(None)), 1.0, underside=True)
        else:
            d.mount(cs, (slice(None), stop), 1.0, underside=c.central_mount in ("edge", "footprint"))
    if distal:
        d.anchor_distal(terminal)
    else:
        for band in bands:
            d.mount(band, (slice(None), -1), 1.0)
    for ret, edge in zip(retinacula, (-1, 0), strict=True):
        d.mount(ret, (edge, slice(None)), 0.5)
    carriage(d, [cs, *bands])
    p1 = d.bone(p)
    p2 = d.bone(m)
    all_faces = np.vstack([s.surface(True).reshape(-1, 4) for s in d.sheets.values()])
    d.pair("p1_dorsal", (all_faces, not c.layers), (p1, False), mu=c.mu or 0, reverse=c.reverse)
    d.pair("p2_dorsal", (all_faces, not c.layers), (p2, False), mu=c.mu or 0, reverse=c.reverse)


def make_pip(case):
    d = PipDeck(case)
    if case.volar:
        flexors(d)
    else:
        extensors(d)
    return d
