"""単位を N, mm, s, t に固定した試験片。節点・要素 ID は 1 始まり。"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Case:
    test: str
    variant: str
    level: int = 0
    dt: float = 0.001
    steps: int = 100
    vreg: float | None = None  # 動摩擦の正則化速度 [mm/s]。旧条件では未指定。
    pull_n: float = 0.65
    tendon_mu: float = 0.08
    sheath_mu: float = 0.08
    sheath_scale: float = 1.0
    contact_scale: float | None = None
    damping_s: float = 240.0  # F09 試験用の質量比例減衰係数 [1/s]
    max_reforms: int = 100
    cycles: int = 1  # F09。保持と除荷の区間も含め、同じ試験片を連続して駆動する
    max_augmentations: int | None = None
    contact_fields: int = 2
    solid_layers: int = 0  # F09 の独立した HEX8 参照解のみ。通常は Q4EAS。
    sheath_layers: int = 0  # 腱はシェルに保ち、腱鞘だけを立体にする場合。
    pulley_primary: str = "sheath"  # F09 の腱鞘側接触で積分点を置く面。

    def __post_init__(self):
        if self.pulley_primary not in ("sheath", "tendon") or (self.test != "F09" and self.pulley_primary != "sheath"):
            raise ValueError("腱鞘側の接触主面は F09 で sheath または tendon を指定してください")
        if self.contact_scale is None:
            object.__setattr__(self, "contact_scale", 2.0 if self.test == "F09" else 1.0)
        if self.max_augmentations is None:
            object.__setattr__(self, "max_augmentations", 240 if self.test in {"F08", "F09"} else 25)
        if type(self.contact_fields) is not int or self.contact_fields not in (1, 2):
            raise ValueError("invalid contact output version")
        if any(type(n) is not int or n not in (0, 2, 4, 8) for n in (self.solid_layers, self.sheath_layers)):
            raise ValueError("厚さ方向のソリッド分割は 2、4、8 のいずれかです")
        if self.solid_layers and self.sheath_layers:
            raise ValueError("全体と腱鞘だけの立体指定は同時に使えません")
        if (self.solid_layers or self.sheath_layers) and (self.test != "F09" or self.contact_fields < 2):
            raise ValueError("立体参照解は F09 のみで利用できます")
        if (
            self.variant not in {**VARIANTS, **CONTACT_TESTS}.get(self.test, ())
            and (self.test, self.variant) not in PROBES
        ):
            raise ValueError("unknown FEM case")
        levels = (0, 1, 2, 3, 4) if self.test == "F09" else (0, 1, 2)
        if self.level not in levels or type(self.level) is not int:
            raise ValueError("invalid mesh level")
        if not 1e-7 <= self.dt <= 0.1 or type(self.steps) is not int or not 32 <= self.steps <= 2000:
            raise ValueError("invalid time integration settings")
        if self.vreg is not None and (not self.contact or not 0 < self.vreg <= 10):
            raise ValueError("接触の正則化速度には 0 超 10 mm/s 以下を指定してください")
        if not 0 < self.pull_n <= 2 or not 0 <= self.tendon_mu <= 1 or not 0 <= self.sheath_mu <= 1:
            raise ValueError("有限の引張力 (0, 2] N と摩擦係数 [0, 1] が必要です")
        if not 0.1 <= self.sheath_scale <= 10:
            raise ValueError("sheath_scale must be in [0.1, 10]")
        if not 0 < self.contact_scale <= 100:
            raise ValueError("contact_scale must be in (0, 100]")
        if not 0 <= self.damping_s <= 2000:
            raise ValueError("damping must be in [0, 2000] /s")
        if type(self.max_reforms) is not int or not 1 <= self.max_reforms <= 200:
            raise ValueError("invalid stiffness reformation limit")
        if type(self.max_augmentations) is not int or not 1 <= self.max_augmentations <= 2000:
            raise ValueError("invalid contact augmentation limit")
        if not self.contact and self.max_augmentations != 25:
            raise ValueError("接触を含まない試験です")
        if type(self.cycles) is not int or not 1 <= self.cycles <= 8 or self.cycles * self.steps > 4000:
            raise ValueError("1〜8 周期、合計 4000 増分以内で指定してください")
        if self.test != "F09" and self.cycles != 1:
            raise ValueError("複数周期の引張は F09 専用です")
        if self.test != "F09" and (
            self.pull_n,
            self.tendon_mu,
            self.sheath_mu,
            self.contact_scale,
            self.damping_s,
            self.sheath_scale,
        ) != (0.65, 0.08, 0.08, 1.0, 240.0, 1.0):
            raise ValueError("腱と腱鞘の物性・荷重は F09 専用です")

    @property
    def key(self):
        suffix = f"-hex{self.solid_layers}" if self.solid_layers else ""
        if self.sheath_layers:
            suffix = f"-sheath-hex{self.sheath_layers}"
        if self.pulley_primary == "tendon":
            suffix += "-tendon"
        return f"{self.test}-{self.variant}-{self.level}{suffix}"

    @property
    def representation(self):
        if self.solid_layers:
            return "solid"
        return "mixed" if self.sheath_layers else "shell"

    @property
    def shape(self):
        if self.test == "F09":
            k = (3, 4, 6, 8, 10)[self.level]
            return 6 * k, k
        return 10 * 2**self.level, 2 * 2**self.level

    @property
    def layers(self):
        return 2 * 2**self.level if self.variant.startswith("solid") else self.solid_layers

    @property
    def thickness(self):
        if self.test == "F02" and self.variant == "double":
            return 1.0
        if self.test == "F04" and self.variant.endswith("thick"):
            return 0.7
        return 0.5

    @property
    def dynamic(self):
        return self.test in CONTACT_TESTS or self.test == "speed" or (self.test == "F03" and self.variant != "static")

    @property
    def times(self):
        if self.test == "F03":
            return np.arange(41) * 0.0001
        if self.test == "speed" or self.test in CONTACT_TESTS:
            return np.arange(self.steps * self.cycles + 1) * self.dt
        n = {"F01": 4 if self.variant == "raw-extension" else 8, "F02": 8, "F04": 60, "F05": 48, "F06": 10}[self.test]
        return np.linspace(0, 1, n + 1)

    @property
    def density(self):
        return 2e-9 if self.test == "F03" and self.variant == "double" else 1e-9

    @property
    def contact(self):
        return self.test in CONTACT_TESTS or self.test in {"F04", "F05", "F06", "speed"}

    @property
    def requires_patch(self):
        return self.test in CONTACT_TESTS or self.vreg is not None

    @property
    def regularization(self):
        if self.vreg is not None:
            return self.vreg
        return 0.12 if self.test == "F09" else 0.05


CONTACT_TESTS = {
    "F07": ["squeeze", "offset"],
    "F08": ["opposed", "free"],
    "F09": ["pull", "unloaded", "no-pair", "no-sheath", "frictionless"],
}


VARIANTS = {
    "F01": [
        f"{kind}-{load}"
        for kind in ("shell", "solid")
        for load in ("compression", "unloaded", "extension", "transverse", "matrix")
    ],
    "F02": ["single", "double"],
    "F03": ["standard", "double", "static"],
    "F04": ["top", "top-thick", "bottom", "bottom-thick"],
    "F05": ["plate-free", "plate-friction", "pair-free", "pair-friction"],
    "F06": ["solid", "shell"],
    "speed": ["press", "glide", "reverse", "sliding"],
}

# 既定の運用範囲を外れる設定の対照試験。同じ合格基準を適用して不合格をそのまま返す。
PROBES = [("F01", "raw-extension"), ("F04", "native-bottom")]


def tag(parent, name, value=None, /, **attrs):
    child = ET.SubElement(parent, name, **{k: str(v) for k, v in attrs.items()})
    if value is not None:
        if isinstance(value, (tuple, list, np.ndarray)):
            value = ",".join(map(str, value))
        child.text = str(value)
    return child


def grid(nx, ny, nz, length, width, z0, z1):
    """殻は上面を定義。立体は z 昇順の HEX8。"""
    nodes = np.array(
        [
            (x, y, z)
            for z in np.linspace(z0, z1, nz + 1)
            for y in np.linspace(-width / 2, width / 2, ny + 1)
            for x in np.linspace(10 - length / 2, 10 + length / 2, nx + 1)
        ]
    )
    ids = np.arange(1, len(nodes) + 1).reshape(nz + 1, ny + 1, nx + 1)
    faces = np.stack([ids[:, :-1, :-1], ids[:, :-1, 1:], ids[:, 1:, 1:], ids[:, 1:, :-1]], axis=-1)
    elements = np.concatenate([faces[:-1], faces[1:]], axis=-1) if nz else faces
    return nodes, ids, elements.reshape(-1, 8 if nz else 4), faces.reshape(nz + 1, -1, 4)


class Deck:
    def __init__(self, case: Case):
        self.case = case
        self.root = root = ET.Element("febio_spec", version="4.0")
        tag(root, "Module", type="solid")
        ctl = tag(root, "Control")
        tag(ctl, "analysis", "DYNAMIC" if case.dynamic else "STATIC")
        tag(ctl, "time_steps", len(case.times) - 1)
        tag(ctl, "step_size", case.times[1])
        solver = tag(ctl, "solver", type="solid")
        tag(solver, "dtol", 1e-6)
        tag(solver, "etol", 1e-7)
        tag(solver, "max_refs", 30)
        if case.dynamic:
            tag(solver, "rhoi", 0)
        if case.contact:
            tag(solver, "symmetric_stiffness", 0)
            tag(solver, "qn_method", type="Broyden")
        self.mat = tag(root, "Material")
        self.mesh = tag(root, "Mesh")
        self.domains = tag(root, "MeshDomains")
        self.bc = tag(root, "Boundary")
        self.loads = tag(root, "Loads")
        self.contact = tag(root, "Contact")
        self.curves = tag(root, "LoadData")
        self.output = tag(root, "Output")
        self.n = self.ne = 0
        self.groups = {}
        self.surface_pairs = []
        self.pieces = {}
        self.ramp = None

    def linear(self):
        if self.ramp is None:
            self.ramp = self.curve([0.0, self.case.times[-1]], [0.0, 1.0])
        return self.ramp

    def curve(self, times, values):
        idx = len(self.curves) + 1
        line = tag(self.curves, "load_controller", type="loadcurve", id=idx)
        tag(line, "interpolate", "LINEAR")
        points = tag(line, "points")
        for t, v in zip(times, values, strict=True):
            tag(points, "pt", (t, v))
        return idx

    def part(
        self,
        name,
        dims,
        layers,
        length,
        width,
        z,
        h,
        *,
        fiber=False,
        nu=0.0,
        reverse=False,
        height=None,
        modulus=1,
        fiber_axis="1,0,0",
        ksi=2,
        beta=2,
    ):
        idx = len(self.mat) + 1
        mat = tag(self.mat, "material", id=idx, name=name, type="solid mixture" if fiber else "neo-Hookean")
        tag(mat, "density", self.case.density)
        matrix = tag(mat, "solid", type="neo-Hookean") if fiber else mat
        tag(matrix, "E", modulus)
        tag(matrix, "v", nu)
        if fiber:
            f = tag(mat, "solid", type="fiber-exp-pow")
            for k, v in dict(alpha=1, beta=beta, ksi=ksi, lam0=1, mu=0).items():
                tag(f, k, v)
            axis = "0,1,0" if self.case.variant.endswith("transverse") else fiber_axis
            tag(f, "fiber", axis, type="vector")
        xyz, ids, elems, faces = grid(*dims, layers, length, width, z - h if layers else z, z)
        if height is not None:
            xyz[:, 2] += height(xyz[:, 0], xyz[:, 1])
        if self.case.test == "F09" and layers:
            from .solid import extrude

            xyz = extrude(xyz[ids[-1] - 1], h, layers).reshape(-1, 3)
        if reverse:
            # 片面接触のシェルは作用面を上面にして節点と厚み方向を一緒に反転。
            xyz[:, 2] -= h
            elems, faces = elems[:, ::-1], faces[:, :, ::-1]
        nodes = tag(self.mesh, "Nodes", name=name)
        for i, x in enumerate(xyz, self.n + 1):
            tag(nodes, "node", x, id=i)
        group = tag(self.mesh, "Elements", type="hex8" if layers else "q4eas", name=name)
        for i, e in enumerate(elems, self.ne + 1):
            tag(group, "elem", e + self.n, id=i)
        if layers:
            tag(self.domains, "SolidDomain", name=name, mat=name)
        else:
            d = tag(self.domains, "ShellDomain", name=name, mat=name)
            tag(d, "shell_thickness", h)
        self.pieces[name] = (xyz, ids + self.n, faces + self.n)
        self.n += len(xyz)
        self.ne += len(elems)
        return self.pieces[name]

    def nodeset(self, ids):
        key = tuple(np.asarray(ids).ravel().tolist())
        if key not in self.groups:
            label = f"set{len(self.groups) + 1}"
            tag(self.mesh, "NodeSet", key, name=label)
            self.groups[key] = label
        return self.groups[key]

    def fix(self, ids, axes, faces=(False,)):
        for bottom in faces:
            bc = tag(
                self.bc,
                "bc",
                type="zero shell displacement" if bottom else "zero displacement",
                node_set=self.nodeset(ids),
            )
            for axis in axes:
                tag(bc, ("s" if bottom else "") + axis + "_dof", 1)

    def move(self, ids, axis, scale, faces=(False,), lc=None):
        for bottom in faces:
            bc = tag(
                self.bc,
                "bc",
                type="prescribed shell displacement" if bottom else "prescribed displacement",
                node_set=self.nodeset(ids),
            )
            tag(bc, "dof", ("s" if bottom else "") + axis)
            tag(bc, "value", scale, lc=lc or self.linear())

    def force(self, ids, force, bottom):
        f = tag(self.loads, "nodal_load", node_set=self.nodeset(ids), type="nodal_force")
        tag(f, "value", (force, 0, 0), lc=self.linear())
        tag(f, "shell_bottom", int(bottom))

    def interface(
        self,
        key,
        first,
        second,
        *,
        bottom,
        second_bottom=False,
        friction=0.0,
        penalty=10,
        tolerance=0.0005,
        gaptol=0.00001,
        radius=0.4,
        search_tol=None,
    ):
        for name, faces in ((key + "a", first), (key + "b", second)):
            surf = tag(self.mesh, "Surface", name=name)
            for i, face in enumerate(faces, 1):
                tag(surf, "tri3" if len(face) == 3 else "quad4", face, id=i)
        self.surface_pairs.append(key)
        c = tag(self.contact, "contact", type="sliding-elastic", name=key, surface_pair=key)
        for k, v in dict(
            laugon=1,
            tolerance=tolerance,
            gaptol=gaptol,
            auto_penalty=1,
            penalty=penalty,
            maxaug=self.case.max_augmentations,
            symmetric_stiffness=0,
            fric_coeff=friction,
            search_radius=radius,
            shell_bottom_primary=int(bottom),
            shell_bottom_secondary=int(second_bottom),
        ).items():
            tag(c, k, v)
        if self.case.requires_patch:
            tag(c, "fs_vreg", self.case.regularization)
        if search_tol is not None:
            tag(c, "search_tol", search_tol)

    def xml(self):
        if self.output.find("plotfile") is not None:
            return ET.tostring(self.root, encoding="utf-8", xml_declaration=True)
        for key in self.surface_pairs:
            pair = tag(self.mesh, "SurfacePair", name=key)
            tag(pair, "primary", key + "a")
            tag(pair, "secondary", key + "b")
        plot = tag(self.output, "plotfile", type="febio")
        fields = ["displacement", "reaction forces", "stress", "Lagrange strain"]
        if self.case.layers == 0:
            fields += [
                "shell displacement",
                "shell top stress",
                "shell bottom stress",
                "shell top strain",
                "shell bottom strain",
            ]
        if self.case.contact:
            fields += ["contact pressure", "contact gap", "contact force", "contact traction"]
        if self.case.test in CONTACT_TESTS:
            fields += [
                "nodal shell director",
                "fs shell reactions",
                "fs normal load",
                "fs shear load",
                "fs shear vector",
                "fs friction loss",
                "fs peak overlap",
                "fs contact area",
                "element strain energy",
                "element kinetic energy",
                "fs eas energy",
                "fs front contact",
                "fs back contact",
            ]
            if self.case.contact_fields >= 2:
                fields += ["fs normal slip", "fs normal slip x", "fs peak pressure"]
            if self.case.solid_layers:
                fields = [
                    var
                    for var in fields
                    if var not in {"nodal shell director", "fs shell reactions", "fs eas energy", "fs back contact"}
                ]
        for field in fields:
            tag(plot, "var", type=field)
        tag(plot, "compression", 0)
        for el in (self.contact, self.loads):
            if not len(el):
                self.root.remove(el)
        ET.indent(self.root)
        return ET.tostring(self.root, encoding="utf-8", xml_declaration=True)


def make_deck(case: Case) -> Deck:
    if case.test == "IP-ROM":
        from .pip.wide import WideDeck

        return WideDeck(case)
    if case.test == "PIP-free":
        from .pip.drive import DriveDeck

        return DriveDeck(case)
    if case.test == "P01":
        from .pip.model import make_pip

        return make_pip(case)
    d = Deck(case)
    if case.test in CONTACT_TESTS:
        from .contact import build_experiment

        build_experiment(d)
        return d
    h = case.thickness
    fiber = case.test in {"F01", "F03"} and not case.variant.endswith("matrix")
    shell = not case.layers
    sides = (False, True) if shell else (False,)
    _, ids, faces = d.part(
        "strip",
        case.shape,
        case.layers,
        20.0,
        4.0,
        h / 2,
        h,
        fiber=fiber,
        nu=0.3 if case.test in {"F01", "F03", "F06"} else 0.0,
        reverse=case.variant.startswith("bottom"),
    )
    if case.test == "F01":
        d.fix(ids, "yz", sides)
        d.fix(ids[:, :, 0], "x", sides)
        value = {"compression": -1.0, "unloaded": 0.0}.get(case.variant.split("-")[-1], 1.0)
        # q4eas は変位指定直後の出力応力が収束位置とずれる。各保存点に保持増分を設ける。
        steps = case.times if case.variant == "raw-extension" else np.ceil(np.arange(9) / 2) / 4
        d.move(ids[:, :, -1], "x", value, sides, lc=d.curve(case.times, steps))
    elif case.test == "F02":
        d.fix(ids[:, :, 0], "xyz", sides)
        edge = ids[0, :, -1]
        moment = (h / 0.5) ** 3 / 24000
        for bottom, sign in ((False, 1), (True, -1)):
            load = sign * moment / h / (len(edge) - 1)
            d.force(edge[1:-1], load, bottom)
            d.force(edge[[0, -1]], load / 2, bottom)
    elif case.test == "F03":
        d.fix(ids, "yz", sides)
        d.move(ids, "x", 1.0, sides, lc=d.curve(case.times, 5000 * case.times**2))
    else:
        plates(d, ids, faces, sides)
    return d


def plates(d, ids, faces, sides):
    """平板は全節点に同じ並進を与えて剛に保つ。接触する短冊側は z に変形できる。"""
    case = d.case
    h = case.thickness
    native = case.variant == "native-bottom"
    lower = native or case.variant.startswith("bottom")
    pair = case.variant.startswith("pair")
    slide = case.test in {"F05", "speed"} and case.variant != "press"
    if case.test == "F06":
        # 両側から対称に圧縮。幅・長さ方向の中心面だけを拘束する。
        d.fix(ids[:, :, ids.shape[2] // 2], "x", sides)
        d.fix(ids[:, ids.shape[1] // 2, :], "y", sides)
        if case.layers:
            d.fix(ids[case.layers // 2], "z")
        else:
            # 平行板間の圧縮。下側は滑り可能な平面支持に置き換え、上側から全変位を与える。
            d.fix(ids, "z", (True,))
        directions = [1, -1] if case.layers else [1]
    else:
        d.fix(ids, "y" if slide and not pair else "xy", sides)
        d.fix(ids, "z", (not native,))
        directions = [-1 if lower else 1]
    for sign in directions:
        label = "upper" if sign == 1 else "lower"
        if case.test == "F04":
            start = 0.35
            distance = 0.15
            lc = d.curve([0, 0.5, 1], [0, 1, 0])
        elif case.test == "F06":
            start = h / 2
            distance = h * (0.05 if case.layers else 0.1)
            lc = d.linear()
        else:
            start = h / 2
            # ν=0, 断面積 80 mm²。圧力 1/80 MPa の一様圧縮を変位で与える。
            p = 1 / 80
            distance = h * (1 + p - math.sqrt(1 + p * p))
            if case.variant == "press":
                lc = d.curve(case.times, np.sin(np.pi * case.times / case.times[-1]) ** 2)
            else:
                lc = d.curve([0, case.times[-1] / 4, case.times[-1]], [0, 1, 1])
        plate_h = h if pair else 1.0
        z = start + plate_h if sign == 1 else -start
        _, pids, pf = d.part(label, (case.shape if pair else (1, 1)), 0 if pair else 1, 24, 6, z, plate_h, reverse=pair)
        plate_sides = (False, True) if pair else (False,)
        d.fix(pids, "y" if pair else "xy", plate_sides)
        d.move(pids, "z", -sign * distance, plate_sides, lc=lc)
        if slide:
            t = case.times
            if case.test == "speed" and case.variant == "glide":
                pos = 0.6 * np.maximum(t / t[-1] - 0.25, 0.0) / 0.75
            elif case.test == "speed" and case.variant == "sliding":
                pos = 0.3 * (1 - np.cos(np.maximum(t - t[-1] / 4, 0) * 2 * np.pi / (0.75 * t[-1])))
            else:
                pos = np.interp(t / t[-1], [0, 0.25, 0.625, 1], [0, 0, 0.6, 0])
            # 先に押し付けながら 0.08 mm ならし、往路/復路の 0.6 mm を評価する。
            pos += 0.08 * np.minimum(1.0, 4 * t / t[-1])
            d.move(pids if pair else ids, "x", 1.0 if pair else -1.0, (True,), lc=d.curve(t, pos))
        primary = faces[0][:, ::-1] if sign < 0 and case.layers else faces[-1]
        secondary = pf[0][:, ::-1] if sign == 1 and not pair else pf[-1]
        d.interface(
            label,
            primary,
            secondary,
            bottom=native,
            friction=0.1 if case.variant.endswith("friction") or (case.test == "speed" and slide) else 0.0,
        )
