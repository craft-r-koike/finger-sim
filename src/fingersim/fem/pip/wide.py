"""厚みを持つ二関節自由運動モデル。座標、力、時間の単位は mm, N, s。"""

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from functools import cached_property

import numpy as np

from ..model import tag
from .distal import add_dip
from .drive import DriveDeck
from .geometry import bones, dip_origin
from .model import PipCase, PipDeck, carriage, face, sew

SIDES = ((1, "radial"), (-1, "ulnar"))


@dataclass(frozen=True)
class WideCase:
    steps: int = 200
    duration: float = 0.60
    flexor: float = 1.2
    fds: float = 0.125
    extensor: float = 2.85
    hood_e: float = 1.5
    damping: float = 1.31
    dip_damping: float = 0.49
    pip_profile: str = "palmar"
    dip_plate: str = "palmar"
    test: str = "IP-ROM"
    variant: str = "hold"
    sheath: str = "legacy"
    sheath_section: str = "base"
    penetration_penalty: float | None = None
    dynamic = contact = requires_patch = dip = True
    level = preload = 0
    layers = 2
    slip_x = reverse = paired_contact = False

    def __post_init__(self):
        if self.penetration_penalty is not None:
            value = self.penetration_penalty
            if self.sheath != "full" or self.sheath_section != "base":
                raise ValueError("貫入を記録し続ける試験は --sheath full の標準形状で行います")
            if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
                raise ValueError("接触ペナルティには正の有限値を指定してください")
        if self.sheath not in ("legacy", "branch", "full"):
            raise ValueError("腱鞘は legacy、branch または full です")
        if self.sheath_section not in ("base", "rounded", "fine", "flared") or (
            self.sheath != "full" and self.sheath_section != "base"
        ):
            raise ValueError("FDP 断面の比較には --sheath full が必要です")
        if self.pip_profile not in ("original", "geometry", "palmar"):
            raise ValueError("PIP 支持組織は original、geometry または palmar です")
        if self.dip_plate not in ("original", "palmar"):
            raise ValueError("DIP 掌側板は original または palmar です")
        if self.variant not in ("release", "hold", "unloaded", "pulse"):
            raise ValueError("荷重は release、hold、unloaded または pulse です")
        if self.variant == "pulse" and self.sheath != "full":
            raise ValueError("短い屈筋負荷の試験は --sheath full で指定してください")
        if type(self.extensor) not in (int, float) or not math.isfinite(self.extensor) or self.extensor < 0:
            raise ValueError("総指伸筋の荷重は非負の有限値を指定してください")
        if self.test != "IP-ROM" or type(self.steps) is not int or not 10 <= self.steps <= 2000:
            raise ValueError("IP-ROM の解析条件が不正です")
        for name in ("duration", "flexor", "fds", "hood_e", "damping", "dip_damping"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} には有限の正値を指定してください")

    @property
    def key(self):
        params = asdict(self)
        if self.penetration_penalty is None:
            del params["penetration_penalty"]
        if self.sheath_section == "base":
            del params["sheath_section"]
        if self.sheath == "legacy":
            del params["sheath"]
        # 以前の単一 EDC 入力の試行 ID を維持する。
        if self.pip_profile == self.dip_plate == "original":
            del params["pip_profile"], params["dip_plate"]
        data = json.dumps(params, sort_keys=True).encode()
        return "IP-ROM-" + hashlib.sha256(data).hexdigest()[:12]

    @cached_property
    def times(self):
        return np.linspace(0, self.duration, self.steps + 1)

    @cached_property
    def loads(self):
        """近位の3荷重 [N]。FDS は片側、EDC は共通腱全体。"""

        def smooth(t):
            u = np.clip(t, 0.0, 1.0)
            return u * u * (3 - 2 * u)

        t = self.times
        up = smooth(t / 0.059)
        # pulse は全腱鞘での短い屈筋負荷。切替は経過時間だけから決める。
        down = smooth((t - 0.024) / 0.025) if self.variant == "pulse" else smooth((t - 0.133) / 0.062)
        f = up * (1 - down)
        if self.variant == "unloaded":
            return np.zeros((len(t), 3))
        relax = 1 - smooth((t - 0.421) / 0.025) if self.variant == "release" else 1
        return np.column_stack(
            (
                self.flexor * f + (0.08 - 0.05 * down) * up,
                self.fds * f + (0.04 - 0.029 * down) * up,
                self.extensor * up * (0.05 + 0.95 * down * relax),
            )
        )

    @property
    def forces(self):
        return self.loads[:, 2]


def xyz(*args):
    return np.stack(np.broadcast_arrays(*args), axis=-1)


def common_extensor(d, ulnar, central, radial):
    """背側を覆う連続した立体。三つの遠位縁は各索の全厚と節点を共有する。"""
    a = np.linspace(0, np.pi / 2, 9)[1:-1]
    y = 1.45 + 6.9 * np.sin(a)
    z = 3.9 + 2.6 * np.cos(a)
    mid = xyz(-20, y, z)
    half = 0.30 * xyz(0, np.sin(a), np.cos(a))
    edges = []
    for i, sign in ((0, -1), (-1, 1)):
        bridge = mid + sign * half
        edges.append(
            np.concatenate(
                (
                    ulnar.reference[i, :, 0],
                    bridge[::-1] * [1, -1, 1],
                    central.reference[i, :, 0],
                    bridge,
                    radial.reference[i, :, 0],
                )
            )
        )
    t = np.linspace(1, 0, 13)[None, :, None]
    offset = t * np.array([-12.0, 0, 1.25])
    back, top = (edge[:, None] + offset for edge in edges)
    edc = d.sheet("edc", top, 0.60, e=d.drive.hood_e, back=back)
    start = 0
    for part in (ulnar, central, radial):
        stop = start + part.nodes.shape[1]
        d.ties.append((edc.nodes[:, start:stop, -1], part.nodes[:, :, 0]))
        start = stop + len(a)


def dorsal(d):
    """左右の側索は全厚で三角靱帯・終止腱に連続。横支・斜支の遠位縁も縫合する。"""
    x, y = np.meshgrid(np.r_[np.linspace(-20, -11, 10)[:-1], np.linspace(-11, 4.6, 40)], np.linspace(-1.45, 1.45, 7))
    z = 5.49 + 0.7 * (4.6 - x) / 24.6
    top = xyz(x, y, z + 0.62)
    d.sheet("central", top, 0.62, back=top - [0, 0, 0.62])
    bands = []
    for side, label in SIDES:
        x, w = np.meshgrid(np.arange(-20.0, 21.0), np.linspace(-0.9, 0.9, 5))
        t = np.clip((x - 8.0) / 12.0, 0.0, 1.0)
        s = t * t * (3 - 2 * t)
        a = side * (1 - s) * np.pi / 2
        center = xyz(x, side * (8.35 - 6.35 * s) + w * np.cos(a), 3.0 + 1.32 * s - w * np.sin(a))
        normal = 0.30 * xyz(0, np.sin(a), np.cos(a))
        band = d.sheet("band_" + label, center + normal, 0.60, back=center - normal)
        bands.append(band)
        for name, lo, origin, e, ksi in (
            ("retinaculum", -6, (-7.4, 9.4, -4.25), 0.48, 4.0),
            ("orl", 5, (-0.3, 10.55, -3.4), 0.48, 4.0),
        ):
            win = slice(lo + 20, lo + 23)
            edge = -1 if side > 0 else 0
            end = band.reference[:, edge, win]
            ids = band.nodes[:, edge, win]
            u = np.arange(3)
            start = xyz(origin[0] + u * 0.85, side * origin[1], origin[2])
            if lo > 0:
                start[:, 2] -= 0.50 * (u - 1)
            if side < 0:
                start, end, ids = start[::-1], end[:, ::-1], ids[:, ::-1]
            t = np.linspace(0, 1, 6 if lo < 0 else 10)[None, :, None]
            mid = (1 - t) * start[:, None] + t * end[1, :, None]
            mid[..., 1] += side * (0.68 if lo > 0 else 0.75) * np.sin(np.pi * t[..., 0])
            n = (1 - t) * np.array([0, side * 0.19, 0]) + t * (end[-1] - end[0])[:, None] / 2
            strip = d.sheet(name + "_" + label, mid + n, 0.38, e=e, ksi=ksi, back=mid - n)
            d.ties.append((strip.nodes[:, :, -1], ids))
    r, u = bands
    a, b = u.reference[-1, -1, -6:], r.reference[-1, 0, -6:]
    tri = d.sheet(
        "triangle",
        np.linspace(a, b, 9),
        0.6,
        back=np.linspace(u.reference[0, -1, -6:], r.reference[0, 0, -6:], 9),
        transverse=True,
    )
    d.ties.extend([(tri.nodes[:, 0], u.nodes[:, -1, -6:]), (tri.nodes[:, -1], r.nodes[:, 0, -6:])])
    seam = np.concatenate((u.nodes[:, :, -1], tri.nodes[:, 1:-1, -1], r.nodes[:, :, -1]), axis=1)
    edge = np.concatenate((u.reference[-1, :, -1], tri.reference[-1, 1:-1, -1], r.reference[-1, :, -1]))
    t = np.linspace(0, 1, 24)[None, :, None]
    end = xyz(28.8, np.linspace(-2.75, 2.05, len(edge)), 4.04)
    top = (1 - t) * edge[:, None] + t * end[:, None]
    tt = d.sheet("terminal", top, 0.60, back=top - [0, 0, 0.60])
    d.ties.append((tt.nodes[:, :, 0], seam))
    common_extensor(d, u, d.sheets["central"], r)
    sew(d)
    # 分岐面の横・背掌方向は従来の案内を維持。各節点の x は独立に解く。
    for part in (u, d.sheets["central"], r):
        d.fix(part.nodes[:, :, 0], "yz")
    # 荷重は近位の把持部だけに作用し、各分岐までの間に 12 列の変形体がある。
    carriage(d, [d.sheets["edc"]], x=-33)
    for name, s in d.sheets.items():
        if name.startswith("orl_"):
            # 近位縁の厚み方向の列で力を受け、長軸の向きが変わるのを許す。
            # 端面全体を固定すると、深屈曲で第一列の要素角が折り返す。
            d.mount(s, (1, 0), 0)
        elif name.startswith("retinaculum_"):
            d.mount(s, (slice(None), 0), 0)
    # 側方への脱落だけを防ぐ理想案内。長軸 x と背掌方向 z は自由。
    for b in bands:
        d.fix(b.nodes[1, 2, 10:34:2], "y")
    d.anchor_distal(tt)
    d.mount(d.sheets["central"], (slice(None), -1), 1)


def common_fds(d):
    """二つの案内を使う対照試験。共通腱から橈尺側の両束へ全厚を連続させる。"""
    x, y = np.meshgrid(np.linspace(-36, -29, 8), np.linspace(-1.16, 1.16, 5))
    top = xyz(x, y, -9.0)
    parent = d.sheet("fds", top, 0.70, back=top - [0, 0, 0.70])
    for side, label in SIDES:
        x, w = np.meshgrid(np.r_[np.linspace(-29, -19, 11)[:-1], np.linspace(-19, 11.5, 33)], [-0.58, 0, 0.58])
        t = np.clip((x + 29) / 10, 0, 1)
        y = w + side * (0.58 + 2.2 * t * t * (3 - 2 * t))
        z = np.interp(x, [-29, -19, 0, 6, 11.5], [-9.0, -8.04, -6.95, -5.86, -3.62])
        top = xyz(x, y, z)
        edge = slice(2, 5) if side > 0 else slice(0, 3)
        s = d.sheet(
            "fds_" + label, top, 0.70, back=top - [0, 0, 0.70], shared=[(np.s_[:, :, 0], parent.nodes[:, edge, -1])]
        )
        # 保存した対照で把持していた断面を横・背掌方向だけ案内する。
        d.fix(s.nodes[:, :, 10], "yz")
        d.mount(s, (slice(None), -1), 1)


def volar(d):
    """中節骨に停止する FDS の二束の間を FDP が通り、末節骨へ達する。"""
    x, y = np.meshgrid(
        np.r_[np.linspace(-19.0, 2.0, 31)[:-1], np.linspace(2.0, 21.0, 45)[:-1], np.linspace(21.0, 31.2, 16)],
        np.linspace(-1.5, 1.5, 4),
    )
    z = np.interp(x, [-19, 0, 12, 24, 28, 31.2], [-7.1, -6.65, -5.35, -4.45, -4.6, -3.24])
    top = xyz(x, y, z)
    fdp = d.sheet("fdp", top, 0.9, back=top - [0, 0, 0.9])
    d.anchor_distal(fdp)
    if d.drive.sheath == "branch":
        common_fds(d)
    else:
        for side, label in SIDES:
            x, y = np.meshgrid(np.linspace(-19.0, 11.5, 33), side * 2.78 + np.linspace(-0.58, 0.58, 3))
            z = np.interp(x, [-19, 0, 6, 11.5], [-8.04, -6.95, -5.86, -3.62])
            top = xyz(x, y, z)
            fds = d.sheet("fds_" + label, top, 0.70, back=top - [0, 0, 0.70])
            d.mount(fds, (slice(None), -1), 1)
    for name, x0, z0, width in (("a3", -10.15, -8.55, 4.9), ("a4", 16.4, -6.55, 3.85)):
        t, y = np.meshgrid(np.linspace(-1, 1, 13), np.linspace(-width, width, 9))
        z = z0 + 0.15 * (y / width) ** 12 - 0.98 * t * t
        top = xyz(x0 + 2.7 * t, y, z)
        back = top - [0, 0, 0.80]
        # 掌側の近位支持部は末端の角で荷重を受けない円弧状の立体。
        if name == "a3":
            t, y = np.meshgrid(np.linspace(-0.58, 1.35, 20), np.linspace(-width, width, 11))
            top = xyz(x0 + 4.15 * np.sin(t), y, z0 + 4.15 * (np.cos(t) - 1))
            back = top - 0.8 * xyz(np.sin(t), 0, np.cos(t))
        arch = d.sheet(name, top, 0.8, back=back, e=12.0, ksi=150.0, transverse=True)
        d.mount(arch, ([0, -1], slice(None)), int(name == "a4"))


def supports(d, distal):
    """掌側板の近位両翼と遠位端を骨に結合。左右の側副靱帯は独立した体積を持つ。"""
    base = d.dip_axis if distal else np.zeros(3)
    start, end = ("p2", "p3") if distal else ("p1", "p2")
    prefix = "dip_" if distal else ""
    span = 5.55 if distal else 6.85
    depth = 3.17 if distal else 4.06
    t, w = np.meshgrid(np.linspace(0, 1, 7), np.linspace(-1, 1, 13))
    corner = w**12 if distal else w**24
    x = (1 - t) * ((2.35 - 2.55 * corner) if distal else (2.92 - 3.02 * corner)) + t * (4.38 if distal else 4.12)
    # 基節骨頭の両側で掌側板の近位翼を掌側へ移す。中央の自由縁と P2 側は維持。
    revised = not distal and d.drive.pip_profile != "original"
    new_material = revised and d.drive.pip_profile == "palmar"
    wing, plate_e, plate_ksi = (0.78 if distal else 0.47), 0.55, 45.0
    if revised:
        wing = 3.25
        if new_material:
            plate_e, plate_ksi = 1.7, 300.0
    elif distal and d.drive.dip_plate == "palmar":
        # DIP は P2 上の近位翼と線維・基質の物性だけを変更。側副靱帯は維持。
        wing, plate_e, plate_ksi = 2.85, 0.39, 40.0
    z = -depth + (depth - wing) * corner * (1 - t)
    top = xyz(x, span * w, z) + base
    h = 0.30 if distal else 0.4
    plate = d.sheet(
        "dip_plate" if distal else "volar_plate",
        top,
        h,
        back=top - [0, 0, h],
        e=plate_e,
        ksi=plate_ksi,
    )
    d.anchors.setdefault(start, []).append(plate.nodes[:, [0, -1], 0].ravel())
    d.anchors.setdefault(end, []).append(plate.nodes[:, :, -1].ravel())
    for side, label in SIDES:
        if revised:
            # 掌側を通る側副靱帯の線維群を各側 1 本の帯で近似。厚み方向は左右軸。
            # 幅の中心列だけを P1 に結合し、近位端は深屈曲で向きを変えられる。
            x0, h0, x1, h1 = 0.65, 1.85, 5.15, 2.0
            arch, width, thick = -0.1, 0.68, 0.4
            t, w = np.meshgrid(np.linspace(0, 1, 9), np.linspace(-width / 2, width / 2, 3))
            z = -h0 + (h0 - h1) * t + arch * np.sin(np.pi * t) - side * w
            center = 1
            e, ksi = (1.5, 130.0) if new_material else (0.5, 35.0)
            inside = xyz(x0 + (x1 - x0) * t, side * (span + 0.16), z)
        else:
            t, w = np.meshgrid(np.linspace(0, 1, 8), np.linspace(-0.58, 0.58, 5))
            inside = base + xyz(-0.18 + 5.65 * t, side * (span + 0.16), 0.10 - 1.28 * t - side * w)
            center, thick, e, ksi = 2, 0.36, 0.5, 35.0
        strip = d.sheet(prefix + "collateral_" + label, inside + [0, side * thick, 0], thick, e=e, ksi=ksi, back=inside)
        d.anchors[start].append(strip.nodes[:, center, 0].ravel())
        d.anchors[end].append(strip.nodes[:, :, -1].ravel())


class WideDeck(DriveDeck):
    sheet = PipDeck.sheet

    def __init__(self, drive):
        self.drive = drive
        # P2 座標で一定。関節拘束と P3 の剛体中心、姿勢の独立検査で共通。
        self.dip_axis = dip_origin() + [-0.30, 0, -0.50]
        self.rb = {}
        self.triangles = {}
        self.anchors = {}
        self.pairs = {}
        PipDeck.__init__(
            self, PipCase(dynamic=True, solid_layers=drive.layers, ls_check_jacobians=True, penalty=0.30), drive=drive
        )
        dorsal(self)
        self.dorsal_sheets = self.sheets.copy()
        if drive.sheath != "full":
            volar(self)
        supports(self, False)
        supports(self, True)
        for b in bones(distal=True):
            self.bone(b)
        if drive.sheath == "full":
            from .sheath import install_sheath, thread_flexors

            # 空の管を骨・掌側板に取り付けてから、確定した内腔に屈筋腱を通す。
            lumen = install_sheath(self)
            thread_flexors(self, lumen)
        fds_names = ("fds",) if drive.sheath != "legacy" else ("fds_radial", "fds_ulnar")
        for col, names in enumerate((("fdp",), fds_names)):
            self.ramp = self.curve(self.times, drive.loads[:, col])
            for name in names:
                PipDeck.pull(self, self.sheets[name], 2.0 if name == "fds" else 1.0)
        add_dip(self)

        for a, b in (("fdp", "p2"), ("fdp", "p3"), ("terminal", "p3")):
            self.pairs[a + "_" + b] = (a, b)
        self.connect()
        for name, ids in self.anchors.items():
            group = tag(self.bc, "bc", type="rigid", node_set=self.nodeset(np.concatenate(ids)))
            tag(group, "rb", self.rb[name])
        damper = tag(self.rigid, "rigid_connector", type="rigid angular damper")
        tag(damper, "body_a", self.rb["p1"])
        tag(damper, "body_b", self.rb["p2"])
        tag(damper, "c", drive.damping)
        self.case = drive
        tag(self.root.find("Control/solver"), "lstol", 0.9)
        self.root.find("Control/solver/max_refs").text = "36" if drive.sheath == "full" else "17"

    def connect(self):
        def pair(a, b, bottom=True, scale=1.0):
            second = (self.triangles[b], False) if b in self.triangles else face(self.sheets[b], not bottom)
            if b == "p2" and a in ("triangle", "terminal"):
                scale = 3.05
            if a.startswith("band") and b == "p2":
                scale = 2.0
            if a == "central":
                scale = 2.1
            self.pair(a + "_" + b, face(self.sheets[a], bottom), second, penalty_scale=scale)
            self.pairs[a + "_" + b] = (a, b)

        pair("edc", "p1")
        for a in ("central", "band_radial", "band_ulnar", "triangle", "terminal"):
            for b in ("p2",) if a in ("triangle", "terminal") else ("p1", "p2"):
                pair(a, b)
        for a in ("fdp", "fds_radial", "fds_ulnar"):
            if self.drive.sheath != "full":
                pair(a, "a3")
            pair(a, "p1", False)
            pair(a, "volar_plate", False)
            if a != "fdp":
                pair(a, "p2", False)
        if self.drive.sheath == "full":
            from .sheath import connect

            connect(self)
        else:
            pair("fdp", "a4")
            if self.drive.sheath == "branch":
                for a in ("fds", "fds_radial", "fds_ulnar"):
                    pair(a, "fdp", False, 0.5)
        pair("fdp", "dip_plate", False)
        for prefix, parts in (("", ("p1", "p2")), ("dip_", ("p2", "p3"))):
            for b in parts:
                pair("dip_plate" if prefix else "volar_plate", b, False, 5)
                for _, label in SIDES:
                    pair(prefix + "collateral_" + label, b, True, 5)
