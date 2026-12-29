"""右示指の連続した屈筋腱鞘。長さ mm、応力 MPa。角度は初期曲面上の材料軸。

P1 を固定した二関節試験用。A1 近位には中手骨の代わりに切断端で支持した板を使う。
docs/fem/flexor-pulley-plan.md の設計値を右示指の広域屈伸モデルに登録する。
"""

from dataclasses import asdict, dataclass

import numpy as np

from ..model import tag
from .geometry import bones
from .model import face


@dataclass(frozen=True)
class Band:
    name: str
    lo: float
    hi: float
    thickness: float
    angle: float
    width: float = 0.0  # 十字部の線維束に直交する幅
    ends: tuple = ()  # 正中から側壁までの弧長の90%での両端の x


BANDS = (
    Band("a1", -38.7, -31.3, 0.300, 90),
    Band("a2", -27.8, -12.3, 0.360, 90),
    Band("c1", -12.3, -4.5, 0.150, 60, 1.2, (-11.5, -5.3)),
    Band("a3", -1.63, 1.63, 0.141, 90),
    Band("c2", 4.1, 7.4, 0.100, 78, 0.9, (4.7, 6.8)),
    Band("a4", 8.4, 16.9, 0.333, 90),
    Band("c3", 15.6, 20.2, 0.100, -60, 1.0, (16.2, 19.6)),
    Band("a5", 23.0, 25.6, 0.104, 90),
)
MEMBRANE = 0.08
FLEXORS = ("fdp", "fds", "fds_radial", "fds_ulnar")


def smooth(v):
    t = np.clip(v, 0, 1)
    return t * t * (3 - 2 * t)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def xyz(*parts):
    return np.stack(np.broadcast_arrays(*parts), -1)


@dataclass(frozen=True)
class Lumen:
    x: np.ndarray
    roof: np.ndarray
    width: np.ndarray
    floor: np.ndarray
    allowance: np.ndarray

    def path(self, x, y, clearance, thickness):
        """確定した鞘の内面から測った隙間を使って腱の背側面を決める。"""
        inside = (x >= self.x[0]) & (x <= self.x[-1])
        if np.any(clearance <= 0) or np.any(abs(y[inside]) >= np.interp(x[inside], self.x, self.width)):
            raise ValueError("屈筋腱が内腔に収まりません")
        return np.interp(x, self.x, self.roof + self.allowance) + clearance + thickness


def thread_flexors(d, lumen):
    if "sheath" not in d.sheets or any(k in d.sheets for k in FLEXORS) or lumen is not d.lumen:
        raise ValueError("空の腱鞘が必要です")
    # 深指屈筋腱は分岐せず P3 に停止する。近位断面も自由な x 変位を持つ。
    section = d.drive.sheath_section
    if section == "flared":
        section = "rounded"
    width = {
        "base": np.linspace(-1.5, 1.5, 4),
        "rounded": np.array([-1.50, -1.32, -0.95, 0, 0.95, 1.32, 1.50]),
        "fine": np.arange(-5, 6) * 0.30,
    }[section]
    x, y = np.meshgrid(
        np.r_[
            np.linspace(-45, -19, 27)[:-1],
            np.linspace(-19, 2, 31)[:-1],
            np.linspace(2, 21, 45)[:-1],
            np.linspace(21, 31.2, 16),
        ],
        width,
    )
    gap = np.interp(
        x,
        [-38.7, -29, -19, -12.3, -4.5, 0, 6, 10, 12, 17, 23, 25.6],
        [1.0, 1.0, 0.94, 0.81, 0.64, 0.55, 0.32, 0.22, 0.29, 0.225, 0.255, 0.37],
    )
    z = lumen.path(x, y, gap, 0.90)
    tail = x > lumen.x[-1]
    end = lumen.roof[-1] + lumen.allowance[-1]
    z[tail] = np.interp(x[tail], [25.6, 28, 31.2], [end + 1.27, -4.6, -3.24])
    top = xyz(x, y, z)
    back = top - [0, 0, 0.90]
    if section != "base":
        # 丸みは比較用。fine は両面を幅全体で丸めるので純粋な格子収束試験ではない。
        a = (abs(y) / 1.50) ** 3 if section == "fine" else np.maximum(0, (abs(y) - 0.95) / 0.55) ** 2
        back[..., 2] += (0.18 if section == "fine" else 0.19) * a
        top[..., 2] -= 0.08 * a
    # 断面端の薄い部分も含めて貫入限度を決める。節点は実際の上下面から生成する。
    min_h = {"base": 0.90, "rounded": 0.63, "fine": 0.64}[section]
    d.anchor_distal(d.sheet("fdp", top, min_h, back=back))

    # 近位端は単一の FDS。幅を半分ずつ各枝に渡し、分岐面を全厚で共有。
    x, y = np.meshgrid(np.linspace(-45, -29, 17), np.linspace(-1.16, 1.16, 5))
    top = xyz(x, y, lumen.path(x, y, np.full_like(x, 0.20), 0.70))
    parent = d.sheet("fds", top, 0.70, back=top - [0, 0, 0.70])
    for side, label, edge in ((1, "radial", slice(2, 5)), (-1, "ulnar", slice(0, 3))):
        x, v = np.meshgrid(np.r_[np.linspace(-29, -19, 11)[:-1], np.linspace(-19, 11.5, 33)], [-0.58, 0, 0.58])
        y = v + side * (0.58 + 2.2 * smooth((x + 29) / 10))
        gap = np.interp(x, [-29, -19, -12.3, -4.5, 0, 6, 10, 11.5], [0.20, 0.20, 0.29, 0.37, 0.45, 0.66, 1.88, 2.28])
        z = lumen.path(x, y, gap, 0.70)
        z[:, -1] = -3.62
        top = xyz(x, y, z)
        slip = d.sheet(
            "fds_" + label, top, 0.70, back=top - [0, 0, 0.70], shared=[(np.s_[:, :, 0], parent.nodes[:, edge, -1])]
        )
        d.mount(slip, (slice(None), -1), 1)
        # 既存の側索と同様の側方案内。滑走方向と背掌方向は自由。
        d.fds_guides[slip.name] = slip.nodes[1, 1, 10:32:6]
        d.fix(d.fds_guides[slip.name], "y")
    check_fit(d, FLEXORS)


def check_fit(d, inserted):
    """組付けの各段階で表面を双方向に標本検査する。動解析では別途、保存時刻を検査。"""
    from .wide_study import corner_minimum, intersections, surface

    mesh = {k: surface(s.reference) for k, s in d.sheets.items()}
    for b in bones(distal=True):
        mesh[b.name] = b.vertices, b.faces, b.vertices
    for key in inserted:
        corner_minimum(d.sheets[key].reference[None])
    for pair, gap in intersections(mesh):
        if any(name in inserted for name in pair):
            raise ValueError(f"組付け時に {pair} が {gap:.6g} mm 重なっています")


def stations():
    # 帯の始端・終端と、両翼から掌側板へ接続するための列を置く。
    knots = [
        -38.7,
        -33.8,
        -31.3,
        -27.8,
        -23.8,
        -16.3,
        -12.3,
        -8.4,
        -4.5,
        -1.63,
        0,
        1.63,
        4.1,
        5.75,
        7.4,
        8.4,
        11.5,
        15.6,
        16.9,
        17.9,
        20.2,
        23.0,
        24.57,
        25.6,
    ]
    chunks = []
    for a, b in zip(knots[:-1], knots[1:], strict=True):
        size = 0.48 if -12.3 <= a < -4.5 or 4.1 <= a < 17.9 else 0.60 if 17.9 <= a < 23 else 1.15
        chunks.append(np.linspace(a, b, int(np.ceil((b - a) / size)), endpoint=False))
    return np.r_[np.concatenate(chunks), knots[-1]]


def seat(bone, x, outer):
    # 掌側骨稜を左右別々に近似する。側方反転した側も距離は y=0 から測る。
    sample = np.linspace(0, 8, 161)
    points = []
    for sign in (-1, 1):
        b = bone.surface(x[:, None], sign * sample, dorsal=False, allow_missing=True)
        half = np.max(np.isfinite(b) * sample, axis=1)
        y = sign * np.maximum(0.75 * half, outer + 0.30)
        if np.any(abs(y) + 0.25 > half + 1e-9):
            raise ValueError("屈筋腱の外側に付着帯が入りません")
        points.append(xyz(x, y, bone.surface(x, y, dorsal=False) - 0.20))
    return np.array(points)


def sides(d, x):
    a1 = np.flatnonzero(x <= -33.8)
    xx, yy = np.meshgrid(np.r_[-41, x[a1], -33.1, -32.4, -31.7], np.linspace(-4.5, 4.5, 7))
    # 仮支持の端の角だけで腱を受けないよう遠位の縁を骨底に沿わせる。
    top = xyz(xx, yy, -6.10 + 0.62 * np.maximum((xx + 33.8) / 2.1, 0) ** 2)
    pad = d.sheet("mcp_plate", top, 0.4, e=0.55, ksi=45, back=top - [0, 0, 0.4])
    d.mount(pad, (slice(None), [0, -1]), 0)
    tied = []
    edge = np.zeros((2, len(x), 3))
    edge[:, :, 0] = x
    fixed = np.zeros(len(x), bool)

    def attach(idx, plate, columns):
        for j, side in enumerate((0, -1)):
            edge[j, idx] = plate.reference[0, side, columns]
            tied.append(((-1, side, idx), plate.nodes[0, side, columns]))
        fixed[idx] = True

    attach(a1, pad, slice(1, len(a1) + 1))
    # PIP では A3 から C2 までの薄い膜にも縫合を延ばす。固定された端列を除く。
    attach(np.flatnonzero((x >= 0) & (x < 4.1)), d.sheets["volar_plate"], slice(1, 6))
    attach(np.flatnonzero(x >= 24.57), d.sheets["dip_plate"], slice(1, 3))
    anchors = {}
    for bone, mask in (
        (bones()[0], ((x > -33.8) & (x <= -31.3)) | ((x >= -27.8) & (x <= -12.3))),
        (bones()[1], (x >= 8.4) & (x <= 16.9)),
    ):
        loc = x[mask]
        outer = np.interp(loc, [-34, -29, -19, 11.5, 14], [1.5, 1.5, 3.36, 3.36, 1.5])
        edge[:, mask] = seat(bone, loc, outer)
        anchors[bone.name] = np.flatnonzero(mask)
        fixed[mask] = True
    # 帯間の側壁も膜として連続させ、側壁の節点はボーンに固定しない。
    for j in range(2):
        for k in range(3):
            edge[j, :, k] = np.interp(x, x[fixed], edge[j, fixed, k])
    # 掌側板の翼に下から接続。板の内側に回り込む線維の自由縁はその下面より掌側。
    near = (((x >= -3) & (x < 8.4)) | (x >= 20)) & ~fixed
    edge[:, near, 2] = np.minimum(
        edge[:, near, 2],
        np.interp(x[near], [-3, -1, 4.2, 8.4, 20, 23, 26], [-3.0, -4.2, -4.85, -2.8, -2.2, -3.65, -3.8]),
    )
    return edge, anchors, tied


def arch(x, edge, inner, allowance):
    roof = np.interp(
        x,
        [-38.7, -29, -19, -12.3, -4.5, 0, 6, 10, 12, 17, 23, 25.6],
        [-8.8, -8.8, -8.94, -8.65, -8.3, -8.1, -7.22, -6.78, -6.54, -6.10, -5.68, -5.78],
    )
    roof -= allowance
    half = np.interp(x, [-38.7, -29, -19, 11.5, 14, 25.6], [2.25, 2.25, 3.58, 3.58, 1.95, 1.95])
    halves = []
    for sign, end in zip((-1, 1), edge, strict=True):
        rise = end[:, 2] - roof
        span = np.maximum(half + 0.86, abs(end[:, 1]))
        # 上面は平らにして腱の縁を包み、側壁は断面ごとに骨稜または板へ向ける。
        arc = [xyz(x, sign * y, roof) for y in (*inner, half)]
        for t in (0.5, 1):
            a = t * np.pi / 2
            arc.append(
                xyz(x, sign * (half + (span - half) * np.sin(a)), roof + np.minimum(1.1, rise * 0.52) * (1 - np.cos(a)))
            )
        arc.extend([arc[-1] * (1 - t) + end * t for t in (1 / 3, 2 / 3, 1)])
        halves.append(np.array(arc))
    return np.concatenate([halves[0][:0:-1], halves[1]])


def strip(x, u, span, band, deg):
    """束の中央は定角、両翼では指定した長軸位置へ傾けて側壁に力を流す。"""
    center = (band.hi + band.lo) / 2
    end = (band.ends[1] - band.ends[0]) / 2
    slope = 1 / np.tan(np.deg2rad(deg))
    q = np.clip((abs(u) - 2) / np.maximum(0.9 * span - 2, 0.1), 0, 1)
    limit = np.sign(slope) * end
    run = np.sign(u) * np.where(abs(u) <= 2, abs(u) * slope, 2 * slope + (limit - 2 * slope) * q)
    deriv = np.where(abs(u) <= 2, slope, (limit - 2 * slope) / np.maximum(0.9 * span - 2, 0.1))
    dist = abs(x - center - run) / np.sqrt(1 + deriv**2)
    inside = (x >= band.lo) & (x <= band.hi)
    return smooth((0.5 * band.width + 0.30 - dist) / 0.60) * inside, np.rad2deg(np.arctan2(1, deriv))


def field(x, u, span):
    """曲面の長軸、尺→橈の弧長 u の上の線維束。移行部で体積を重ねない。"""
    weights = np.zeros(x.shape + (len(BANDS),))
    angles = np.full(x.shape + (2,), 90.0)
    ratio = np.zeros(x.shape)
    thickness = np.full(x.shape, MEMBRANE)
    for i, band in enumerate(BANDS):
        inside = (x >= band.lo) & (x <= band.hi)
        level = smooth((x - band.lo) / 0.3) * smooth((band.hi - x) / 0.3)
        h = band.thickness
        if band.name == "a2":
            t = smooth((x - band.lo) / 4)
            angles[inside, 0] = 60 + 30 * t[inside]
            angles[inside, 1] = -60 - 30 * t[inside]
            ratio[inside] = 0.5 * (t[inside] < 1)
            h = 0.30 + 0.06 * smooth((x + 23.8) / 7.5)
            level *= 1 - smooth((abs(u) / span - 0.72) / 0.16) * smooth((-26.3 - x) / 0.5)
        if band.width:
            w, a = strip(x, u, span, band, band.angle)
            if band.name == "c1":
                v, b = strip(x, u, span, band, -band.angle)
                angles[inside, 0] = a[inside]
                angles[inside, 1] = b[inside]
                ratio[inside] = (v / np.maximum(w + v, 1e-12))[inside]
                level = np.maximum(w, v)
            elif band.name == "c3":
                c = smooth((x - 15.6) / 1.3)
                fade = smooth((1 - abs(u) / span) / 0.1)
                fraction = c * w * fade
                ratio[inside] = (fraction / np.maximum(1 - c + fraction, 1e-12))[inside]
                angles[inside, 1] = a[inside]
                level = c * w
            else:
                angles[inside, 0] = a[inside]
                level = w
            level *= smooth((1 - abs(u) / span) / 0.1)
        if band.name == "a4":
            level = smooth((x - band.lo) / 0.30) * (1 - smooth((x - 15.6) / 1.3))
        if band.name in ("a1", "a5"):
            level = smooth(((band.hi - x) if band.name == "a1" else (x - band.lo)) / 0.3)
        weights[..., i] = level
        thickness += level * (h - MEMBRANE)
    return weights, angles, ratio, thickness


def arc(grid):
    s = np.linalg.norm(np.diff(grid, axis=0), axis=-1).cumsum(0)
    s = np.vstack([np.zeros_like(s[0]), s])
    s -= s[len(s) // 2].copy()
    return s, np.where(s < 0, -s[0], s[-1])


def install_sheath(d):
    """骨と掌側板の座標だけから、近位の仮支持と連続した空の鞘を組む。"""
    if not {"p1", "p2", "p3"} <= d.bone_ids.keys() or any(k.startswith("fd") for k in d.sheets):
        raise ValueError("骨を組んだ後、屈筋腱を通す前に腱鞘を設置してください")
    x = stations()
    ends, anchors, ties = sides(d, x)
    inner = (0, 0.30, 0.60, 0.9, 1.2, 1.5) if d.drive.sheath_section == "fine" else (0, 0.95, 1.50)
    allowance = np.zeros_like(x)
    if d.drive.sheath_section == "flared":
        # 伸展位で関節前方と A5 の出口にゆとりを作る。屈筋腱の初期走行は維持する。
        from scipy.interpolate import PchipInterpolator

        allowance = PchipInterpolator(
            [-38.7, -31.3, -27.8, -19, -12.3, -8.4, -4.5, 0, 4.1, 8.4, 12, 16.9, 20.2, 23, 25.6],
            [0.35, 0.55, 0.40, 0.18, 0.22, 0.50, 1.8, 3.2, 3.0, 2.0, 0.92, 0.53, 0.88, 1.68, 2.38],
        )(x)
    top = arch(x, ends, inner, allowance)
    u, span = arc(top)
    h = field(np.broadcast_to(x, u.shape), u, span)[3]
    norm = unit(np.cross(np.gradient(top, axis=1), np.gradient(top, axis=0)))
    back = top - h[..., None] * norm
    sh = d.sheet("sheath", top, MEMBRANE, back=back, shared=ties)
    for name, idx in anchors.items():
        d.anchors[name].append(sh.nodes[:, [0, -1]][:, :, idx].ravel())

    def mean(q):
        return (q[:-1, :-1] + q[:-1, 1:] + q[1:, :-1] + q[1:, 1:]) / 4

    weights, angles, ratio, _ = field(mean(np.broadcast_to(x, u.shape)), mean(u), mean(span))
    d.pulley_weights = weights
    d.pulley_angles = angles
    d.pulley_thickness = h
    ds = unit(np.diff((top[:-1] + top[1:]) / 2, axis=1))
    du = np.diff((top[:, :-1] + top[:, 1:]) / 2, axis=0)
    du = unit(du - ds * (du * ds).sum(-1, keepdims=True))
    rad = np.deg2rad(angles[..., None])
    d.pulley_axes = ds[..., None, :] * np.cos(rad) + du[..., None, :] * np.sin(rad)
    strength = weights.sum(-1)
    d.pulley_ksi = 150 * strength[..., None] * np.stack([1 - ratio, ratio], -1)
    d.pulley_e = 0.55 + strength * (12 - 0.55)
    material(d)
    center = len(top) // 2
    roof = top[center, :, 2]
    width = top[center + len(inner), :, 1]
    # 正中の天井から掌側板または骨までの空き。実際の腱が入る前に調べる。
    floor = np.full_like(x, np.inf)
    for b in bones(distal=True):
        floor = np.fmin(floor, b.surface(x, 0, dorsal=False, allow_missing=True))
    for name in ("mcp_plate", "volar_plate", "dip_plate"):
        underside = d.sheets[name].reference[0]
        centerline = underside[len(underside) // 2]
        floor = np.minimum(floor, np.interp(x, centerline[:, 0], centerline[:, 2], left=np.inf, right=np.inf))
    if (
        np.any(np.diff(x) <= 0)
        or np.any(width <= 1.5)
        or np.any(ends[..., 2] <= roof)
        or np.any(~np.isfinite(floor))
        or np.any(floor - roof <= 0.90)
    ):
        raise ValueError("腱鞘の内腔が閉塞しています")
    d.lumen = Lumen(x, roof, width, floor, allowance)
    check_fit(d, ("sheath", "mcp_plate"))
    d.empty_parts = tuple(d.pieces)
    d.fds_guides = {}
    return d.lumen


def registration(d):
    """未変形の取り付けと通過順を記録。側壁の座標と中央部の投影範囲は別の量。"""
    sh = d.sheets["sheath"]
    ids = sh.nodes
    links = {}
    for name in ("p1", "p2", "mcp_plate", "volar_plate", "dip_plate"):
        other = np.concatenate(d.anchors[name]) if name in d.anchors else d.sheets[name].nodes
        where = np.isin(ids, other)
        links[name] = dict(node_ids=ids[where].tolist(), xyz_mm=sh.reference[where].tolist())
    return dict(
        units="mm, N, MPa, degree",
        reference="PIP, +x distal, +y radial, +z dorsal",
        mcp_support="surrogate plate on P1 frame",
        section=d.drive.sheath_section,
        bands=[asdict(band) for band in BANDS],
        attachment=links,
        assembly_order=list(d.pieces),
        before_threading=list(d.empty_parts),
        empty_lumen=dict(
            x_mm=d.lumen.x.tolist(),
            roof_z_mm=d.lumen.roof.tolist(),
            floor_z_mm=d.lumen.floor.tolist(),
            half_width_mm=d.lumen.width.tolist(),
        ),
        fds_y_guides={k: ids.tolist() for k, ids in d.fds_guides.items()},
    )


def material(d):
    """FEBio の各 HEX8 に基質1個、引張線維2方向の係数・初期単位ベクトルを割り当てる。"""
    m = d.mat.find("material[@name='sheath']")
    data = tag(d.root, "MeshData")
    d.root.remove(data)
    d.root.insert(list(d.root).index(d.domains) + 1, data)

    def field(name, values, kind="scalar"):
        name = "sheath_" + name
        f = tag(data, "ElementData", name=name, data_type=kind, elem_set="sheath", format="ITEM")
        values = values.reshape(-1, 3) if kind == "vec3" else values.ravel()
        for i, val in enumerate(np.concatenate([values.round(9)] * d.case.layers), 1):
            tag(f, "elem", val, lid=i)
        return name

    E = m.find("solid/E")
    E.set("type", "map")
    E.text = field("E", d.pulley_e)
    m.remove(m.findall("solid")[1])
    for i in range(2):
        fiber = tag(m, "solid", type="fiber-exp-pow")
        for k, v in dict(alpha=1, beta=3, lam0=1, mu=0).items():
            tag(fiber, k, v)
        tag(fiber, "ksi", field("k" + str(i), d.pulley_ksi[..., i]), type="map")
        tag(fiber, "fiber", field("dir" + str(i), d.pulley_axes[..., i, :], "vec3"), type="map")


def connect(d):
    def pair(a, b, lower=False, scale=1.0):
        second = (d.triangles[b], False) if b in d.triangles else face(d.sheets[b], not lower)
        d.pair(a + "_" + b, face(d.sheets[a], lower), second, penalty_scale=scale)
        if a == "sheath":
            # 補強と膜の境界で自動係数 E/h が急変しない共通ペナルティ [N/mm³]。
            d.contact[-1].find("auto_penalty").text = "0"
            value = d.drive.penetration_penalty
            d.contact[-1].find("penalty").text = "42" if value is None else str(value)
        d.pairs[a + "_" + b] = (a, b)

    for name in FLEXORS:
        pair("sheath", name)
    for name in FLEXORS[1:]:
        pair(name, "fdp", scale=0.5)
    pair("fds", "p1")
    pair("fdp", "mcp_plate", scale=1.2)
    pair("mcp_plate", "p1")
