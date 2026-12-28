"""接触積分点とは独立した PIP の面・付着・経路検査。"""

from __future__ import annotations

from functools import lru_cache
from itertools import combinations

import numpy as np

from ..contact_metrics import jacobian_minimum
from ..solid import Layer
from . import CONTACT_TANGENTS
from .geometry import bones, central_footprint, central_seat, footprints, rotate


def quads(grid):
    return np.stack([grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]], -1).reshape(-1, 4)


@lru_cache(maxsize=64)
def boundary(shape):
    """厚さ、幅、長さ順の格子を閉じる。外向きの辺を隣り合う面で逆順にする。"""
    n = np.arange(np.prod(shape)).reshape(shape)
    q = np.vstack(
        [
            quads(n[-1]),
            quads(n[0])[:, ::-1],
            quads(n[:, 0, :]),
            quads(n[:, -1, :])[:, ::-1],
            quads(n[:, :, 0])[:, ::-1],
            quads(n[:, :, -1]),
        ]
    )
    used, idx = np.unique(q, return_inverse=True)
    q = idx.reshape(-1, 4)
    centers = np.arange(len(q)) + len(used)
    tri = np.vstack([np.c_[q[:, j], q[:, (j + 1) % 4], centers] for j in range(4)])
    # 面の角と側壁では局所辺番号が変わるため、必ず四辺すべてから重複を除く。
    edges = np.stack((q, np.roll(q, -1, axis=1)), axis=-1).reshape(-1, 2)
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    return used, q, tri, edges


def surface(grid):
    """全節点、各面の双一次中心、全辺の中点で標本化。各四辺形を中心から 4 分割。"""
    used, q, tri, edges = boundary(grid.shape[:-1])
    v = grid.reshape(-1, 3)[used]
    v = np.vstack([v, v[q].mean(axis=1)])
    points = np.vstack([v, 0.5 * (v[edges[:, 0]] + v[edges[:, 1]])])
    return v, tri, points


def ray_membership(point, vertices, faces):
    """独立な交差数検査。辺や頂点を通る方向は捨て、3方向の偶奇が一致した時だけ返す。"""
    p = np.asarray(point, dtype=float)
    tri = np.asarray(vertices, dtype=float)[faces]
    if (
        p.shape != (3,)
        or tri.ndim != 3
        or tri.shape[1:] != (3, 3)
        or not len(tri)
        or not np.isfinite(tri).all()
        or not np.isfinite(p).all()
    ):
        raise ValueError("閉じた三角形面と有限な点が必要です")
    a, b, c = (tri - p).transpose(1, 0, 2)
    u, v = b - a, c - a
    n = np.cross(u, v)
    area = np.linalg.norm(n, axis=1)
    if np.any(area <= 0):
        raise ValueError("交差数を検査する面が退化しています")
    intercept = np.einsum("ij,ij->i", a, n)
    # t d = a + r u + s v。行列式の正負どちらの面も数える。
    counts = []
    for d in (
        (1, 0.371, 0.271),
        (-0.127, 1, -0.719),
        (-0.593, 0.283, 1),
        (0.19, -0.867, -1),
        (1, -0.643, 0.748),
        (-1, 0.34, -0.72),
    ):
        det = n @ d
        parallel = abs(det) <= area * 1e-12
        if np.any(parallel & (abs(intercept) <= area * 1e-10)):
            continue
        use = ~parallel & (np.signbit(det) == np.signbit(intercept))
        t = det[use]
        r = np.cross(v[use], a[use]) @ d / t
        s = np.cross(a[use], u[use]) @ d / t
        edge = np.minimum(np.minimum(r, s), 1 - r - s)
        if (abs(edge) <= 1e-9).any():
            continue
        counts.append(int((edge > 0).sum()))
        if len(counts) == 3:
            break
    if len(counts) != 3 or len({n % 2 for n in counts}) != 1:
        raise ValueError("閉曲面の内外が独立な半直線で確定しません")
    return bool(counts[0] % 2), counts


def signed(points, vertices, faces, *, check_winding=False, corrections=None):
    """閉じた外向きの三角面への距離。負が内部。薄い支持層では巻き数で両符号を検査する。"""
    try:
        import igl
    except ImportError as exc:
        raise ValueError("PIP の表面検査には uv sync --extra fem が必要です") from exc
    if corrections is not None and not check_winding:
        raise ValueError("符号の相違を調べるには巻き数が必要です")
    dist = igl.signed_distance(points, vertices, faces, igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL)[0]
    if not np.isfinite(dist).all():
        raise ValueError("面の符号付き距離が非有限値です")
    # 細長い面の鋭角な縁では、疑似法線が遠くの点を内側と判定することがある。
    # 閉曲面の外接箱の外にある負値は巻き数でも検算し、実距離を保持する。
    ix = np.flatnonzero(dist < 0)
    if ix.size:
        q = points[ix]
        outside = ix[np.any((q < vertices.min(0)) | (q > vertices.max(0)), axis=1)]
        if outside.size:
            winding = igl.winding_number(vertices, faces, points[outside])
            if not np.allclose(winding, 0, atol=1e-7):
                raise ValueError("閉曲面の外接箱の外で巻き数がゼロになりません")
            dist[outside] *= -1
    if check_winding:
        # 支持層の外接箱の内側にも、縁に最も近い外点がある。正負を問わず検算する。
        # 巻き数が定まらない共有面では実距離を残す。1e-9 mm は記録下限 1e-7 mm より小さい。
        possible = ((points >= vertices.min(0)) & (points <= vertices.max(0))).all(axis=1)
        ix = np.flatnonzero(possible & (np.abs(dist) > 1e-9))
        if ix.size:
            w = igl.winding_number(vertices, faces, points[ix])
            interior = np.abs(w - 1) <= 1e-7
            if not np.all(interior | (np.abs(w) <= 1e-7)):
                raise ValueError("閉曲面の巻き数が 0 または 1 に定まりません")
            if corrections is not None:
                for i in np.flatnonzero(interior != (dist[ix] < 0)):
                    j = ix[i]
                    inside, counts = ray_membership(points[j], vertices, faces)
                    if inside != interior[i]:
                        raise ValueError("巻き数と半直線による内外判定に不一致があります")
                    corrections.append(
                        dict(
                            sample=int(j),
                            pseudonormal_mm=float(dist[j]),
                            winding=float(w[i]),
                            crossings=counts,
                            inside=inside,
                        )
                    )
            dist[ix] = np.where(interior, -1, 1) * np.abs(dist[ix])
    return dist


def interfaces(deck):
    """接触を登録した相手だけに微小なペナルティ貫入を許す。縫合部の共有面は距離ゼロ。"""
    if deck.case.volar:
        return {("fdp", "a3"), ("fdp", "fds_radial"), ("fdp", "fds_ulnar"), ("fds_radial", "p2"), ("fds_ulnar", "p2")}
    return {(name, b.name) for name in deck.sheets for b in bones()}


def scan(grids, angle, *, full=False, medial=False, bone_meshes=None, winding=None, step=None, fraction=None):
    """双方の外表面から検査する。骨同士の検査は角度ごとに別途行う。"""
    tissues = {name: surface(g) for name, g in grids.items()}
    if medial:
        # 立体で実際に縫合されているのは内部節点。表裏の平均は曲がった縁からずれる。
        tissues = {
            k: (v, f, (grids[k][len(grids[k]) // 2] if len(grids[k]) > 2 else grids[k].mean(0)).reshape(-1, 3))
            for k, (v, f, _) in tissues.items()
        }
    targets = {
        **tissues,
        **{
            b.name: (rotate(b.vertices, angle) if b.name == "p2" else b.vertices, b.faces, None)
            for b in (bones() if bone_meshes is None else bone_meshes)
        },
    }
    for dest, (v, f, _) in targets.items():
        lo, hi = v.min(0), v.max(0)
        blocks = []
        sources = []
        for name, (_, _, q) in tissues.items():
            if name == dest:
                continue
            if not full:
                q = q[((q >= lo) & (q <= hi)).all(axis=1)]
            if len(q):
                blocks.append(q)
                sources.append(name)
        if not blocks:
            continue
        # 細長い外縁の疑似法線では、内外の符号が反転する点がある。
        # 指定した閉曲面では正負の双方を検査し、不一致時は独立な半直線の
        # 交差数、検査位置、元の符号付き距離を残す。不一致の閾値は変えない。
        points = np.concatenate(blocks)
        proof = [] if winding is not None and dest in winding else None
        dist = signed(points, v, f, check_winding=dest == "interface" or proof is not None, corrections=proof)
        if proof:
            ends = np.cumsum([len(q) for q in blocks])
            for record in proof:
                i = record["sample"]
                source = sources[np.searchsorted(ends, i, side="right")]
                winding[dest].append(
                    dict(
                        **record,
                        source=source,
                        step=step,
                        fraction=fraction,
                        angle_deg=float(angle),
                        xyz_mm=points[i].tolist(),
                    )
                )
        start = 0
        for source, block in zip(sources, blocks, strict=True):
            sub = dist[start : start + len(block)]
            i = np.argmin(sub)
            yield source, dest, float(sub[i]), block[i]
            start += len(block)


@lru_cache(maxsize=512)
def bone_gap(angle):
    return mesh_gap(angle, bones())


def mesh_gap(angle, bone_meshes):
    p, m = bone_meshes
    return float(
        min(
            signed(rotate(m.vertices, angle), p.vertices, p.faces).min(),
            signed(rotate(p.vertices, -angle), m.vertices, m.faces).min(),
        )
    )


def closest_triangles(a, b, upper):
    """三角形間の最近点。頂点と面だけでは拾えない辺どうしの最短距離も含む。"""
    import igl

    # 距離の既知の上限だけ外接箱を広げ、三軸のどれかで離れた組を除く。
    pad = upper + 1e-9
    l1, h1 = a.min(1), a.max(1)
    l2, h2 = b.min(1), b.max(1)
    u = np.flatnonzero(((l1 <= h2.max(0) + pad) & (l2.min(0) <= h1 + pad)).all(1))
    v = np.flatnonzero(((l2 <= h1.max(0) + pad) & (l1.min(0) <= h2 + pad)).all(1))
    active = np.ones((len(u), len(v)), bool)
    for k in range(3):
        active &= (l1[u, None, k] <= h2[v, k] + pad) & (l2[v, k] <= h1[u, None, k] + pad)
    i, j = np.nonzero(active)
    best = np.inf
    match = None
    for m, n in zip(u[i], v[j], strict=True):
        sq, w1, w2 = igl.simplex_simplex_squared_distance(a[m], b[n])
        if not np.isfinite(sq) or sq < 0:
            raise ValueError("三角面間の距離が不正です")
        if sq < best:
            best = sq
            match = int(m), int(n), w1 @ a[m], w2 @ b[n]
    if match is None or np.sqrt(best) > pad:
        raise ValueError("骨の頂点から測った距離の上限と一致しません")
    if abs(np.linalg.norm(match[2] - match[3]) - np.sqrt(best)) > 1e-8:
        raise ValueError("三角面上の最近点が距離と一致しません")
    return float(np.sqrt(best)), match


def bone_clearance():
    """登録した一軸回転に限って、角度標本の間も剛体骨面が離れているか調べる。"""
    p, q = bones()
    fixed = p.vertices[p.faces]
    radius = np.linalg.norm(q.vertices[:, [0, 2]], axis=1).max()
    step = 0.25
    # 最近の標本との差は高々 step/2 度。三角形上の全点の移動はこの弦長以下。
    motion = float(2 * radius * np.sin(np.deg2rad(step / 4)))
    for angle in np.arange(0, 90 + step, step):
        gap = bone_gap(float(angle))
        moving = rotate(q.vertices, angle)[q.faces]
        distance, (i, j, a, b) = closest_triangles(fixed, moving, abs(gap))
        yield dict(
            angle_deg=float(angle),
            vertex_gap_mm=gap,
            triangle_gap_mm=distance,
            rotation_bound_mm=motion,
            lower_bound_mm=distance - motion,
            separated=gap > 0 and distance > motion,
            p1_triangle=i,
            p2_triangle=j,
            **{
                f"{k}_{axis}_mm": float(x)
                for k, pt in (("p1", a), ("p2", b))
                for axis, x in zip("xyz", pt, strict=True)
            },
        )


def validate_assembly(d):
    """生成直後の陰性対照にも使用。骨や腱の欠落、面反転、初期重複を求解前に止める。"""
    volar = d.case.volar
    expected = (
        {"fdp", "fds_radial", "fds_ulnar", "a3"}
        if volar
        else {"central", "band_radial", "band_ulnar", "triangle", "retinaculum_radial", "retinaculum_ulnar"}
    )
    pairs = {"fds_radial_fdp", "fds_ulnar_fdp", "fdp_a3", "fds_p2"} if volar else {"p1_dorsal", "p2_dorsal"}
    if set(d.sheets) != expected or set(d.contacts) != pairs or {p.get("name") for p in d.contact} != pairs:
        raise ValueError("PIP の組織または接触対の欠落")
    surfaces = d.mesh.findall("Surface")
    if len(surfaces) != 2 * len(pairs):
        raise ValueError("接触面の欠落")
    for j, (key, pair) in enumerate(d.contacts.items()):
        if d.contact[j].findtext("fs_closed_bone", "0") != str(int(d.case.closed_bone)):
            raise ValueError(f"{key} の閉曲面の検査設定が不正です")
        if d.contact[j].findtext("two_pass", "0") != str(int(d.case.paired_contact and key != "fds_p2")):
            raise ValueError(f"{key} の接触積分の方向が不正です")
        variant = CONTACT_TANGENTS.index(d.case.contact_tangent)
        if d.contact[j].findtext("fs_variation", "0") != str(variant if key != "fds_p2" else 0):
            raise ValueError(f"{key} の接触接線の設定が不正です")
        for i, (faces, bottom) in enumerate(pair):
            s = surfaces[2 * j + i]
            role = ("primary", "secondary")[i]
            values = faces.reshape(-1, faces.shape[-1])
            if (
                not len(values)
                or s.get("name") != key + "ab"[i]
                or len(s) != len(values)
                or bool(int(d.contact[j].findtext("shell_bottom_" + role))) != bottom
                or any(el.text != ",".join(map(str, ids)) for el, ids in zip(s, values, strict=True))
            ):
                raise ValueError(f"{key} の表裏または接続が不正です")
    if bool(d.case.support_layers) != (d.attachment is not None):
        raise ValueError("中央索付着層の組み立てが不正です")
    if d.attachment is not None:
        from .support import CLEARANCE, overlap_bound, refined_bound

        b = d.attachment
        central = d.sheets["central"]
        bone = bones()[1]
        if not np.array_equal(b.nodes[-1], central.nodes[0, :, -1 - d.case.footprint_cells :]) or not np.array_equal(
            b.nodes[0].ravel(), d.supports[0][0]
        ):
            raise ValueError("中央索と付着層または支持節点が一致しません")
        # 旧入力は既存の 8 分割で検査。新しい支持面は生成時の倍まで細分し同じすき間を検査する。
        n = d.case.support_resolution
        envelope = (
            overlap_bound(b.reference[0], bone.vertices[bone.faces])
            if n == 8
            else refined_bound(b.reference[0], bone.vertices[bone.faces], 2 * n)
        )
        if envelope.max() > -CLEARANCE + 1e-8:
            raise ValueError("付着層と CT の初期すき間が不足しています")
    for name, s in d.deformable.items():
        if not np.isfinite(s.reference).all() or s.h <= 0:
            raise ValueError(f"{name} の厚さ・初期座標が不正です")
        for lower, upper in zip(s.reference[:-1], s.reference[1:], strict=True):
            jacobian_minimum(Layer(upper[None], lower[None]))
        for suffix, sign in (("radial", 1), ("ulnar", -1)):
            if name.endswith(suffix) and np.min(sign * s.reference[..., 1]) <= 0:
                raise ValueError(f"{name} の側が逆です")
    for name, site in footprints(d.case.shift).items():
        if name not in d.sheets:
            continue
        sheet = d.sheets[name]
        count = d.case.footprint_cells if name == "central" else 0
        distal = sheet.reference[-1, :, -1 - count]
        if count:
            strip = sheet.reference[-1, :, -1 - count :]
            x, y, z = np.moveaxis(strip, -1, 0)
            if not np.allclose(x, np.linspace(site.x, site.x + site.length, count + 1)) or not np.allclose(
                z, central_footprint(site, x, y, sheet.h) + sheet.h
            ):
                raise ValueError("中央索の付着面の登録が一致しません")
        expected_z = bones()[1].surface(site.x, distal[:, 1], dorsal=site.dorsal)
        target = expected_z - 0.065
        if site.dorsal:
            target = central_seat(site, distal[:, 1], d.case.extensor_profile) + sheet.h
        if (
            np.max(abs(distal[:, 0] - site.x)) > 1e-8
            or not np.allclose(distal[[0, -1], 1], site.y + np.array([-0.5, 0.5]) * site.width, atol=1e-8)
            or np.max(abs(distal[:, 2] - target)) > 1e-8
        ):
            raise ValueError(f"{name} の停止位置が骨表面の登録と異なります")
    if not volar:
        if len(d.ties) != 4 - int(d.case.variant in ("triangle-release", "transverse-release")):
            raise ValueError("靱帯結合の数が条件と一致しません")
    anchors = 4 if volar else 5 - int(d.case.variant == "central-release")
    expected = anchors if d.case.layers else 2 * anchors - int(d.case.central_mount in ("edge", "footprint"))
    if len(d.supports) != expected:
        raise ValueError("支持部の欠落")
    gaps = {}
    for a, b, dist, point in scan({name: s.reference for name, s in d.deformable.items()}, 0, full=True):
        if dist < -1e-6:
            raise ValueError(f"初期重複 {a} / {b} の {point} で {-dist:.6g} mm")
        gaps[a + "_" + b] = dist
    return gaps


def swept(d, positions, *, bone_meshes=None, winding=None):
    """増分間に中央面が相手の内部を通る事象を探す。補間点は解として出力しない。

    各区間の少なくとも中点を検査し、節点移動が大きければ追加で分割する。
    これは離散標本であり、自己接触や全時刻の連続衝突判定ではない。
    """
    h = min(s.h for s in d.sheets.values())
    samples = 0
    worst = 0.0
    invalid = []
    for i in range(1, len(d.times)):
        motion = max(float(np.linalg.norm(x[i] - x[i - 1], axis=-1).max()) for x in positions.values())
        # 骨・組織の相対運動が大きな飛びとなる場合は、検査上限を超えた事実を記録する。
        split = max(2, int(np.ceil(motion / h)))
        if split > 12:
            invalid.append(dict(step=i, reason="unresolved_displacement", motion_mm=motion))
            continue
        for u in np.arange(1, split) / split:
            angle = (1 - u) * d.angles[i - 1] + u * d.angles[i]
            between = {k: x[i - 1] * (1 - u) + x[i] * u for k, x in positions.items()}
            samples += 1
            proof = dict(winding=winding, step=i, fraction=float(u)) if winding is not None else {}
            for a, b, dist, _ in scan(between, angle, medial=True, bone_meshes=bone_meshes, **proof):
                worst = max(worst, -dist)
                if dist < -1e-5:
                    invalid.append(dict(step=i, fraction=float(u), source=a, target=b, depth_mm=-dist))
    return dict(
        ok=not invalid,
        intermediate_samples=samples,
        max_medial_depth_mm=worst,
        violations=len(invalid),
        examples=invalid[:10],
    )


def penetration(d, positions, *, interrupted=False, bone_meshes=None, winding=None):
    """保存状態の全表面を検査。閾値は薄い組織ごとに決める。"""
    bodies = d.deformable
    names = [*bodies, "p1", "p2"]
    allowed = {frozenset(p) for p in interfaces(d)}
    limits = {}
    for a, b in combinations(names, 2):
        if a not in bodies:
            continue
        h = min(bodies[k].h for k in (a, b) if k in bodies)
        limits[frozenset((a, b))] = min(0.05, 0.05 * h) if frozenset((a, b)) in allowed else 1e-6
    worst, last, first = {}, {}, {}
    maximum = np.zeros(len(d.times))
    fraction = np.zeros(len(d.times))
    for i, angle in enumerate(d.angles):
        grids = {key: x[i] for key, x in positions.items()}
        proof = dict(winding=winding, step=i) if winding is not None else {}
        for a, b, gap, point in scan(grids, angle, bone_meshes=bone_meshes, **proof):
            if gap >= -1e-7:
                continue
            limit = limits[frozenset((a, b))]
            maximum[i] = max(maximum[i], -gap)
            fraction[i] = max(fraction[i], -gap / limit)
            name = a + "_into_" + b
            larger = name not in worst or worst[name]["mm"] < -gap
            if not (larger or interrupted):
                continue
            state = dict(mm=-gap, limit_mm=limit, step=i, angle_deg=float(angle), xyz_mm=point.tolist())
            if larger:
                worst[name] = state
            if interrupted:
                if i == len(d.times) - 1:
                    last[name] = state
                if -gap > limit and name not in first:
                    c = d.case
                    phase = (
                        "preload"
                        if d.times[i] <= c.times[c.preload]
                        else ("extension" if d.times[i] > c.times[c.angles.argmax()] else "flexion")
                    )
                    first[name] = dict(**state, phase=phase, previous_angle_deg=float(d.angles[max(0, i - 1)]))
    rigid_gap = min(
        bone_gap(round(float(t), 6)) if bone_meshes is None else mesh_gap(float(t), bone_meshes)
        for t in np.unique(d.angles)
    )
    result = dict(ok=bool(fraction.max() <= 1 and rigid_gap > 0), pairs=worst, min_bone_gap_mm=rigid_gap)
    if interrupted:
        result.update(last_pairs=last, first_excess=first)
    return result, maximum, fraction


def overlay_clearance(dorsal, volar, angles, radius=0.5):
    """独立に解いた二領域を同じ骨角度で重ね、両方向から外表面間の距離を調べる。

    両領域の規定角度と区間中点を比較。半径より外の対は下限だけを保証し、
    最短距離の候補は節点・面中心・辺中点での標本値に限る。
    """
    if (
        not dorsal
        or not volar
        or radius <= 0
        or len(angles) < 2
        or any(len(x) != len(angles) for x in (*dorsal.values(), *volar.values()))
    ):
        raise ValueError("背側と掌側の重ね合わせの状態列が不正です")
    closest = None
    for i in range(2 * len(angles) - 1):
        j = i // 2
        mid = bool(i % 2)
        a = float((angles[j] + angles[j + 1]) / 2 if mid else angles[j])
        stages = [
            {name: surface((x[j] + x[j + 1]) / 2 if mid else x[j]) for name, x in side.items()}
            for side in (dorsal, volar)
        ]
        for source, target in (stages, stages[::-1]):
            for dest, (v, faces, _) in target.items():
                lo, hi = v.min(0) - radius, v.max(0) + radius
                for name, (_, _, q) in source.items():
                    mask = ((q >= lo) & (q <= hi)).all(axis=1)
                    if not mask.any():
                        continue
                    d = float(signed(q[mask], v, faces, check_winding=dest == "interface").min())
                    if d < radius and (closest is None or d < closest["mm"]):
                        closest = dict(mm=d, source=name, target=dest, angle_deg=a, mid_step=mid, step=j)
    return dict(
        ok=closest is None or closest["mm"] >= -1e-6,
        samples=2 * len(angles) - 1,
        search_radius_mm=radius,
        closest=closest,
    )
