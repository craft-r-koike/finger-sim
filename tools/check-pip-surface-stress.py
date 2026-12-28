"""接触面圧とそれぞれの組織の表面応力を同じ接触位置で照合する。診断専用。"""

from __future__ import annotations

import argparse
import json
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip import constitutive, edge_contact, pressure, surface_transfer
from fingersim.fem.pip import surface_stress as ss

edge = runpy.run_path(str(Path(__file__).with_name("check-pip-contact-edges.py")))
offset, base = edge["offset"], edge["base"]
paired = base["paired"]["paired"]
TISSUES = {
    "fdp_a3": ("a3",),
    "fds_radial_fdp": ("fds_radial",),
    "fds_ulnar_fdp": ("fds_ulnar",),
    "fds_p2": ("fds_radial", "fds_ulnar"),
}


def trace(d, X, faces, names, model=None):
    cells = []
    axis = []
    material = None
    for name in names:
        start, end, params = constitutive.domain_material(d, name)
        if material is not None and material != params:
            raise ValueError("一つの接触面に異なる材料があります")
        material = params
        if model is not None:
            c, _, _, a, mu, lam, ksi = model.bodies[name]
            E, v, K = params
            base["same"]([mu, lam, ksi], [E / (2 * (1 + v)), E * v / ((1 + v) * (1 - 2 * v)), K], "連成と入力の材料")
        else:
            elements = d.mesh.find(f"Elements[@name='{name}']")
            if elements is None or elements.get("type") != "hex8":
                raise ValueError("HEX8 の軟部組織が必要です")
            c = np.array([e.text.split(",") for e in elements], int) - 1
            a = X[c[:, end]] - X[c[:, start]]
            a /= np.linalg.norm(a, axis=1, keepdims=True)
        cells.append(c)
        axis.append(a)
    return ss.Trace(X, faces, np.concatenate(cells), np.concatenate(axis), material)


def surfaces(d, X, key, a, b, model=None):
    if (key == "fds_p2") != (b.shape[1] == 3):
        raise ValueError("相手面の種類が違います")
    first = trace(d, X, a, TISSUES[key], model)
    other = trace(d, X, b, ("fdp",), model) if key != "fds_p2" else None
    return first, other


def sections(x, a, b, radius, kn, order):
    """主面番号は両方向とも元の側で集計。座標をうつす前の法線で距離を検算する。"""
    two = b.shape[1] == 4
    if kn.shape != (len(a),) or (two and np.ptp(kn)) or not np.all(np.isfinite(kn) & (kn > 0)):
        raise ValueError("両側のペナルティ係数が一致しません")
    for rev in range(1 + int(two)):
        source, target = (b, a) if rev else (a, b)
        points = offset["sections"](x[source], x[target], order, radius, mapping=True)
        stiffness = np.full(len(source), kn[0]) if rev else kn
        for j in range(0, len(points), 16384):
            chunk = points[j : j + 16384]
            t = edge_contact.Contact.project(x, source, target, None, stiffness, chunk)
            left = (t.primary, chunk[:, :2])
            right = (t.target, chunk[:, 6:8])
            w = 0.5 if two else 1.0
            first, second = (right, left) if rev else (left, right)
            yield rev, first, second, t.area * w, t.load * w, t.error


def check_reference(table, original, kind):
    if kind == "coupled":
        base["same"](table, original, "連成の面積・荷重")
    elif kind == "febio":
        # XPLT の面積と荷重は単精度。両投影を再積分した値と照合する。
        if table.shape != original.shape or not np.allclose(table, original, rtol=1e-5, atol=1e-8):
            raise ValueError("FEBio の接触面積・荷重と照合できません")
    else:
        raise ValueError("解析の出力形式が不明です")


class FixedFaces:
    """面番号が同じでも、形状や節点順が異なる主面は同一位置とみなさない。"""

    def __init__(self, ids):
        if len(set(ids)) != len(ids) or any(type(k) is not int or k < 1 for k in ids):
            raise ValueError("1から数える重複のない主面番号が必要です")
        self.ids = np.array(ids, int) - 1
        self.reference = None

    def checked(self, X, faces):
        if np.any(self.ids >= len(faces)):
            raise ValueError("指定した主面番号が大きすぎます")
        selected = X[faces[self.ids]]
        if self.reference is None:
            self.reference = selected.copy()
        elif not np.allclose(self.reference, selected, atol=1e-10, rtol=0):
            raise ValueError("同じ番号の主面の節点順または基準形状に不一致があります")
        return self.ids


def sample(x, pair, maps, order, ref, kind, *, all_faces=False, fixed=(), motion=None):
    a, b, radius, k = pair
    t, u = maps
    sums = np.zeros((len(a), 2))
    if motion is not None and (u is None or motion.delta.shape != x.shape):
        raise ValueError("両側の組織と直前の増分からの変位が必要です")
    size = len(ss.NAMES)
    moment = np.zeros((2, len(a), size + (surface_transfer.SIZE if motion is not None else 0)))

    def summarize(row):
        data = ss.summary(row[:size], u is not None)
        if motion is not None:
            data.update(surface_transfer.summary(row[size:], data))
        return data

    peak = pressure.pressure_interval(*ref.T)
    face = peak["face_id"] - 1 if peak else None
    error = 0.0
    for rev, (i, v), (j, w), area, load, err in sections(x, a, b, radius, k, order):
        np.add.at(sums, i, np.column_stack([area, load]))
        error = max(error, err)
        active = np.ones(len(i), bool) if all_faces else (i == face) | np.isin(i, fixed)
        if not active.any():
            continue
        left = t.at(x, i[active], v[active])
        right = None if u is None else u.at(x, j[active], w[active])
        values = ss.values(area[active], load[active], left, right)
        if motion is not None:
            gap = load[active] / (area[active] * k[i[active]])
            converted = surface_transfer.transfer(
                motion,
                x,
                a[i[active]],
                b[j[active]],
                v[active],
                w[active],
                area[active],
                load[active],
                gap,
                left,
                right,
                rev=rev,
            )
            values = np.hstack((values, converted))
        np.add.at(moment[rev], i[active], values)
    current = pressure.pressure_interval(*sums.T)
    if order == 4:
        check_reference(sums, ref, kind)
        if bool(peak) != bool(current) or (peak and peak["face_id"] != current["face_id"]):
            raise ValueError("接触有無または P95 面が一致しません")
    actual = current["face_id"] if current else None
    if face is None or sums[face, 0] <= 0:
        raise ValueError("指定した姿勢で P95 面の応力を測定できません")
    total = moment.sum(0)
    base["same"](sums[face], total[face, :2], "P95 面の両向きの積分")
    full = t.whole(x, face, order)
    rank = dict(
        face=face + 1,
        solver_face=face + 1,
        solver_p95_MPa=peak["p95_MPa"],
        order=order,
        integrated_face=actual,
        projection_error_mm=error,
    )
    groups = [("rank", total[face])]
    if all_faces:
        base["same"](sums, total[:, :2], "全ての面の両向きの積分")
        groups.append(("all", total.sum(0)))
    for rev, label in enumerate(("outgoing", "incoming")):
        if moment[rev, face, 0] > 0:
            groups.append((label, moment[rev, face]))
    for zone, data in groups:
        whole = full if zone == "rank" else dict.fromkeys(full)
        yield dict(**rank, zone=zone, **summarize(data), **whole)
    for j in fixed:
        base["same"](sums[j], total[j, :2], "同じ主面での積分")
        state = (
            summarize(total[j])
            if total[j, 0] > 0
            else (dict.fromkeys(summarize(total[face])) | dict(active_area_mm2=0.0, normal_N=0.0))
        )
        yield rank | dict(face=int(j) + 1, zone="fixed", **state, **t.whole(x, j, order))


def movement(previous, x, d, i):
    dt = float(d.times[i] - d.times[i - 1]) if i else 1.0
    return surface_transfer.Motion(x - previous, d.case.mu, d.case.regularization * dt)


def jobs_rows(q, poses, all_faces, selected, *, transfer=False):
    m = paired["quad"]["Frozen"](q, allow_paired=True)
    d = m.d
    c = d.case
    if not (
        c.volar and c.paired_contact and c.position_correction and c.section_order == 4 and c.contact_tangent == "full"
    ):
        raise ValueError("掌側の両面積分、完全接線と補正済み変位が必要です")
    paired["check_hash"](m.info, True)
    low = paired["coordinates"](m)
    proof = m.info["files"]["solve.xplt"]
    for key, tag in poses:
        ((_, i),) = m.frames([tag])
        _, a, b, k, r = m.par[key]
        table = m.calc(key, i, 0)[:, :2]
        x = m.x + m.f["displacement", 0][i] + low[i]
        fixed = selected.checked(m.x, a)
        maps = surfaces(d, m.x, key, a, b)
        motion = None
        if transfer:
            previous = m.x + m.f["displacement", 0][i - 1] + low[i - 1] if i else m.x
            motion = movement(previous, x, d, i)
        for order in (4, 8):
            for v in sample(
                x, (a, b, r, k), maps, order, table, "febio", all_faces=all_faces, fixed=fixed, motion=motion
            ):
                yield dict(
                    trial=q.name,
                    sha=proof,
                    source="febio",
                    case=c.key,
                    layers=c.solid_layers,
                    scale=c.penalty,
                    contact=key,
                    pose=tag,
                    index=i,
                    **v,
                )


def coupled_rows(q, src, eps, verified, poses, all_faces, selected, *, transfer=False):
    t = base["Trial"](q, src, eps, verified)
    if t.info["order"] != 4 or not src.deck.case.paired_contact:
        raise ValueError("区間4点の両面積分が必要です")
    for key, tag in poses:
        (i,) = base["poses"](t, [tag])
        t.original(i, key)
        a, b, r, k = t.model.surfaces[key]
        fixed = selected.checked(t.model.X, a)
        maps = surfaces(src.deck, t.model.X, key, a, b, t.model)
        scale = t.info["scale"]
        motion = movement(t.xyz[i - 1] if i else t.model.X, t.xyz[i], src.deck, i) if transfer else None
        for order in (4, 8):
            for v in sample(
                t.xyz[i],
                (a, b, r, k * scale),
                maps,
                order,
                t.area[key][i],
                "coupled",
                all_faces=all_faces,
                fixed=fixed,
                motion=motion,
            ):
                yield dict(
                    trial=q.name,
                    sha=t.proof,
                    source="coupled",
                    case=src.deck.case.key,
                    layers=t.model.grid[TISSUES[key][0]].shape[0] - 1,
                    scale=scale,
                    contact=key,
                    pose=tag,
                    index=i,
                    **v,
                )


def increment_rows(q, source, poses, all_faces, selected, *, transfer=False):
    """前の増分まで親の運動を保ち、指定姿勢だけを解き直した立体を再評価する。"""
    trial = source[0]
    d = trial.deck
    h = json.loads((q / "input.json").read_text())
    if (
        h["cycle"] is not False
        or not d.case.paired_contact
        or h["order"] != 4
        or h["anchor"] != "all"
        or not d.case.position_correction
    ):
        raise ValueError("補正済みの親と、両面積分で4組織を再平衡した単独増分が必要です")
    entries = {}
    for key, pose in poses:
        (j,) = base["api"]["strip"]["locate"](d.case, [pose])
        i = int(d.base_indices[j])
        if i not in h["steps"] or (key, i) in entries:
            raise ValueError("指定姿勢の不足または重複があります")
        entries[key, i] = pose
    rows = []

    def observe(model, parent, i, state, row, contact):
        for key, step in entries:
            if i != step:
                continue
            tag = entries[key, i]
            a, b, r, k = model.surfaces[key]
            fixed = selected.checked(model.X, a)
            maps = surfaces(d, model.X, key, a, b, model)
            for order in (4, 8):
                results = sample(
                    state.x,
                    (a, b, r, k * h["scale"]),
                    maps,
                    order,
                    state.pressure[key][:, :2],
                    "coupled",
                    all_faces=all_faces,
                    fixed=fixed,
                    motion=movement(model.prev, state.x, d, i) if transfer else None,
                )
                for v in results:
                    rows.append(
                        dict(
                            trial=q.name,
                            source="increment",
                            case=d.case.key,
                            layers=model.grid[TISSUES[key][0]].shape[0] - 1,
                            contact=key,
                            pose=tag,
                            index=i,
                            **v,
                        )
                    )

    result = offset["audit"]["inspect"](q, source, observer=observe)
    if not result.trial["accepted"] or result.info != h or sum(r["zone"] == "rank" for r in rows) != 2 * len(poses):
        raise ValueError("単独増分の再検査に不合格または欠落があります")
    settings = offset["audit"]["parameters"](h)
    settings["solver_order"] = settings.pop("order")
    return [dict(**r, sha=result.trial["source"], **settings) for r in rows], result.trial


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trials", type=Path, nargs="+")
    p.add_argument("--parent", type=Path, help="連成立体の元になった試行。省略時は FEBio の試行そのものを読む")
    p.add_argument("--verified", type=Path, help="連成の往復を検査した出力先")
    p.add_argument("--point", nargs=2, action="append", metavar=("CONTACT", "POSE"), required=True)
    p.add_argument("--all-faces", action="store_true", help="元の P95 面に加えて接触面全体の応力も積分する")
    p.add_argument(
        "--fixed-face", nargs="+", type=int, default=[], help="1から数える同一主面の応力を追加する。1 接触のときだけ"
    )
    p.add_argument(
        "--single-step",
        action="store_true",
        help="--parent の直前の状態を使った単独増分の解を検算する。往復の判定には使わない",
    )
    p.add_argument("--transfer", action="store_true", help="両組織の法線、摩擦と投影先の面積の影響を分ける")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    poses = [tuple(r) for r in a.point]
    if (
        a.out.exists()
        or bool(a.parent) != bool(a.verified or a.single_step)
        or (a.single_step and a.verified)
        or (a.transfer and any(key == "fds_p2" for key, _ in poses))
        or len({q.name for q in a.trials}) != len(a.trials)
        or any(key not in TISSUES for key, _ in poses)
        or len(set(poses)) != len(poses)
        or (a.fixed_face and len({key for key, _ in poses}) != 1)
    ):
        p.error(
            "新しい出力先と重複のない試行・接触・姿勢が必要です。連成では親と、往復の検査結果または --single-step を指定してください"
        )
    proof = {"transfer": True} if a.transfer else {}
    if a.parent:
        source = base["pulley"]["reference"](a.parent, coupled=True)
        src, eps, _, _ = source
        proof.update(parent=src.deck.case.key)
        if a.verified:
            verified = offset["cases"](a.verified, src)
            proof.update(verified=worker.digest(a.verified / "loop.json"))
        else:
            proof.update(increments={}, xplt=src.row["xplt_sha256"])
    selected = FixedFaces(a.fixed_face)
    records = []
    for q in a.trials:
        start = len(records)
        if a.single_step:
            data, record = increment_rows(q, source, poses, a.all_faces, selected, transfer=a.transfer)
            proof["increments"][q.name] = record
            records.extend(data)
        elif a.parent:
            records.extend(coupled_rows(q, src, eps, verified, poses, a.all_faces, selected, transfer=a.transfer))
        else:
            records.extend(jobs_rows(q, poses, a.all_faces, selected, transfer=a.transfer))
        print(q.name, len(records) - start, flush=True)
    a.out.mkdir(parents=True)
    path = a.out / "surface.csv"
    offset["audit"]["write"](path, records)
    jobs.save(
        a.out / "diagnostic.json",
        dict(
            diagnostic_only=True,
            **proof,
            samples=poses,
            all_faces=a.all_faces,
            fixed_faces=a.fixed_face,
            fixed_reference_mm=selected.reference.tolist() if a.fixed_face else [],
            trials={r["trial"]: r["sha"] for r in records},
            rows=len(records),
            files={path.name: worker.digest(path)},
        ),
    )


if __name__ == "__main__":
    main()
