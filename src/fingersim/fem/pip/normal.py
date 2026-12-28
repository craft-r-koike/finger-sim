"""PIP の主面から見た連続な貫入深さ。変形後の面そのものを検査する。

再検証の軟部組織を主面とする接触が対象。時刻間、指定面外、探索半径外、丸め前の節点については
保証しない。ソルバの積分点と従来の幾何検査も引き続き独立して検査する。
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from ctypes import CDLL, c_double, c_int, c_void_p
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import REFINEMENT_SUITES
from .metrics import overlap_limit
from .surfaces import boundary

ACCURACY_MM = 0.00005


def enabled(job, case):
    """新しい試験群では旧入力も同じ面内検査に通す。旧バッチの判定記録は保つ。"""
    if (
        case.contact_points != 4
        or case.closed_bone
        or case.section_order
        or case.tensor_penalty
        or case.nominal_penalty
        or case.volar_grid != "native"
        or case.central_shell != "eas"
        or case.central_mount != "clamp"
        or case.mount_substeps != 1
    ):
        return True
    if (
        case.fdp_width_factor != 1
        or case.fdp_length_factor != 1
        or case.a3_refinement != 1
        or case.fdp_section != "mesh"
        or case.fds_edges != "base"
        or case.fds_edge_factor != 1
    ):
        return True
    if (job.parent / "pip-groups.json").is_file():
        return True
    manifest = job.parent / "pip-input.json"
    return manifest.is_file() and json.loads(manifest.read_text(encoding="utf-8"))["suite"] in REFINEMENT_SUITES


@lru_cache
def kernel():
    """FEBio のライブラリをリンクせずに双一次面との交点を求める。"""
    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder) / "pip-integrate.so"
        src = Path(__file__).with_name("pip-reintegrate.cpp")
        try:
            subprocess.run(
                [os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-shared", "-fPIC", str(src), "-o", str(target)],
                check=True,
            )
        except (FileNotFoundError, subprocess.CalledProcessError) as exc:
            raise RuntimeError(
                "PIP の面内貫入検査には C++17 のコンパイラが必要です。CXX に実行ファイルを指定できます。"
            ) from exc
        backend = CDLL(str(target))
    p = np.ctypeslib.ndpointer("float64", flags="C_CONTIGUOUS")
    backend.integrate.argtypes = [c_int, p, c_int, p, c_int, c_int, p, c_double, c_double, p, c_void_p]
    backend.integrate.restype = None
    backend.check_gap.argtypes = [c_int, p, c_int, p, c_int, c_double, c_double, c_double, c_int, p]
    backend.check_gap.restype = None
    backend.check_witness.argtypes = [c_int, p, c_int, p, p, p]
    backend.check_witness.restype = None
    return backend


def bound_gap(primary, secondary, limit, radius=1.2, accuracy=ACCURACY_MM, depth=52):
    """主面法線方向の貫入を標本点の値と凸包による上限で挟む。閾値は丸めない。"""
    a, b = (np.ascontiguousarray(p, np.float64) for p in (primary, secondary))
    if (
        a.shape[1:] != (4, 3)
        or b.shape[1:] not in ((3, 3), (4, 3))
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("主面 quad4、相手面 quad4 または tri3 の有限な座標が必要です")
    if not (0 < accuracy < limit < radius < np.inf and 0 <= depth <= 64):
        raise ValueError("正の幅、許容値、探索半径をこの順に指定してください")
    result = np.zeros(9)
    kernel().check_gap(len(a), a, len(b), b, b.shape[1], accuracy, limit, radius, depth, result)
    lo, hi, face, other, u, v, pairs, boxes, unresolved = result.tolist()
    if not np.isfinite(result).all() or not (0 <= lo <= hi <= radius):
        raise ValueError("貫入深さの上下限が不正です")
    point = [None] * 3
    if face:
        p, q, r, s = a[int(face) - 1]
        point = ((1 - v) * ((1 - u) * p + u * q) + v * ((1 - u) * s + u * r)).tolist()
    return dict(
        state="exceeded" if lo > limit else "unresolved" if unresolved or hi > limit else "within",
        lower_mm=lo,
        upper_mm=hi,
        limit_mm=limit,
        accuracy_mm=accuracy,
        face_id=int(face) or None,
        target_id=int(other) or None,
        u=u if face else None,
        v=v if face else None,
        x_mm=point[0],
        y_mm=point[1],
        z_mm=point[2],
        candidates=int(pairs),
        boxes=int(boxes),
        unresolved=int(unresolved),
    )


def reference_faces(d):
    """底面指定のシェルは上面と節点番号が同じ。表裏ごとに参照座標を保持する。"""
    top = np.full((d.n, 3), np.nan)
    back = np.full_like(top, np.nan)
    for s in d.sheets.values():
        top[s.nodes - 1] = s.reference[-len(s.nodes) :]
        if not s.solid:
            back[s.nodes[0] - 1] = s.reference[0]
    for name, ids in d.bone_ids.items():
        top[ids - 1] = d.pieces[name][0]
    return top, back


def contact_groups(d, pairs):
    """背側は接触面の中で許容値が異なるので、各組織で独立に上限を求める。"""
    if pairs and not set(pairs).issubset(d.contacts):
        raise ValueError("存在しない接触面です")
    for j, (name, ((a, bottom), (b, other_bottom))) in enumerate(d.contacts.items()):
        if pairs and name not in pairs:
            continue
        if a.shape[-1] != 4:
            raise ValueError("主面の種類が quad4 ではありません")
        a = a.reshape(-1, 4) - 1
        b = b.reshape(-1, b.shape[-1]) - 1
        if bottom:
            a = a[:, ::-1]
        if other_bottom:
            b = b[:, ::-1]
        radius = float(d.contact[j].findtext("search_radius"))
        limits = overlap_limit(d, name)
        if d.case.volar:
            parts = [(None, slice(0, len(a)), limits)]
        else:
            parts = []
            start = 0
            for key, sheet in d.sheets.items():
                count = sheet.surface(True).size // 4
                block = slice(start, start + count)
                if not np.array_equal(sheet.surface(True).reshape(-1, 4) - 1, a[block, ::-1] if bottom else a[block]):
                    raise ValueError("主面の要素順が一致しません")
                if not np.all(limits[block] == limits[start]):
                    raise ValueError("組織内の局所許容値が一致しません")
                parts.append((key, block, float(limits[start])))
                start += count
            if start != len(a):
                raise ValueError("主面の範囲が不一致です")
        for tissue, block, limit in parts:
            yield j, name, tissue, block, bottom, a[block], other_bottom, b, radius, limit
        if d.case.paired_contact and name != "fds_p2":
            # 逆向きに探索した投影にも同じ薄い側の許容値を適用する。
            yield j, name, "secondary", slice(0, len(b)), other_bottom, b, bottom, a, radius, limits


def closed_indices(d, name):
    """組織の側壁を含む外向きの全境界。シェル裏面の仮番号は d.n を足す。"""
    if name not in d.sheets:
        return d.pieces[name][2] - 1
    sheet = d.sheets[name]
    ids = sheet.nodes - 1
    if not sheet.solid:
        ids = np.concatenate([ids + d.n, ids])
    used, quads, _, _ = boundary(ids.shape)
    return ids.ravel()[used][quads]


def target_body(d, contact, *, secondary=False):
    if contact.endswith("_dorsal"):
        return contact[:2]
    if contact == "fds_p2":
        return "p2"
    if d.case.reverse != secondary:
        return "a3" if contact == "fdp_a3" else contact.removesuffix("_fdp")
    return "fdp"


def witness(hit, source, closed):
    """内外を正負の交点数で照合。外側から骨を横切った距離は貫入の下限にならない。"""
    details = dict(
        projected_mm=hit["lower_mm"],
        winding_x=None,
        winding_y=None,
        winding_z=None,
        first_exit_mm=None,
        first_entry_mm=None,
        inside_verified=None,
    )
    if not hit["face_id"]:
        return details
    u, v = hit["u"], hit["v"]
    p, q, r, s = source
    m = np.cross((q - p) * (1 - v) + (r - s) * v, (s - p) * (1 - u) + (r - q) * u)
    if np.linalg.norm(m) == 0:
        raise ValueError("主面の法線を求められません")
    normal = np.ascontiguousarray(m / np.linalg.norm(m), np.float64)
    point = np.array([hit[k + "_mm"] for k in "xyz"], dtype=np.float64)
    array = np.ascontiguousarray(closed, np.float64)
    if array.shape[1:] not in ((3, 3), (4, 3)) or not np.isfinite(array).all():
        raise ValueError("閉曲面の全三角形または全四角形が必要です")
    output = np.zeros(5)
    kernel().check_witness(len(array), array, array.shape[1], point, normal, output)
    x, y, z, leave, enter = output.tolist()
    valid = x == y == z == 1 and leave > 0 and (not enter or enter >= leave) and abs(leave - hit["lower_mm"]) <= 1e-8
    details.update(
        winding_x=int(x),
        winding_y=int(y),
        winding_z=int(z),
        first_exit_mm=leave or None,
        first_entry_mm=enter or None,
        inside_verified=valid,
    )
    if not valid:
        # 反対面や側壁までの射影が混じっても上限は安全側。許容値を
        # またぐときは「未確定」に落とし、合格にも確実な超過にも数えない。
        hit["lower_mm"] = 0.0
        if hit["upper_mm"] > hit["limit_mm"]:
            hit["state"] = "unresolved"
    return details


def envelope(d, fields, xplt_sha256, *, indices=None, pairs=None, accuracy=ACCURACY_MM):
    """すべての保存状態が既定。接触対ごとの主面、探索半径、厚みは求解条件を使う。"""
    surfaces = list(contact_groups(d, pairs))
    top, back = reference_faces(d)
    boundaries = {
        (name, side): closed_indices(d, target_body(d, name, secondary=side))
        for name in d.contacts
        for side in ([False, True] if d.case.paired_contact and name != "fds_p2" else [False])
    }
    for i in range(len(d.times)) if indices is None else indices:
        x = [top + fields["displacement", 0][i]]
        if not d.case.layers:
            x.append(back + fields["shell displacement", 0][i])
        xyz = np.vstack(x) if len(x) > 1 else x[0]
        closed = {}
        for j, name, tissue, block, ab, a, bb, b, radius, limit in surfaces:
            secondary = tissue == "secondary"
            target = name, secondary
            solver = fields["fs peak overlap", 2 * j + 1 + secondary][i, block, 0]
            hit = bound_gap(x[int(ab)][a], x[int(bb)][b], limit, radius, accuracy)
            face = hit["face_id"]
            if face:
                hit["face_id"] += block.start
                if target not in closed:
                    closed[target] = xyz[boundaries[target]]
            details = witness(hit, x[int(ab)][a[face - 1]] if face else None, closed.get(target))
            yield dict(
                id=d.case.key,
                xplt_sha256=xplt_sha256,
                contact=name,
                tissue=tissue,
                group=name + ("__" + tissue if tissue else ""),
                step=int(i),
                time=float(d.times[i]),
                phase="preload"
                if d.times[i] < d.case.times[d.case.preload]
                else "flexion"
                if d.times[i] <= d.case.times[d.case.angles.argmax()]
                else "extension",
                angle_deg=float(d.angles[i]),
                solver_points=None if d.case.section_order else d.case.contact_points,
                section_order=d.case.section_order,
                solver_peak_mm=float(np.max(solver)),
                **hit,
                **details,
            )


def inspect_trial(trial):
    """元の単独検査を保存し、同じ閾値を面内の全域にも適用。不明は採用しない。"""
    row = trial.row
    if "normal_gap" in trial.checks:
        raise ValueError("面内貫入検査の重複です")
    rows = list(envelope(trial.deck, trial.fields, row["xplt_sha256"]))
    groups = {r["group"]: dict(contact=r["contact"], tissue=r["tissue"]) for r in rows}
    if not rows or len(rows) != len(groups) * len(trial.deck.times):
        raise ValueError("主面の検査に不足があります")
    worst = max(rows, key=lambda r: r["lower_mm"] / r["limit_mm"])
    exceeded = sum(r["state"] == "exceeded" for r in rows)
    unresolved = sum(r["state"] == "unresolved" for r in rows)
    for contact in groups:
        selected = [r for r in rows if r["group"] == contact]
        for key in ("lower_mm", "upper_mm", "limit_mm", "solver_peak_mm", "x_mm", "y_mm", "z_mm", "face_id"):
            trial.series[contact + "_normal_" + key] = np.asarray([r[key] for r in selected], dtype=float)
    check = dict(
        ok=not (exceeded or unresolved),
        prior_status=row["status"],
        groups=groups,
        exceeded=exceeded,
        unresolved=unresolved,
        worst=worst,
        max_fraction_upper=max(r["upper_mm"] / r["limit_mm"] for r in rows),
    )
    row["normal_gap"] = trial.checks["normal_gap"] = check
    if not check["ok"]:
        row["violations"].append("normal_gap")
        row["status"] = "rejected"
    return rows
