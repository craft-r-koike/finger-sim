"""停止を決めた反復の非有限値を、小さい増分で回復した試行や保存解から区別する。"""

from __future__ import annotations

import argparse
import csv
import re
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip.constitutive import domain_material, response

audit = runpy.run_path(str(Path(__file__).with_name("check-pip-inversions.py")))


def parse(text):
    """--trace で追加した停止時だけの出力。欠落・重複・別の停止を混ぜない。"""
    first = None
    nodes = {}
    points = {}
    total = None
    for line in text.splitlines():
        if not line.startswith("FS_"):
            continue
        tag, *row = line.split()
        if total is not None:
            raise ValueError("停止記録が複数あります")
        if tag == "FS_STOP" and first is None and len(row) == 4:
            first = list(map(float, row))
            t, r, u, _ = first
            if not np.isfinite(t) or not (np.isnan(r) or np.isnan(u)):
                raise ValueError("非数値による停止ではありません")
        elif first is None:
            raise ValueError("停止時刻がありません")
        elif tag == "FS_DOF" and len(row) == 5:
            eq, node, dof = map(int, row[:3])
            residual, increment = map(float, row[3:])
            if eq < 0 or eq in nodes or np.isfinite([residual, increment]).all():
                raise ValueError("非有限の自由度が不正です")
            nodes[eq] = (node, dof, residual, increment)
        elif tag == "FS_GP" and len(row) == 18:
            elem, gauss = map(int, row[:2])
            if elem < 1 or not 1 <= gauss <= 8 or (elem, gauss) in points:
                raise ValueError("要素または積分点が不正です")
            points[elem, gauss] = list(map(float, row[2:]))
        elif tag == "FS_END" and len(row) == 1:
            total = int(row[0])
        else:
            raise ValueError("未知の停止記録です")
    if first is None or not points or total != len(points):
        raise ValueError("停止した反復の記録が欠けています")
    return first, nodes, points


def snapshots(text, steps):
    """増分番号と時刻を照合する。同じ増分を刻み直した場合も試行ごとに保存。"""
    raw = re.split(r"^=+ beginning time step (\d+) : (\S+) =+", text, flags=re.MULTILINE)
    if len(raw) != 1 + 3 * len(steps) or re.search(r"^FS_", raw[0], re.MULTILINE):
        raise ValueError("コンソールと計算ログで試行回数が異なります")
    seen = []
    for attempt, step in enumerate(steps, 1):
        number, t, block = raw[3 * attempt - 2 : 3 * attempt + 1]
        if step[:2] != (int(number), float(t)):
            raise ValueError("コンソールと計算ログで増分の番号・時刻が異なります")
        if re.search(r"^FS_", block, re.MULTILINE):
            header, nodes, points = parse(block)
            if step[2] or float(format(header[0], ".6g")) != step[1]:
                raise ValueError("非数値を検出した時刻と失敗した試行が一致しません")
            seen.append(attempt)
            yield attempt, header, nodes, points
    if not seen or seen[-1] != len(steps):
        raise ValueError("最終試行で非数値による停止を確認できません")


def finite(x):
    return float(x) if np.isfinite(x) else None


def statistics(data, direction, law):
    """HEX8 の 8 点で F と J を照合し、線維ひずみと応力を独立に再評価する。"""
    J = data[:, :, 0]
    F = data[:, :, 1:10].reshape(*J.shape, 3, 3)
    stress = data[:, :, 10:]
    if (
        data.shape != (len(direction), 8, 16)
        or direction.shape != (len(J), 3)
        or not np.allclose(np.linalg.norm(direction, axis=1), 1, rtol=1e-12, atol=1e-12)
    ):
        raise ValueError("線維軸と要素の対応が不正です")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        det = np.linalg.det(F)
        valid = np.isfinite(F).all(axis=(2, 3)) & np.isfinite(J)
        if not np.allclose(det[valid], J[valid], atol=1e-10, rtol=1e-9):
            raise ValueError("F と体積比が一致しません")
        axial = (F @ direction[:, None, :, None])[..., 0]
        I4 = (axial**2).sum(-1)
        exponent = np.maximum(I4 - 1, 0) ** 3
        # 単に指数部が有限でも、応力の係数と積を取った後にあふれ得る。
        # 非有限値を切り詰めず、構成式の計算中に生じたものも記録する。
        Jgood = valid & (J > 0) & (det > 0)
        if np.ndim(law[0]):
            law = (np.asarray(law[0])[:, :, None].reshape(-1)[Jgood.ravel(), None], *law[1:])
        analytic = np.full_like(stress, np.nan)
        if Jgood.any():
            result, _ = response(F[Jgood][:, None], direction[np.nonzero(Jgood)[0]], *law)
            analytic[Jgood] = result[:, 0][:, *np.triu_indices(3)]
        # 体積比で割る直前だけで倍精度の上限を超す場合を区別する。
        # 大変形の引張線維だけ、J を先に割ってから指数因子を掛け直す。
        # 構成式の変更や有限上限での切り捨てはしない。
        intermediate = Jgood & ~np.isfinite(analytic).all(2)
        if law[2] and intermediate.any():
            fix = intermediate & (exponent < np.log(np.finfo(float).max))
            if fix.any():
                if np.ndim(law[0]):
                    raise ValueError("線維方向と非一様な基質を併用した入力に未対応です")
                E, v, k = law[:3]
                a = F[fix]
                n = axial[fix]
                vol = J[fix, None]
                matrix = E / (2 * (1 + v)) * (a @ a.swapaxes(1, 2) - np.eye(3)) + E * v / (
                    (1 + v) * (1 - 2 * v)
                ) * np.log(vol)[:, :, None] * np.eye(3)
                ii, jj = np.triu_indices(3)
                coeff = (2 * k * (I4[fix, None] - 1) ** 2 / vol) * n[:, ii] * n[:, jj]
                analytic[fix] = matrix[:, ii, jj] / vol + coeff * np.exp(exponent[fix, None])
        finite_stress = np.isfinite(stress).all(2)
        analytic_finite = np.isfinite(analytic).all(2)
        same = Jgood & finite_stress & analytic_finite
        diff = np.max(abs(analytic[same] - stress[same]), initial=0)
        peak = np.max(abs(stress[same]), initial=0)
        if not np.allclose(analytic[same], stress[same], atol=1e-8, rtol=1e-7):
            raise ValueError("停止時の有限な応力を再構成できません")
        overflow = (exponent > np.log(np.finfo(float).max)) if law[2] else np.zeros_like(same)
    return (
        dict(
            gp=J.size,
            invalid_geometry=int((~Jgood).sum()),
            finite_verified=int(same.sum()),
            division_first_recovered=int((intermediate & analytic_finite).sum()),
            solver_nonfinite=int((~finite_stress).sum()),
            law_nonfinite=int((Jgood & ~analytic_finite).sum()),
            exp_overflow=int(overflow.sum()),
            nonfinite_disagreement=int((Jgood & (finite_stress != analytic_finite)).sum()),
            minimum_J=finite(np.min(J)),
            finite_peak_MPa=float(peak),
            max_difference_MPa=float(diff),
        ),
        np.sqrt(I4),
        exponent,
        ~finite_stress,
        ~analytic_finite,
        overflow,
        ~Jgood,
    )


def describe(deck, nodes, points):
    mapped = audit["locations"](deck)
    if set(points) != {(i, j) for i in mapped for j in range(1, 9)}:
        raise ValueError("全要素の積分点が必要です")
    xyz = np.concatenate([p[0] for p in deck.pieces.values()])
    detail = []
    summary = {}
    flagged = set()
    for name in deck.deformable:
        block = deck.mesh.find(f"Elements[@name='{name}']")
        cells = np.array([e.text.split(",") for e in block], int)
        ids = [int(e.attrib["id"]) for e in block]
        X = xyz[cells - 1]
        i, j, law = domain_material(deck, name)
        direction = X[:, j] - X[:, i]
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        data = np.array([[points[eid, g] for g in range(1, 9)] for eid in ids])
        report, stretch, exponent, bad, invalid, overflow, geom = statistics(data, direction, law)
        report["maximum_fiber_stretch"] = finite(stretch.max()) if law[2] else None
        report["maximum_fiber_exponent"] = finite(exponent.max()) if law[2] else None
        summary[name] = report
        selected = bad | invalid | geom | overflow
        marked = selected.copy()
        marked.flat[np.argmin(data[:, :, 0])] = True
        if law[2]:
            marked.flat[np.argmax(stretch)] = True
        flagged.update(cells[selected.any(1)].ravel())
        for a, b in zip(*np.nonzero(marked), strict=True):
            eid = ids[a]
            tissue, layer, row, col = mapped[eid]
            center = X[a].mean(0)
            detail.append(
                dict(
                    tissue=tissue,
                    layer=layer,
                    row=row,
                    column=col,
                    element=eid,
                    gauss=b + 1,
                    x0_mm=center[0],
                    y0_mm=center[1],
                    z0_mm=center[2],
                    J=data[a, b, 0],
                    fiber_stretch=stretch[a, b] if law[2] else None,
                    fiber_exponent=exponent[a, b] if law[2] else None,
                    solver_nonfinite=bad[a, b],
                    law_nonfinite=invalid[a, b],
                    exp_overflow=overflow[a, b],
                    invalid_geometry=geom[a, b],
                )
            )
    dofs = []
    for eq, (n, k, r, u) in nodes.items():
        if n != -1 and not 1 <= n <= len(xyz):
            raise ValueError("節点が入力にありません")
        names = [name for name, b in deck.deformable.items() if n in b.nodes]
        dofs.append(
            dict(equation=eq, node=n, dof=k, residual=r, increment=u, tissues=" ".join(names), incident=n in flagged)
        )
    return summary, detail, dofs


def provenance(base, extra):
    """診断ビルド。ソルバの再現判定から外し、差のある力学ライブラリを特定する。"""
    a, b = base[1], extra[1]
    patch = Path(__file__).with_name("febio-4.13-trace.patch")
    if (
        base[0].row["input_sha256"] != extra[0].row["input_sha256"]
        or "trace_patch_sha256" in a
        or b.get("trace_patch_sha256") != worker.digest(patch)
        or any(
            a[k] != b[k]
            for k in (
                "exe_sha256",
                "binary_sha256",
                "linear_solver",
                "returncode",
                "contact_patch_sha256",
                "quadrature_patch_sha256",
                "lattice_patch_sha256",
                "section_patch_sha256",
                "section_header_sha256",
            )
        )
        or a["linear_solver"] != "pardiso"
        or set(a["libraries"]) != set(b["libraries"])
        or {k for k, v in a["libraries"].items() if v != b["libraries"][k]} != {"libfebiomech.so"}
    ):
        raise ValueError("診断ビルドまたは試験入力が不一致です")
    diffs = [i + 1 for i, (p, q) in enumerate(zip(base[2], extra[2], strict=False)) if p[:4] != q[:4]]
    times = np.array_equal(base[3], extra[3])
    same = times and set(base[4]) == set(extra[4]) and all(base[4][k].shape == extra[4][k].shape for k in base[4])
    delta = {}
    if same:
        for k, x in base[4].items():
            value = float(np.max(abs(x.astype(float) - extra[4][k].astype(float)), initial=0))
            if not np.isfinite(value):
                raise ValueError("保存場が非有限です")
            delta[str(k)] = value
    return dict(
        diagnostic_only=True,
        input_sha256=base[0].row["input_sha256"],
        original=a["files"],
        probe=b["files"],
        patch=b["trace_patch_sha256"],
        mechanics=[p["libraries"]["libfebiomech.so"] for p in (a, b)],
        threads=[a["threads"], b["threads"]],
        attempts=[len(base[2]), len(extra[2])],
        schedule_match=[p[:3] for p in base[2]] == [p[:3] for p in extra[2]],
        differing_attempts=diffs,
        times_match=times,
        maximum_differences=delta,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path)
    p.add_argument("instrumented", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("新しい出力先を選んでください")
    base = audit["read"](args.original, False)
    probe = audit["read"](args.instrumented, True, trace=True)
    report = provenance(base, probe)
    deck = probe[0].deck
    text = (args.instrumented / "raw/console.txt").read_text()
    report["stops"] = []
    if deck.case.ls_check_jacobians:
        names = audit["locations"](deck)
        report["line_search"] = [
            dict(
                attempt=i,
                time=t,
                converged=ok,
                reported_count=n,
                trial_points=len(events),
                per_tissue={key: sum(names[eid][0] == key for eid, _, _ in events) for key in deck.deformable},
            )
            for i, (_, t, ok, n, events) in enumerate(probe[2], 1)
            if events or n
        ]
    all_elements = []
    all_dofs = []
    for attempt, header, nodes, points in snapshots(text, probe[2]):
        time, r, u, scale = header
        summary, detail, dofs = describe(deck, nodes, points)
        all_elements.extend(dict(attempt=attempt, **e) for e in detail)
        all_dofs.extend(dict(attempt=attempt, **d) for d in dofs)
        report["stops"].append(
            dict(
                attempt=attempt,
                terminal=attempt == len(probe[2]),
                step=probe[2][attempt - 1][0],
                time=time,
                trial_angle_deg=float(np.interp(time, deck.case.times, deck.case.angles)),
                last_stored_time=float(probe[3][-1]),
                line_factor=finite(scale),
                nonfinite_line_factor=not bool(np.isfinite(scale)),
                nan_residual=bool(np.isnan(r)),
                nan_increment=bool(np.isnan(u)),
                nonfinite_dofs=len(dofs),
                incident_dofs=sum(v["incident"] for v in dofs),
                gauss_points=len(points),
                tissues=summary,
            )
        )
    args.out.mkdir(parents=True)
    report["hashes"] = {}
    for filename, rows in [("dofs.csv", all_dofs), ("elements.csv", all_elements)]:
        if rows:
            path = args.out / filename
            with path.open("x", newline="") as f:
                w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
            report["hashes"][filename] = worker.digest(path)
    jobs.save(args.out / "diagnostic.json", report)
    for stop in report["stops"]:
        print(stop["attempt"], stop["time"], stop["nonfinite_dofs"], stop["incident_dofs"])
        for k, v in stop["tissues"].items():
            print(k, v["solver_nonfinite"], v["exp_overflow"], v["invalid_geometry"], v["maximum_fiber_exponent"])


if __name__ == "__main__":
    main()
