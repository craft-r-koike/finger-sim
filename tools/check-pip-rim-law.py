"""細分した支持層で材料項を一つずつ替え、同じ区画で再平衡した応力と固定変位の応力を比較する。"""

from __future__ import annotations

import argparse
import hashlib
import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip import fold, rim_depth, rim_extent, rim_integration, rim_jump, rim_subcells, volume
from fingersim.fem.pip.model import COMPRESSION, DISTORTION

compare = runpy.run_path(str(Path(__file__).with_name("check-pip-rim-contour.py")))
depth, layers, jump, path, io = (compare[k] for k in ("depth", "layers", "jump", "path", "io"))
OPTIONS = dict(distortion=DISTORTION, compression=COMPRESSION, fiber_depth=(0.0, 0.25), matrix_depth=(0.0, 0.25))


def change(settings, key, value):
    if key not in OPTIONS or value not in OPTIONS[key] or value == settings[key]:
        raise ValueError("支持層の材料項を一つだけ異なる値にしてください")
    if key.endswith("_depth") and settings[key] not in OPTIONS[key]:
        raise ValueError("基準の移行域は腱側の1/4または移行なしです")
    return settings | {key: value}


def check_pair(old, new, before, after):
    for name in ("X", "grid", "mount", "columns", "row_coordinates", "z_mount", "z_tendon", "movable", "cut", "bottom"):
        if not np.array_equal(getattr(old, name), getattr(new, name)):
            raise ValueError("初期形状・拘束の不一致 " + name)
    if old.laws != new.laws or old.profile != new.profile or len(old.blocks) != 2:
        raise ValueError("他の材料設定が変更されています")
    for s, g in zip((before, after), (old.blocks[1], new.blocks[1]), strict=True):
        mix = g.transition
        if (
            g.distortion != s["distortion"]
            or g.compression != s["compression"]
            or (
                getattr(mix, "matrix_depth", 0.0) != s["matrix_depth"]
                or getattr(mix, "fiber_depth", 0.0) != s["fiber_depth"]
            )
        ):
            raise ValueError("変更された物性項が指定と異なります")
        if mix is not None and (not np.isfinite(mix.normalization) or mix.normalization <= 0):
            raise ValueError("移行域の正規化定数が不正です")
    for i, (g, h) in enumerate(zip(old.blocks, new.blocks, strict=True)):
        if (
            (g.rule, g.grade) != (h.rule, h.grade)
            or any(not np.array_equal(getattr(g, n), getattr(h, n)) for n in ("cells", "axis", "volume"))
            or (i == 0 and (g.compression, g.distortion) != (h.compression, h.distortion))
        ):
            raise ValueError("基準形状、材料軸、中央索または積分則が変わりました")
        if (
            g.transition is not None
            and h.transition is not None
            and not np.array_equal(g.transition.axis, h.transition.axis)
        ):
            raise ValueError("移行線維の材料軸が変わりました")


def compare_fields(models, positions, peaks):
    rows, terms = compare["crossover"](models, positions, peaks)
    for row in rows:
        i = row.pop("reference")
        j = row.pop("current")
        k = row["station"]
        q, side = rim_depth.site(models[k], peaks[k])
        d = rim_depth.field(models[i], positions[j], q, side, tensor=True)
        if not np.allclose(d["reference_mm"], peaks[k]["reference_mm"], rtol=0, atol=1.0e-11):
            raise ValueError("同じ材料座標に対応する初期位置が異なります")
        if i == j and d["shear_MPa"] > peaks[i]["shear_MPa"] + 1.0001e-4:
            raise ValueError("別の材料点で応力の上界を超えました")
        row.update(law=i, motion=j, **rim_depth.shear_parts(models[i], q, d))
    values = {(r["law"], r["motion"], r["station"]): r["shear_MPa"] for r in rows}
    u, v, w, z = (values[k] for k in ((0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)))
    return rows, dict(
        law_MPa=terms["reference_MPa"],
        motion_MPa=terms["current_MPa"],
        position_MPa=terms["position_MPa"],
        delta_MPa=z - u,
        direct_at_old_MPa=v - u,
        motion_at_old_MPa=w - v,
        shift_at_new_MPa=z - w,
    )


def edge_configuration(root, info, plan):
    """分割・材料・保存情報が合った試行だけを検算する。"""
    source = root / "input.json"
    if json.loads(source.read_text()) != info:
        raise ValueError("辺の検査対象の材料、積分または試行条件が違います")
    name = f"state-{info['step']:03}.npz"
    ready, failed = root / "diagnostic.json", root / "changed-rejected.json"
    if ready.exists() == failed.exists():
        raise ValueError("平衡解または体積比だけで棄却された試行を指定してください")
    if ready.exists():
        result = json.loads(ready.read_text())
        if (
            not result["diagnostic_only"]
            or any(result[k] != v for k, v in info.items())
            or result["files"]["input.json"] != worker.digest(source)
            or result["changed"] != worker.digest(root / "changed" / "diagnostic.json")
        ):
            raise ValueError("材料変更の署名が不一致です")
        d = json.loads((root / "changed" / "diagnostic.json").read_text())
        if d["violations"] or any(d[k] != v for k, v in info.items()) or d["plan"] != plan.signature():
            raise ValueError("合格時の保存条件が不一致です")
        folder = root / "changed"
    else:
        d = json.loads(failed.read_text())
        if (
            d["diagnostic_only"] is not True
            or d["phase"] != "review"
            or d["violations"] != ["bond_min_lower_J"]
            or d["input_sha"] != worker.digest(source)
            or d["plan"] != plan.signature()
            or set(d["files"]) != {"responses.csv", name}
        ):
            raise ValueError("支持層の反転だけで棄却した試行が必要です")
        folder = root / "changed-rejected"
    if any(d["files"][k] != worker.digest(folder / k) for k in (name, "responses.csv")):
        raise ValueError("保存した位置、反力または検査値が変わっています")
    return folder, name, d, bool(ready.exists())


def inversion_locations(g, ref, cur, axes, a, b, block, negative):
    """体積で見つけた全ての要素を個別に検査する。要素ごとの上限だけで反転を断定しない。"""
    rows = []
    for k in negative:
        m = volume.bound(a[k : k + 1], b[k : k + 1])
        lo, hi = block.reference[k]
        if lo > 0 and not m.upper < 0:
            raise ValueError("負の領域の体積と要素の体積比が一致しません")
        point = rim_jump.positions(axes, int(k), m.location)[0]
        detail = {}
        if np.isin(m.location[[0, 2]], (0, 1)).all():
            check = rim_extent.edge_ratio(ref[k], cur[k], m.location)
            if abs(check["sample_J"] - m.upper) > 1.0e-10 or check["minimum_lower_J"] < m.lower - 1.0e-10:
                raise ValueError("反転候補で有理数による体積比と三次元の最小値が不一致です")
            detail["width_edge"] = check
        rows.append(
            dict(
                element=int(k) + 1,
                minimum_lower_J=m.lower,
                minimum_upper_J=m.upper,
                local=m.location.tolist(),
                position=point.tolist(),
                initial_mm3=[float(lo), float(hi)],
                total_initial_mm3=float(g.volume[k].sum()),
                **detail,
            )
        )
    return rows


def verify_edge(root, out, study, new, h, opt, plan, info):
    """反転した配置では接触、積分点と体積比だけを再計算。負の J で応力は評価しない。"""
    folder, name, d, accepted = edge_configuration(root, info, plan)
    i = info["step"]
    x, mu, steps = path["saved"](folder / name, d["files"][name], new.X, len(h.ids))
    expected = new.interpolate(study.parent[5][i])
    if (
        steps != d["steps"]
        or not 0 <= steps <= 32
        or not np.array_equal(x[new.bottom], new.X[new.bottom])
        or not np.array_equal(x[new.cut], expected[new.cut])
    ):
        raise ValueError("保存時の反復数または境界変位が不一致です")
    active = rim_subcells.expanded(new, plan)
    state = active.evaluate(x, tangent=False)
    check = fold.check_prediction(h, state, mu)
    proof = fold.audit_ridges(h, x, mu) if h.finite_ridges else {}
    solver = path["solver"]
    fixed = solver["fixed_samples"](new, state, plan)
    r, _, _, bad = solver["inspect"](study.parent, i, new, x, mu, h, state, steps, expected, opt)
    result = io["review"](dict(violations=bad, conditions=opt), [r], [x], new.grid, new.mount)
    (old,) = io["read"](folder / "responses.csv")
    if any(not np.isclose(float(old[k]), v, rtol=2e-10, atol=2.0e-12) for k, v in fixed.items()):
        raise ValueError("保存された分割区画の積分に不一致があります")
    if result["violations"] != d["violations"] or any(
        not np.isclose(float(old[k]), float(r[k]), rtol=1.0e-8, atol=1.0e-12)
        for k in ("residual_N", "bond_min_lower_J", "bond_min_upper_J", "bond_depth", "bond_across", "bond_from_rim")
    ):
        raise ValueError("体積比、最小点または接触の検算に不一致があります")
    g = new.blocks[1]
    ref, cur = g.reference, x[g.cells]
    a, b = (volume.determinants(q)[0] for q in (ref, cur))
    m = volume.bound(a, b)
    if (
        not ((accepted and m.lower > 0) or (not accepted and m.upper < 0))
        or not np.isin(m.location[[0, 2]], (0, 1)).all()
    ):
        raise ValueError("幅方向の辺で正負が確定した体積比が必要です")
    _, gp, _, _ = rim_extent.samples(g, x, plan, [0.1])
    axes = rim_jump.knots(new)
    q, _, ids, left = rim_jump.positions(axes, int(m.index), m.location)
    points = []
    for k, pt in zip(ids, left, strict=True):
        loc = pt.astype(float)
        if 0 < m.location[1] < 1:
            loc[1] = float(m.location[1])
        exact = rim_extent.edge_ratio(ref[k], cur[k], loc)
        if k == m.index and (
            abs(exact["sample_J"] - m.upper) > 1.0e-10
            or exact["minimum_lower_J"] < m.lower - 1.0e-10
            or exact["minimum_upper_J"] > m.upper + 1.0e-10
            or (exact["sample_J"] > 0) != accepted
        ):
            raise ValueError("辺の有理数による体積比と三次元の最小値が不一致です")
        points.append(dict(element=int(k) + 1, local=loc.tolist(), **exact))
    details = {}
    if not accepted:
        block = rim_extent.inverted(ref, cur, rtol=0.001)
        negative = np.flatnonzero(block.reference[:, 1] > 0)
        low, high = block.reference.sum(0)
        if not low > 0 or low < 0.999 * high or m.index not in negative:
            raise ValueError("反転した区画の初期体積を確認できません")
        locations = inversion_locations(g, ref, cur, axes, a, b, block, negative)
        details = dict(
            negative_elements=[r["element"] for r in locations if r["minimum_upper_J"] < 0],
            negative_initial_mm3=[float(low), float(high)],
            locations=locations,
        )
    corners = b[:, ::2, ::2, ::2] / a[:, ::2, ::2, ::2]
    out.mkdir(parents=True)
    jobs.save(
        out / "diagnostic.json",
        dict(
            diagnostic_only=True,
            accepted=accepted,
            input_sha=worker.digest(root / "input.json"),
            state_sha=d["files"][name],
            plan=plan.signature(),
            equilibrium=check,
            proof=proof,
            material_position=q.tolist(),
            element=int(m.index) + 1,
            minimum_lower_J=m.lower,
            minimum_upper_J=m.upper,
            gauss_min_J=gp,
            corner_min_J=float(corners.min()),
            negative_corners=int((corners < 0).sum()),
            edges=points,
            **details,
        ),
    )
    print(
        "edge",
        int(m.index) + 1,
        m.lower,
        m.upper,
        "quadrature",
        gp,
        "corners",
        float(corners.min()),
        details,
        flush=True,
    )


def ramp_values(parameter, baseline, target, parts):
    """材料項の乗法的な中間値。始点と、実際に検証する終点を除く。"""
    if (
        parameter not in ("compression", "distortion")
        or baseline not in OPTIONS[parameter]
        or target not in OPTIONS[parameter]
        or min(baseline, target) <= 0
        or baseline == target
        or type(parts) is not int
        or parts not in (2, 4, 6, 8, 16)
    ):
        raise ValueError("異なる正の体積または等容係数と2・4・6・8・16分割を指定してください")
    return np.geomspace(baseline, target, parts + 1)[1:-1].tolist()


def secant_indices(info):
    """等比増分で直前の変位差を使う段階。目標点そのものには使わない。"""
    if "secant_at" not in info:
        return ()
    at = info["secant_at"]
    if (
        not isinstance(at, list)
        or not at
        or any(type(j) is not int or j < 2 or j > len(info.get("ramp", ())) for j in at)
        or at != sorted(set(at))
    ):
        raise ValueError("割線予測には第2段階から最終予測までを昇順、重複なしで指定してください")
    return tuple(at)


def target_secant(info):
    """中間段階の平衡を保存した試験だけで、目標計算の初期座標を変更する。"""
    if "target_secant" not in info:
        return False
    if info["target_secant"] is not True or not info.get("ramp") or info.get("ramp_saved") is not True:
        raise ValueError("目標の割線予測には保存した中間段階が必要です")
    return True


def target_position(earlier, x, fixed, model, h, folder, prior, *, blocks):
    """目標用の予測座標だけを短くする。材料の定義域・接触・全要素の体積比を再検査する。"""
    full = ramp_position(earlier, x, fixed)
    audit = []
    reference = [volume.determinants(g.reference)[0] for g in blocks]
    for reduction in range(9):
        fraction = 2.0**-reduction
        start = full if not reduction else x + fraction * (x - earlier)
        if not np.isfinite(start).all() or not np.array_equal(start[fixed], x[fixed]):
            raise ValueError("目標の初期位置または規定点の予測が不正です")
        lower = [
            volume.bound(ref, volume.determinants(start[g.cells])[0]).lower
            for ref, g in zip(reference, blocks, strict=True)
        ]
        row = dict(fraction=fraction, lower_J=lower)
        audit.append(row)
        if min(lower) <= 0:
            row["rejected"] = "volume"
            continue
        try:
            model.evaluate(start, tangent=False)
            h.gaps(start)
            h.eligible(start)
        except FloatingPointError:
            row["rejected"] = "domain"
            continue
        break
    else:
        raise ValueError("正の体積比と接触射影を保つ割線予測が得られません")
    file = (folder if folder is not None else prior) / "predict.json"
    record = json.loads(file.read_text())
    preview = dict(
        shift_mm=float(np.linalg.norm(start - x, axis=1).max()),
        position_sha=hashlib.sha256(np.asarray(start, dtype="<f8", order="C").tobytes()).hexdigest(),
        attempts=audit,
    )
    if folder is None:
        if record.get("target_start") != preview:
            raise ValueError("目標位置の割線予測を再現できません")
    else:
        jobs.save(file, record | {"target_start": preview})
    return start


def ramp_prefix(prior, info):
    """係数と物理条件を保持し、予測法を変える最初の段階の直前までを読み直す。"""
    source = json.loads((prior / "input.json").read_text())
    schedule = set(secant_indices(source)) ^ set(secant_indices(info))
    if not schedule and target_secant(source) == target_secant(info):
        return ramp_archive(prior, info, complete=False)
    ignore = {"secant_at", "target_secant"}
    if {k: v for k, v in info.items() if k not in ignore} != {k: v for k, v in source.items() if k not in ignore}:
        raise ValueError("割線予測以外の条件が以前と異なります")
    return ramp_archive(prior, source, complete=False)[: min(schedule, default=len(info["ramp"]) + 1) - 1]


def ramp_position(earlier, x, fixed, *, model=None, contact=None):
    """対数係数が等間隔のため変位差をそのまま延長する。反力は直前の値を使う。"""
    if earlier is None or earlier.shape != x.shape or not np.array_equal(earlier[fixed], x[fixed]):
        raise ValueError("割線予測に必要な前段または固定点の位置が一致しません")
    y = x + (x - earlier)
    if not np.isfinite(y).all():
        raise ValueError("割線予測の座標が不正です")
    if model is not None:
        # 割線が材料の定義域を外れた場合は予測だけを捨てる。前の位置でも
        # 同じ係数で評価できなければ、次の平衡計算自体を始めない。
        try:
            model.evaluate(y, tangent=False)
        except FloatingPointError:
            model.evaluate(x, tangent=False)
            y = x
    if contact is not None:
        # 予測点が双一次面の射影を確定できる範囲を越えたときだけ割線を短くする。
        # 計算を開始してからの照合や相補条件では曖昧な射影を許さない。
        step = y - x
        for j in range(8):
            try:
                z = y if not j else x + step * 2.0**-j
                if j and model is not None:
                    model.evaluate(z, tangent=False)
                contact.gaps(z)
                contact.eligible(z)
                return z
            except FloatingPointError:
                if not np.any(step):
                    raise
        if model is not None:
            model.evaluate(x, tangent=False)
        contact.gaps(x)
        contact.eligible(x)
        return x
    return y


def ramp_archive(folder, info, *, complete):
    """予測の途中ファイルを結果扱いしない。係数・順序・全段の署名を照合する。"""
    origin = folder / "input.json"
    raw = json.loads(origin.read_text())
    header = json.loads((folder / "predict.json").read_text())
    stages = header["stages"]
    secant = secant_indices(info)
    if (
        raw != info
        or not info.get("ramp_saved")
        or header["diagnostic_only"] is not True
        or header["input_sha"] != worker.digest(origin)
        or not 0 < len(stages) <= len(info["ramp"])
        or (complete and len(stages) != len(info["ramp"]))
        or ("target_start" in header and (not target_secant(info) or len(stages) != len(info["ramp"])))
        or (complete and target_secant(info) and "target_start" not in header)
        or any(
            not part.get("saved_sha")
            or part["coefficient"] != info["ramp"][i]
            or ("secant_shift_mm" in part) != (i + 1 in secant)
            or part["saved_sha"] != worker.digest(folder / f"state-{i + 1:03}.npz")
            for i, part in enumerate(stages)
        )
    ):
        raise ValueError("材料項の予測段階または保存状態が不一致です")
    return stages


def ramp_seed(new, h, plan, x, mu, info, folder, verbose, *, prior=None, ties=None):
    """係数を一度に替えると反復が止まる場合の予測。終点の材料・変位はここで変更しない。"""
    active = rim_subcells.expanded(new, plan)
    parameter = info["parameter"]
    target = info["variation"] if ties is None else info["baseline"]
    model = active if ties is None else ties.model(active)
    if active.blocks[1] is new.blocks[1] or getattr(active.blocks[1], parameter) != target:
        raise ValueError("予測用の材料設定が不一致です")
    fixed = np.ones(len(x), bool)
    fixed[new.movable] = False
    records = []
    secant = secant_indices(info)
    earlier = None
    prefix = []
    if prior:
        prefix = ramp_archive(prior, info, complete=True) if folder is None else ramp_prefix(prior, info)
    if folder is None and not prefix:
        raise ValueError("予測に使った全段階の再検査が必要です")
    for j, coefficient in enumerate(info["ramp"], 1):
        setattr(active.blocks[1], parameter, coefficient)
        start = ramp_position(earlier, x, fixed, model=model, contact=h) if j in secant else x
        prediction = {} if j not in secant else dict(secant_shift_mm=float(np.linalg.norm(start - x, axis=1).max()))
        if j <= len(prefix):
            row = prefix[j - 1]
            y, nu, n = path["saved"](prior / f"state-{j:03}.npz", row["saved_sha"], x, len(h.ids))
            state = model.evaluate(y, tangent=False)
            if n != row["steps"] or not np.array_equal(state.x, y):
                raise ValueError("予測の反復数または適合条件が不一致です")
            history = row["history"]
        else:
            contact = fold.separation_predictor(h) if info.get("predict_separation") else h
            state, nu, n, _, history = depth["attempt"](
                model,
                contact,
                h,
                start,
                mu,
                folder / f"predict-{j:02d}",
                verbose,
                energy_predictor=info.get("energy_predictor"),
                width_predictor=info.get("width_predictor", False),
            )
        state.tangent = None
        residual = fold.check_prediction(h, state, nu)
        if ties is not None:
            ties.audit(state.x)
        if h.finite_ridges:
            fold.audit_ridges(h, state.x, nu)
        if not np.array_equal(state.x[fixed], x[fixed]):
            raise ValueError("予測で拘束位置が変わりました")
        limits = []
        for g in new.blocks:
            ref, cur = (volume.determinants(v)[0] for v in (g.reference, state.x[g.cells]))
            limits.append(volume.bound(ref, cur).lower)
        records.append(
            dict(
                coefficient=coefficient,
                **prediction,
                steps=n,
                history=history,
                **residual,
                lower_J=limits,
                max_shift_mm=np.linalg.norm(state.x - x, axis=1).max(),
            )
        )
        if not np.all(np.asarray(limits) > 0):
            raise ValueError("予測計算の体積比が正になりません")
        if j <= len(prefix) and any(
            not np.allclose(value, prefix[j - 1][key], atol=1e-12, rtol=1e-10)
            for key, value in records[-1].items()
            if key != "history"
        ):
            raise ValueError("材料項の予測段階を独立に再現できません")
        if folder is not None:
            records[-1]["saved_sha"] = path["save_state"](folder, j, state.x, nu, n)
            jobs.save(
                folder / "predict.json",
                dict(diagnostic_only=True, input_sha=worker.digest(folder / "input.json"), stages=records),
            )
        if getattr(new.blocks[1], parameter) != target:
            raise ValueError("予測計算で目標の材料が変わりました")
        earlier, x, mu = x, state.x, nu
        print("material predictor", j, coefficient, n, residual, limits, flush=True)
    if target_secant(info):
        setattr(active.blocks[1], parameter, target)
        x = target_position(earlier, x, fixed, model, h, folder, prior, blocks=new.blocks)
    return x, mu


def adapt_settings(points, edge, ramp):
    """棄却した解や他の材料試行を区画の初期値に使わない。"""
    if points and (edge is None or ramp):
        raise ValueError("配置に合わせた再分割には辺の細分が必要です。材料の段階予測とは併用できません")
    result = []
    for name, value in points:
        root, ratio = Path(name).resolve(), float(value)
        if root in [r for r, _ in result] or not 0 < ratio < 1:
            raise ValueError("重複しない再分割元と 0 より大きく 1 より小さい細分比を指定してください")
        result.append((root, ratio))
    return result


def accepted_pair(root, info, *, external=False, verified_ramp=None):
    source = root / "diagnostic.json"
    if not source.is_file() or (root / "changed-rejected.json").exists() or (root / "control-rejected.json").exists():
        raise ValueError("再分割には両方の検査が完了した試行が必要です")
    result = json.loads(source.read_text())
    if external and "ramp" in info:
        if (
            not verified_ramp
            or result.get("predict") != verified_ramp
            or worker.digest(root / "predict.json") != verified_ramp
        ):
            raise ValueError("変更前後の組に使う予測履歴の検証が必要です")
    elif verified_ramp is not None:
        raise ValueError("予測を検証した試行と異なります")
    if external and any(k in info for k in ("edge_plan", "adapt", "aligned")):
        raise ValueError("元の厚さ格子をそのまま対照に使える試行が必要です")
    targets = ("changed",) if external else ("control", "changed")
    if (
        ("control" in result) == external
        or result["diagnostic_only"] is not True
        or json.loads((root / "input.json").read_text()) != info
        or any(result[k] != v for k, v in info.items())
        or set(result["files"]) != {"summary.csv", "input.json", "stations.csv"}
        or any(worker.digest(root / key) != value for key, value in result["files"].items())
        or any(worker.digest(root / key / "diagnostic.json") != result[key] for key in targets)
    ):
        raise ValueError("前回の保存ファイル、材料または共通区画が不一致です")
    return result, worker.digest(source)


def read_pair(root, info, study, old, new, plan, opts, contacts, *, control=None, verified_ramp=None):
    report, sha = accepted_pair(root, info, external=control is not None, verified_ramp=verified_ramp)
    seeds = {} if control is None else dict(control=control)
    for key, model in (("control", old), ("changed", new)):
        if key in seeds:
            continue
        folder = root / key
        x, _, metrics = layers["verify"](folder, report[key], info, study, model, plan, opts, True)
        record = json.loads((folder / "diagnostic.json").read_text())
        state = f"state-{info['step']:03}.npz"
        saved, mu, _ = path["saved"](folder / state, record["files"][state], model.X, contacts)
        if not np.array_equal(x, saved):
            raise ValueError("再分割する前の平衡解の配置が異なります")
        seeds[key] = x, mu, metrics
    return seeds, sha


def adapt_pair(points, info, study, old, new, original, plan, opts, contacts):
    """前の両解を独立に検算し、両方の変形と元の配置に共通の積分区画を作り直す。"""
    for root, ratio in points:
        seeds, sha = read_pair(root, info, study, old, new, plan, opts, contacts)
        prior = plan
        plan = rim_subcells.partition(
            old.blocks[1],
            original,
            ratio,
            others=(seeds["control"][0], seeds["changed"][0]),
            max_depth=60,
        )
        info = dict(info, adapt=[*info.get("adapt", []), dict(source=sha, ratio=ratio, plan=plan.signature())])
        print("repartition", root.name, plan.signature(), flush=True)
    return info, prior, plan, seeds


def fixed_difference(model, position, prior, plan):
    """変形と接触反力を固定して内力の変化を別の積分実装で検算する。"""
    g = model.blocks[1]
    height = model.X[model.mount[-1], 2] - model.X[model.mount[0], 2]
    a, b = (
        rim_integration.integrate(
            g,
            position,
            model.laws[1],
            g.rule,
            height=height,
            profile=model.profile,
            plan=q,
        )
        for q in (prior, plan)
    )
    result = rim_integration.difference(g, a, b, model.movable)
    return result | dict(previous_gp_J=a.min_J, previous_energy_N_mm=float(a.energy.sum()))


def adapt_results(root, models, seeds, prior, plan, solutions):
    summary = {}
    for (key, (x, _, prev)), model, (y, current) in zip(seeds.items(), models, solutions, strict=True):
        initial = json.loads((root / key / "diagnostic.json").read_text())["initial"][0]
        difference = fixed_difference(model, x, prior, plan)
        if not np.isclose(initial, difference["force_delta_N"], rtol=1e-8, atol=1.1e-9):
            raise ValueError("再分割の直後の残差と、別実装による内力変化が一致しません")
        values = dict(
            start_N=initial,
            shift_from_previous_mm=float(np.linalg.norm(y - x, axis=1).max()),
            peak_change_MPa=current["peak_MPa"] - prev["peak_MPa"],
            mean_change_MPa=current["mean_MPa"] - prev["mean_MPa"],
            **difference,
        )
        summary.update({key + "_adapt_" + name: value for name, value in values.items()})
    return summary


def prepare(a, study, base, opts, history, cfg, origins):
    """復元した材料・形状・全候補と支持層の積分区画を一対で返す。"""
    head, src = layers["match"](a.depth, history, cfg, origins)
    i = head["step"]
    settings, old, _, plan = layers["reconstruct"](a.depth, study, base, head, origins[i][1])
    x, p, before = layers["verify"](a.depth / "fine", head["fine"], src, study, old, plan, opts, True)
    altered = change(settings, a.parameter, a.value)
    new = io["Contact"](study.parent, **altered)
    check_pair(old, new, settings, altered)
    extra = (
        dict(finite_ridges=True, finite_edges=True, shared_normals=True, transverse_support=True)
        if a.finite_contact
        else {}
    )
    if a.bonded_fan:
        extra["bonded_fan"] = True
    vertices = getattr(a, "tendon_vertices", False)
    if vertices:
        extra["tendon_vertices"] = True
    if getattr(a, "lateral_edges", False):
        extra["lateral_edges"] = True
    opt = opts | extra | dict(layers=len(new.mount) - 1)
    kw = dict(opt)
    kw.pop("audit")
    contact = fold.wall_contacts(new.X, new.grid, new.mount, **kw)
    info = dict(
        src,
        source=worker.digest(a.depth / "diagnostic.json"),
        path_history=history,
        parameter=a.parameter,
        baseline=settings[a.parameter],
        variation=a.value,
        **extra,
    )
    for k in ("predict_separation", "energy_predictor"):
        if k in info:
            info["depth_" + k] = info.pop(k)
        if getattr(a, k):
            info[k] = getattr(a, k)
    folder = a.depth / "fine"
    state = f"state-{i:03}.npz"
    files = json.loads((folder / "diagnostic.json").read_text())["files"]
    if vertices:
        # 付着側の候補は自由側の後ろに並ぶ。旧番号をそのまま使うと別の面に作用する。
        previous = fold.wall_contacts(
            new.X, new.grid, new.mount, **(kw | dict(tendon_vertices=False, lateral_edges=False))
        )
        indices = fold.wall_indices(previous, contact)
        saved, initial, _ = path["saved"](folder / state, files[state], new.X, len(indices))
        mu = np.zeros(len(contact.ids))
        mu[indices] = initial
        del previous
        control = rim_subcells.expanded(old, plan).evaluate(x, tangent=False)
        fold.check_prediction(contact, control, mu)
        fold.audit_ridges(contact, x, mu)
    else:
        saved, mu, _ = path["saved"](folder / state, files[state], new.X, len(contact.ids))
    if not np.array_equal(saved, x):
        raise ValueError("計算開始時の節点位置が一致しません")
    if a.edge_depth is not None:
        refined = rim_subcells.refine_rim_edge(old.blocks[1], plan, a.edge_depth, a.edge_levels)
        info.update(
            edge_depth=a.edge_depth,
            edge_levels=a.edge_levels,
            initial_plan=plan.signature(),
            edge_plan=refined.signature(),
        )
        plan = refined
    return SimpleNamespace(
        head=head,
        old=old,
        new=new,
        plan=plan,
        info=info,
        opt=opt,
        kw=kw,
        contact=contact,
        extra=extra,
        x=x,
        mu=mu,
        peak=p,
        before=before,
        state=state,
    )


def run(a):
    base, h, opts, _, _, _, cfg, frames, study = jump["history"](a, with_study=True)
    origins = {i: (row, x) for i, _, _, row, x, _ in frames}
    del h, frames
    history = worker.digest(a.history / "diagnostic.json")
    model = prepare(a, study, base, opts, history, cfg, origins)
    head, old, new, plan, info = model.head, model.old, model.new, model.plan, model.info
    opt, kw, contact, extra = model.opt, model.kw, model.contact, model.extra
    x, mu, p, before = model.x, model.mu, model.peak, model.before
    i, state = head["step"], model.state
    del model
    if a.width_predictor:
        info["width_predictor"] = True
    if a.ramp_parts:
        info["ramp"] = ramp_values(a.parameter, info["baseline"], a.value, a.ramp_parts)
        info["ramp_saved"] = True
        if a.secant_at:
            info["secant_at"] = a.secant_at
            secant_indices(info)
        if a.target_secant:
            info["target_secant"] = True
    if a.adapt:
        info, prior, plan, seeds = adapt_pair(a.adapt, info, study, old, new, x, plan, opts | extra, len(contact.ids))
        x, mu, _ = seeds["control"]
    if a.verify_edge:
        verify_edge(a.verify_edge, a.out, study, new, contact, opt, plan, info)
        return
    a.out.mkdir(parents=True)
    jobs.save(a.out / "input.json", info)
    controls = {}
    if a.edge_depth is not None:
        # 同じ積分点で基準材料も再平衡する。棄却された解を初期値にしない。
        origin = a.out / "control"
        original = fold.wall_contacts(old.X, old.grid, old.mount, **kw)
        controls["control"] = depth["details"](study, old, original, opt, plan, x.copy(), mu, info, origin, a.verbose)
        x, p, before = layers["verify"](origin, controls["control"], info, study, old, plan, opts | extra, True)
        data = json.loads((origin / "diagnostic.json").read_text())
        saved, mu, _ = path["saved"](origin / state, data["files"][state], new.X, len(contact.ids))
        if not np.array_equal(saved, x):
            raise ValueError("幅方向の辺で区画を細分した基準状態に不一致があります")
        del original
    if a.adapt:
        seed, mu, _ = seeds["changed"]
        seed = seed.copy()
    else:
        seed = x.copy()
    if a.ramp_parts:
        seed, mu = ramp_seed(new, contact, plan, seed, mu, info, a.out, a.verbose, prior=a.ramp_from)
        controls["predict"] = worker.digest(a.out / "predict.json")
    sig = depth["details"](study, new, contact, opt, plan, seed, mu, info, a.out / "changed", a.verbose)
    del contact
    y, q, after = layers["verify"](a.out / "changed", sig, info, study, new, plan, opts | extra, True)
    rows, terms = compare_fields((old, new), (x, y), (p, q))
    io["write"](a.out / "stations.csv", rows)
    summary = dict(
        step=i,
        angle_deg=head["origin"]["angle"],
        material=cfg["material"],
        factor=head["factor"],
        boundary=head["boundary"],
        parameter=a.parameter,
        baseline=info["baseline"],
        variation=a.value,
        **{"original_" + k: v for k, v in before.items()},
        **{"changed_" + k: v for k, v in after.items()},
        shift_mm=np.linalg.norm(y - x, axis=1).max(),
        **terms,
    )
    if a.adapt:
        summary.update(adapt_results(a.out, (old, new), seeds, prior, plan, ((x, before), (y, after))))
    io["write"](a.out / "summary.csv", [summary])
    jobs.save(
        a.out / "diagnostic.json",
        dict(
            diagnostic_only=True,
            **info,
            changed=sig,
            **controls,
            files={name: worker.digest(a.out / name) for name in ("summary.csv", "stations.csv", "input.json")},
        ),
    )
    print("checked", i, p["shear_MPa"], q["shear_MPa"], terms, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("study", type=Path)
    p.add_argument("--case", nargs=3, action="append", metavar=("BASE", "WALL", "VERIFIED"), type=Path, required=True)
    p.add_argument("--history", type=Path, required=True)
    p.add_argument("--depth", type=Path, required=True)
    p.add_argument("--parameter", choices=OPTIONS, required=True)
    p.add_argument("--value", type=float, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--verbose", action="store_true")
    p.add_argument(
        "--finite-contact", action="store_true", help="有限面、隣接面と横辺の接線方向を検査する。予測後も全候補を検算"
    )
    p.add_argument("--bonded-fan", action="store_true", help="接着側で壁の両隣が支持する厚さ辺と三角面の稜を再検査")
    p.add_argument(
        "--edge-depth", type=float, nargs="+", help="付着開始面上で幅方向の辺を調べる材料深さ。複数位置は同一段で細分"
    )
    p.add_argument("--edge-levels", type=int, choices=range(1, 7), help="辺の上下・全幅に共通の積分細分段数")
    p.add_argument("--verify-edge", type=Path, help="同じ条件の保存解について、幅方向の辺の内部を有理数で検算")
    p.add_argument(
        "--adapt",
        nargs=2,
        action="append",
        metavar=("PREVIOUS", "RATIO"),
        default=[],
        help="検証した対照・変更の両配置で積分区画を作り直す。過去の指定から順に繰り返す",
    )
    p.add_argument("--ramp-parts", type=int, choices=(2, 4, 6, 8, 16), help="予測だけに用いる支持層材料項の等比増分数")
    p.add_argument("--ramp-from", type=Path, help="同じ係数列と予測法の共通する先頭部分を再検査して続ける")
    p.add_argument("--target-secant", action="store_true", help="目標の平衡計算にも直前の2平衡から初期座標を予測する")
    p.add_argument("--secant-at", nargs="+", type=int, help="指定した予測段階の初期値に直前の2平衡の変位差を使う")
    p.add_argument(
        "--tendon-vertices", action="store_true", help="自由側で中央索の節点を支持層の壁へ投影する条件を追加する"
    )
    p.add_argument("--lateral-edges", action="store_true", help="幅両端の中央索の縦辺と壁の厚さ辺の内点同士を調べる")
    p.add_argument(
        "--width-predictor",
        action="store_true",
        help="同じ横辺を共有する接触と、中央索の節点から辺の内部への交代を予測する",
    )
    p.add_argument("--predict-separation", action="store_true")
    p.add_argument("--energy-predictor", choices=("initial", "delayed"))
    a = p.parse_args()
    if a.lateral_edges and not a.tendon_vertices:
        p.error("幅端の辺同士を調べるには --tendon-vertices が必要です")
    if a.tendon_vertices and not (a.finite_contact and a.bonded_fan):
        p.error("自由側の節点探索には有限面と接着側の厚さ辺の検査が必要です")
    if (a.ramp_from or a.secant_at or a.target_secant) and not a.ramp_parts:
        p.error("再検査する予測の分割数が必要です")
    if (a.edge_depth is None) != (a.edge_levels is None):
        p.error("辺の細分には --edge-depth と --edge-levels を一緒に指定してください")
    if a.edge_depth:
        a.edge_depth = sorted(a.edge_depth) if len(a.edge_depth) > 1 else a.edge_depth[0]
    try:
        a.adapt = adapt_settings(a.adapt, a.edge_depth, a.ramp_parts)
    except ValueError as err:
        p.error(str(err))
    if a.out.exists() or len(a.case) != 4 or a.value not in OPTIONS[a.parameter]:
        p.error("未使用の出力先、4組の照合元と有効な物性値が必要です")
    run(a)


if __name__ == "__main__":
    main()
