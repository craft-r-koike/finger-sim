"""バッチ作成、実行、再検査。実行中の MuJoCo の状態には触れない。"""

from __future__ import annotations

import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from . import worker
from .model import VARIANTS, Case, Deck, make_deck


def _publish(temp: Path, path: Path):
    """Windows で別プロセスが作成直後のファイルを短時間読み取る場合に限り再試行する。"""
    for delay in (0.02, 0.05, 0.1, 0.2, 0.4, None):
        try:
            temp.replace(path)
            return
        except OSError as exc:
            if delay is None or getattr(exc, "winerror", None) not in (32, 33):
                raise
            time.sleep(delay)


def save(path, data):
    payload = json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    temp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf8", newline="\n") as fp:
            fp.write(payload)
        _publish(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def prepare(root: Path, cases: list[Case]):
    if not cases or len({case.key for case in cases}) != len(cases):
        raise ValueError("empty or duplicate cases")
    root.mkdir(parents=True, exist_ok=False)
    index = []
    for case in cases:
        deck = make_deck(case)
        job = root / case.key
        record = None
        if case.test == "P01":
            from .pip.registration import registration
            from .pip.surfaces import validate_assembly

            record = registration(deck, validate_assembly(deck))
        elif getattr(case, "sheath", None) == "full":
            from .pip.sheath import registration

            record = registration(deck)
        (job / "input").mkdir(parents=True)
        source = job / "input/model.feb"
        source.write_bytes(deck.xml())
        extra = {}
        if record is not None:
            path = job / "input/registration.json"
            save(path, record)
            extra["registration_sha256"] = worker.digest(path)
            if getattr(case, "sheath", None) == "full":
                from .pip.wide_view import write_assembly

                write_assembly(root / "assembly.html" if len(cases) == 1 else job / "assembly.html", deck)
        save(
            job / "case.json",
            {
                "format": 1,
                "case": case.input_parameters() if case.test == "P01" else asdict(case),
                "units": ["N", "mm", "s", "t"],
                "input_sha256": worker.digest(source),
                "nodes": deck.n,
                "elements": deck.ne,
                **extra,
            },
        )
        index.append(case.key)
    save(root / "batch.json", {"format": 1, "jobs": index})


def verify_registration(job, meta):
    if "registration_sha256" in meta and worker.digest(job / "input/registration.json") != meta["registration_sha256"]:
        raise ValueError("付着・支持位置ファイルのハッシュ不一致")


def batches(root):
    data = json.loads((root / "batch.json").read_text("utf8"))
    if data["format"] != 1 or not data["jobs"] or len(data["jobs"]) != len(set(data["jobs"])):
        raise ValueError("invalid batch")
    for name in data["jobs"]:
        if not re.fullmatch("[a-zA-Z0-9-]+", name):
            raise ValueError("invalid job ID")
        job = root / name
        meta = json.loads((job / "case.json").read_text("utf8"))
        if not isinstance(meta, dict) or not isinstance(meta.get("case"), dict):
            raise ValueError("invalid case metadata")
        try:
            options = meta["case"].copy()
            if options.get("test") in {"F07", "F08", "F09"}:
                # 保存済みの旧形式は同じ XML を再生成して厳しい検査を適用する。
                options.setdefault("contact_fields", 1)
                options.setdefault("max_augmentations", 25)
            if options.get("test") == "IP-ROM":
                from .pip.wide import WideCase

                # 近位指節間関節の支持組織を見直す前の単一 EDC 荷重バッチ。
                options.setdefault("pip_profile", "original")
                options.setdefault("dip_plate", "original")
                case = WideCase(**options)
            elif options.get("test") == "PIP-free":
                from .pip.drive import DriveCase

                options.setdefault("supports", "none")  # 受動支持組織を導入する前の入力
                options.setdefault("plate_contact", "plate")
                if options.get("dip"):
                    options.setdefault("dip_supports", "none")  # DIP 支持組織追加前の保存済み試験
                case = DriveCase(**options)
            elif options.get("test") == "P01":
                from .pip.model import PipCase

                if options.get("level") and options.get("variant") != "flexors":
                    options.setdefault("central_grid", "cosine")
                case = PipCase(**options)
            else:
                case = Case(**options)
        except (TypeError, KeyError) as exc:
            raise ValueError("invalid case data") from exc
        if name != case.key or meta["format"] != 1:
            raise ValueError("invalid case")
        verify_registration(job, meta)
        yield job, case, meta


def execute(root: Path, solver: str | None, threads: int, timeout: float | None):
    pending = list(batches(root))
    if timeout is None:
        timeout = (
            14400
            if any(c.test in {"P01", "PIP-free", "IP-ROM"} for _, c, _ in pending)
            else 3600
            if any(c.test == "F09" for _, c, _ in pending)
            else 180
        )
    if not 1 <= threads <= 64 or not 0 < timeout <= 86400:
        raise ValueError("invalid threads or timeout")
    if solver is None:
        contact = any(c.requires_patch for _, c, _ in pending)
        exe = "febio4-contact" if contact else "febio4"
        default = ("wsl-contact" if contact else "wsl") if sys.platform == "win32" and not shutil.which(exe) else exe
        solver = os.environ.get("FEBIO4_CONTACT" if contact else "FEBIO4") or default
    runner = Path(worker.__file__).resolve()
    start = time.perf_counter()
    for job, case, meta in pending:
        if (job / "raw").exists():
            raise FileExistsError(f"既存の結果を上書きしません {job}")
        path = job / "input/model.feb"
        if worker.digest(path) != meta["input_sha256"] or path.read_bytes() != make_deck(case).xml():
            raise ValueError(f"{case.key} の入力が生成条件と一致しません")
    for job, case, _ in pending:
        args = [str(job.resolve()), solver, str(threads), str(timeout)]
        if solver in {"wsl", "wsl-contact"}:

            def mounted(p):
                p = Path(p)
                if not re.fullmatch(r"[A-Za-z]:", p.drive):
                    raise ValueError("WSL 用にローカルドライブを指定してください")
                return "/mnt/" + p.drive[0].lower() + "/" + p.as_posix()[3:]

            command = [
                "wsl.exe",
                "-d",
                "Ubuntu",
                "--exec",
                "python3",
                mounted(runner),
                mounted(job.resolve()),
                "wsl-contact-r5" if solver == "wsl-contact" else "wsl-local",
                *args[2:],
            ]
        else:
            command = [sys.executable, str(runner), *args]
        before = time.perf_counter()
        run = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, check=False)
        if run.returncode:
            raise OSError(
                f"{case.key}: " + (run.stderr or run.stdout).decode("utf8", "replace").replace("\0", "")[-550:]
            )
        elapsed = time.perf_counter() - before
        rec = json.loads((job / "worker.json").read_text("utf8"))
        save(job / "launch.json", {"elapsed_s": elapsed, "host": platform.system()})
        print(f"{case.key:<29} solver exit={rec['returncode']} {elapsed:.3f}s", flush=True)
    save(root / "execution.json", {"elapsed_s": time.perf_counter() - start, "threads": threads})


def log_stats(log: str, steps: int) -> dict:
    def stat(pattern, cast=float):
        match = re.search(pattern, log)
        if not match:
            raise ValueError(f"FEBio ログの項目が欠落 {pattern}")
        return cast(match[1])

    if not re.search(r"\bversion 4\.13\.0\b", log) or "N O R M A L   T E R M I N A T I O N" not in log:
        raise ValueError("FEBio 4.13.0 正常終了の記録なし")
    n = stat(r"Number of time steps completed\s*\.+\s*:\s*(\d+)", int)
    if n != steps:
        raise ValueError(f"増分が未完了 {n}/{steps}")
    warnings = Counter(re.findall(r"\*\s+WARNING\s+\*\s*\n\s*\*\s*([^*\n]+?)\s*\*", log))
    return dict(
        steps=n,
        warnings=dict(warnings),
        solve_s=stat(r"Solve time [^\n]*?\(([\d.e+-]+) sec"),
        io_s=stat(r"IO-time [^\n]*?\(([\d.e+-]+) sec"),
        linear_s=stat(r"time in linear solver [^\n]*?\(([\d.e+-]+) sec"),
        iterations=stat(r"Total number of equilibrium iterations.*?:\s*(\d+)", int),
        reformations=stat(r"Total number of stiffness reformations.*?:\s*(\d+)", int),
    )


def contact_iterations(log, steps, interfaces):
    """FEBio は maxaug でもステップを終了するため、最後の拡張反復を個別に検算する。"""
    intervals = re.split(r"^-+\s+converged at time\s*:", log, flags=re.MULTILINE)[:-1]
    if len(intervals) != steps:
        raise ValueError("接触収束の増分数が一致しません")
    criteria = [(float(pair.findtext("tolerance")), float(pair.findtext("gaptol"))) for pair in interfaces]
    failures = []
    peak = 0
    maxima = [{"multiplier": 0.0, "gap_mm": 0.0} for _ in criteria]
    for i, block in enumerate(intervals, 1):
        last = block.rpartition("augmentation #")[2]
        count = re.match(r"\s*(\d+)", last)
        if not count:
            raise ValueError(f"増分 {i} の接触判定が欠落しています")
        peak = max(peak, int(count[1]))
        records = re.split(r"sliding interface #\s*(\d+)", last)
        if len(records) != 1 + len(criteria) * 2:
            raise ValueError(f"増分 {i} の接触面数が一致しません")
        for j, required in enumerate(criteria):
            if int(records[2 * j + 1]) != j + 1:
                raise ValueError("接触面の出力順が不正です")
            data = records[2 * j + 2]
            for k, (label, name) in enumerate([("D multiplier", "multiplier"), ("maximum gap", "gap_mm")]):
                pair = re.search(label + r"\s*:\s*(\S+)\s+(\S+)", data)
                if not pair or float(pair[2]) != required[k]:
                    raise ValueError(f"増分 {i} の接触許容値が入力と一致しません")
                actual = float(pair[1])
                if not math.isfinite(actual) or actual < 0:
                    raise ValueError("接触の残差が不正です")
                maxima[j][name] = max(maxima[j][name], actual)
                if actual > required[k]:
                    failures.append(dict(step=i, interface=j + 1, field=name, observed=actual, limit=required[k]))
    return dict(ok=not failures, max_iterations=peak, maxima=maxima, violations=failures)


def equilibrium_residual(log, times):
    """FESolidSolver2 の residual は自由度ごとの残差ベクトルの内積。最終反復を検査する。"""
    limit = 1e-5  # N。F07〜F09 では変位自由度だけを解く。
    records = list(re.finditer(r"^-+\s+converged at time\s*:\s*(\S+)", log, flags=re.MULTILINE))
    if len(records) != len(times) - 1:
        raise ValueError("平衡残差の時刻数が一致しません")
    peak = 0.0
    failed = []
    start = 0
    for i, record in enumerate(records, 1):
        if not math.isclose(float(record[1]), float(times[i]), rel_tol=5e-6, abs_tol=1e-12):
            raise ValueError("収束時刻が入力と一致しません")
        block = log[start : record.start()]
        start = record.end()
        residuals = re.findall(r"^\s*residual\s+\S+\s+(\S+)\s+\S+", block, flags=re.MULTILINE)
        if not residuals:
            raise ValueError(f"増分 {i} の平衡残差がありません")
        norm = math.sqrt(float(residuals[-1]))
        if not math.isfinite(norm):
            raise ValueError("平衡残差が非有限値です")
        peak = max(norm, peak)
        if norm > limit:
            failed.append(i)
    return dict(ok=not failed, max_norm_N=peak, tolerance_N=limit, failed_steps=failed)


def export(job, deck, fields, signals, checks, hdf5):
    import csv

    import numpy as np

    results = job / "results"
    results.mkdir(exist_ok=True)
    pip = deck.case.test in {"P01", "PIP-free", "IP-ROM"}
    t = deck.times if pip else deck.case.times
    first = "time_s" if deck.case.dynamic else "load_parameter"
    with (results / "series.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow([first, *signals])
        writer.writerows(zip(t, *signals.values(), strict=True))
    save(results / "checks.json", checks)
    if not hdf5:
        return
    import h5py

    with h5py.File(results / "fields.h5.tmp", "w") as h:
        h.attrs.update(
            schema_version=1,
            case_id=deck.case.key,
            source="FEBio XPLT 0x35",
            units="N mm s t",
            stress="Cauchy (MPa)",
            strain="Green-Lagrange",
            components="xx yy zz xy yz xz",
        )
        h.create_dataset(first, data=t)
        if pip:
            h.create_dataset("mandatory_state", data=deck.base_indices)
            h.create_dataset("angle_deg", data=deck.angles)
            if getattr(deck.case, "dip", False):
                h["pip_angle_deg"] = h["angle_deg"]
                h.create_dataset("dip_angle_deg", data=deck.dip_angles)
                h.create_dataset("dip_center_mm", data=deck.dip_centers)
            h.create_dataset("reference_nodes_mm", data=np.concatenate([p[0] for p in deck.pieces.values()]))
        for name, (xyz, ids, faces) in deck.pieces.items():
            g = h.create_group("mesh/" + name)
            if pip and name in deck.deformable:
                sheet = deck.deformable[name]
                xyz = sheet.reference[-len(ids) :].reshape(-1, 3)
                g.create_dataset("reference_layers_mm", data=sheet.reference)
                g.attrs["fiber_axis"] = ("none", "width", "length")[sheet.axis]
                if name == "sheath":
                    from .pip.sheath_metrics import REGIONS, partitions

                    g.attrs["fiber_axis"] = "mapped"
                    g.attrs["regions"] = REGIONS
                    g.create_dataset("region_weights", data=partitions(deck))
                    g.create_dataset("fiber_axes", data=deck.pulley_axes)
                    g.create_dataset("fiber_ksi_MPa", data=deck.pulley_ksi)
                    g.create_dataset("matrix_E_MPa", data=deck.pulley_e)
                    g.create_dataset("thickness_mm", data=deck.pulley_thickness)
            g.create_dataset("xyz_mm", data=xyz)
            g.create_dataset("node_id", data=ids)
            g.create_dataset("plane_faces", data=faces)
        for part_id, block in enumerate(deck.mesh.findall("Elements"), 1):
            nodes = [[int(v) for v in item.text.split(",")] for item in block]
            g = h["mesh/" + block.get("name")]
            g.attrs["domain_id"] = part_id
            g.attrs["type"] = block.get("type")
            g.create_dataset("element_id", data=[int(item.get("id")) for item in block])
            if block.get("type") in ("q4eas", "quad4"):
                g.attrs["reference_thickness_mm"] = float(deck.domains[part_id - 1].findtext("shell_thickness"))
            g.create_dataset("connectivity", data=np.array(nodes))
        for i, surf in enumerate(deck.mesh.findall("Surface"), 1):
            ds = h.create_dataset(f"surfaces/{i}", data=[[int(v) for v in q.text.split(",")] for q in surf])
            ds.attrs["name"] = surf.get("name")
            contact = deck.contact[(i - 1) // 2]
            role = "primary" if i % 2 else "secondary"
            ds.attrs["interface"] = contact.get("name")
            ds.attrs["role"] = role
            ds.attrs["shell_bottom"] = bool(int(contact.findtext("shell_bottom_" + role, "0")))
            ds.attrs["mu"] = float(contact.findtext("fric_coeff", "0"))
            ds.attrs["vreg_mm_s"] = float(contact.findtext("fs_vreg", "0"))
        for (name, idx), a in fields.items():
            h.create_dataset(f"fields/{name}/{idx}", data=a, chunks=(1, *a.shape[1:]), compression="lzf")
        if pip:
            from .contact_metrics import axial_fields
            from .pip.mechanics import history as pip_history
            from .pip.mechanics import surface_strain
            from .pip.metrics import through_forces
            from .solid import Solid

            h.attrs["strain"] = "derived material line strain = length / initial length - 1"
            for name, grid in pip_history(deck, fields).items():
                i = list(deck.pieces).index(name) + 1
                if name == "sheath":
                    # 斜走と交差を長軸線維と見なさない。部位別の伸びは series に保存。
                    continue
                transverse = deck.sheets[name].axis == 1
                stress, strain = axial_fields(Solid(grid, None), "sheath" if transverse else name, fields["stress", i])
                g = h.create_group("derived/" + name)
                g.attrs["material_direction"] = "width" if transverse else "length"
                g.attrs["axes"] = "time,layer,row,column"
                g.create_dataset("axial_cauchy_MPa", data=stress, compression="lzf")
                g.create_dataset("material_line_strain", data=strain, compression="lzf")
                if name == "a3":
                    surface = g.create_dataset(
                        "circumferential_strain", data=surface_strain(grid[:, [0, -1]]), compression="lzf"
                    )
                    surface.attrs["axes"] = "time,face,row,column"
                    surface.attrs["face_order"] = "outside,inside"
                if name == "fdp":
                    push = g.create_dataset(
                        "inward_contact_N", data=through_forces(deck.sheets[name], fields, grid), compression="lzf"
                    )
                    push.attrs["axes"] = "time,face,row,column"
                    push.attrs["face_order"] = "dorsal,volar" if "sheath" in deck.sheets else "FDS,A3"
            for key, values in signals.items():
                h.create_dataset("series/" + key, data=values)
        if deck.case.test == "F09":
            from .contact_metrics import axial_fields, body_history

            for i, (part, shell) in enumerate(body_history(deck, fields).items(), 1):
                stress, strain = axial_fields(shell, part, fields["stress", i].astype(float))
                g = h.create_group("derived/" + part)
                g.attrs["material_direction"] = "width" if part == "sheath" else "length"
                g.attrs["axes"] = "time,layer,row,column" if stress.ndim == 4 else "time,row,column"
                g.create_dataset("axial_cauchy_MPa", data=stress, compression="lzf")
                g.create_dataset("material_line_strain", data=strain, compression="lzf")
    _publish(results / "fields.h5.tmp", results / "fields.h5")


@dataclass
class Trial:
    row: dict
    deck: Deck
    fields: dict | None = None
    series: dict | None = None
    checks: dict | None = None
    normal_bounds: list | None = None


def read_trial(job, c, meta) -> Trial:
    """入力・一次出力を検証し、同じデータを CSV、HDF5、再生画面に渡す。"""
    from . import xplt
    from .metrics import check_deck

    row = {
        "id": c.key,
        "test": c.test,
        "variant": c.variant,
        "level": c.level,
        "elements": meta["elements"],
        "input_sha256": meta["input_sha256"],
        "status": "failed",
    }
    if worker.digest(job / "input/model.feb") != meta["input_sha256"]:
        raise ValueError("入力のハッシュ不一致")
    deck = make_deck(c)
    pip = c.test in {"P01", "PIP-free", "IP-ROM"}
    if pip and (
        meta.get("units") != ["N", "mm", "s", "t"] or meta["elements"] != deck.ne or meta.get("nodes") != deck.n
    ):
        raise ValueError(f"{c.test} の単位またはメッシュ数が一致しません")
    if pip:
        row["nodes"] = deck.n
    if (job / "input/model.feb").read_bytes() != deck.xml():
        raise ValueError("入力と検査器のモデル版が一致しません")
    info = json.loads((job / "worker.json").read_text(encoding="utf-8"))
    raw = job / "raw"
    row.update(
        threads=info["threads"],
        process_s=info["process_s"],
        peak_rss_bytes=info["peak_rss_bytes"],
        solver=info["linear_solver"],
        binary_sha256=info.get("binary_sha256", info["exe_sha256"]),
        contact_patch_sha256=info.get("contact_patch_sha256"),
        libraries=info.get("libraries"),
        system=info["system"],
    )
    for key in (
        "visibility_patch_sha256",
        "visibility_header_sha256",
        "contact16_patch_sha256",
        "quadrature_patch_sha256",
        "lattice_patch_sha256",
        "section_patch_sha256",
        "section_header_sha256",
        "paired_patch_sha256",
        "variation_patch_sha256",
        "variation_header_sha256",
        "compression_patch_sha256",
        "distortion_patch_sha256",
        "precision_patch_sha256",
        "trace_patch_sha256",
    ):
        if key in info:
            row[key] = info[key]
    if (job / "launch.json").is_file():
        row["elapsed_s"] = json.loads((job / "launch.json").read_text("utf8"))["elapsed_s"]
    for name in ("console.txt", "solve.log", "solve.xplt"):
        if name in info["files"] and worker.digest(raw / name) != info["files"][name]:
            raise ValueError(f"{name} のハッシュ不一致")
    log = (raw / "solve.log").read_text(encoding="utf-8", errors="replace")
    if pip:
        # 最終の失敗を再試行として数えない。未完了条件にも実測の計算規模を残す。
        row.update(
            retries=log.count("Retrying time step."),
            peak_equations=max(map(int, re.findall(r"Nr of equations\s*\.+\s*:\s*(\d+)", log)), default=None),
            raw_bytes=sum(
                (raw / name).stat().st_size
                for name in ("console.txt", "solve.log", "solve.xplt")
                if name in info["files"]
            ),
            worker_s=info.get("worker_s"),
            registration_sha256=meta.get("registration_sha256"),
            xplt_sha256=info["files"].get("solve.xplt"),
        )
    if info["returncode"] or info["linear_solver"] != "pardiso":
        row["reason"] = (
            "timeout" if info.get("timeout") else f"solver={info['linear_solver']}, exit={info['returncode']}"
        )
        failures = re.findall(r"failed to converge at time : (\S+)", log)
        if failures:
            row["failed_at"] = float(failures[-1])
        if c.test == "P01":
            import numpy as np

            converged = re.findall(r"^-+\s+converged at time\s*:\s*(\S+)", log, flags=re.MULTILINE)
            row["steps"] = len(converged)
            if converged:
                row["last_time"] = float(converged[-1])
                row["last_angle_deg"] = float(np.interp(row["last_time"], c.times, c.angles))
                row["last_phase"] = (
                    "preload"
                    if row["last_time"] <= c.times[c.preload]
                    else "flexion"
                    if row["last_time"] <= c.times[c.angles.argmax()]
                    else "extension"
                )
                if "solve.xplt" in info["files"]:
                    from .pip.metrics import interrupted

                    try:
                        row["last_geometry"] = interrupted(deck, raw / "solve.xplt", list(map(float, converged)))
                    except (OSError, ValueError, KeyError) as exc:
                        row["last_geometry_unavailable"] = str(exc)
        diagnostic = re.findall(r"\*\s+ERROR\s+\*\s*\n\s*\*\s*([^*\n]+?)\s*\*", log)
        if diagnostic:
            row["reason"] += ": " + diagnostic[-1]
        return Trial(row, deck)
    if set(info["files"]) != {"console.txt", "solve.log", "solve.xplt"}:
        raise ValueError("一次出力が欠落")
    times = c.times
    if pip:
        if c.test == "P01":
            from .pip.metrics import analyse
            from .pip.pressure import verify_rules

            verify_rules(deck, log)
        elif c.test == "IP-ROM":
            from .pip.wide_study import analyse
        else:
            from .pip.drive import analyse
        times, indices = xplt.state_times(raw / "solve.xplt", times)
        deck.set_steps(times, indices)
        row["extra_steps"] = len(times) - len(c.times)
        check_deck = analyse
    row.update(log_stats(log, len(times) - 1))
    fields = xplt.read(raw / "solve.xplt", times, deck=deck)
    values, checks, series = check_deck(deck, fields)
    if len(deck.contact) and not pip:
        result = contact_iterations(log, row["steps"], deck.contact)
        checks["contact_iterations"] = result
        row["max_contact_iterations"] = result["max_iterations"]
        row["unconverged_contact_steps"] = len({v["step"] for v in result["violations"]})
    if pip or c.test in {"F07", "F08", "F09"}:
        checks["final_equilibrium"] = equilibrium_residual(log, times)
        row["peak_equilibrium_norm_N"] = checks["final_equilibrium"]["max_norm_N"]
    row["metrics"] = values
    if c.dynamic:
        row["physical_s"] = float(c.times[-1])
        for key in ("solve", "process", "elapsed"):
            seconds = row.get(key + "_s")
            if seconds:
                row[key + "_rtf"] = row["physical_s"] / seconds
    row["violations"] = [k for k, v in checks.items() if not v["ok"]]
    row["status"] = "rejected" if row["violations"] else "completed"
    trial = Trial(row, deck, fields, series, checks)
    if c.test == "P01":
        from .pip import normal

        if normal.enabled(job, c):
            trial.normal_bounds = normal.inspect_trial(trial)
    return trial


def inspect_one(job, c, meta, *, hdf5=False):
    trial = read_trial(job, c, meta)
    if trial.fields is not None:
        export(job, trial.deck, trial.fields, trial.series, trial.checks, hdf5)
    return trial.row


def inspect(root: Path, *, hdf5=False):
    from .metrics import cross_checks

    rows = []
    for job, c, meta in batches(root):
        try:
            row = inspect_one(job, c, meta, hdf5=hdf5)
        except (ValueError, OSError, KeyError, IndexError, TypeError, ZeroDivisionError) as e:
            row = {
                "id": c.key,
                "test": c.test,
                "level": c.level,
                "variant": c.variant,
                "status": "failed",
                "reason": str(e),
            }
        if row["status"] != "completed":
            print(row["id"], row["status"], row.get("reason", row.get("violations")))
        rows.append(row)
    cross = cross_checks(rows)
    counts = Counter(r["status"] for r in rows)
    success = all(r["status"] == "completed" for r in rows) and all(item["ok"] for item in cross.values())
    if any(row["test"] == "F06" for row in rows) and len({r["level"] for r in rows if r["test"] == "F06"}) < 3:
        print("F06 の厚さ方向 2/4/8 層の収束判定には --level all が必要です。")
    full = {r["id"] for r in rows} == {
        Case(f, v, i).key for f in VARIANTS if f != "speed" for v in VARIANTS[f] for i in range(3)
    }
    report = {
        "format": 1,
        "ok": success,
        "counts": dict(counts),
        "full_m0_m1": full,
        "cross_checks": cross,
        "jobs": rows,
    }
    save(root / "report.json", report)
    print(root / "report.json", dict(counts), "PASS" if success else "FAIL")
    return success


def history_difference(first, second):
    """同じ増分の全観測量を比較する。非接触時の未定義値と数値ゼロを区別する。"""
    import numpy as np

    if first.keys() != second.keys():
        raise ValueError("時系列の項目が異なります")
    errors = {}
    for key, values in first.items():
        a, b = np.asarray(values, float), np.asarray(second[key], float)
        if a.shape != b.shape or a.ndim != 1 or np.isinf(a).any() or np.isinf(b).any():
            raise ValueError(f"時系列の寸法または値が不正です {key}")
        common = np.isfinite(a) & np.isfinite(b)
        delta = np.abs(a[common] - b[common])
        mismatch = np.isfinite(a) ^ np.isfinite(b)
        mismatch[common] = delta > 1e-7 + 1e-4 * abs(b[common])
        errors[key] = dict(
            max_abs_diff=float(delta.max(initial=0)),
            unmatched=int(np.sum(np.isfinite(a) ^ np.isfinite(b))),
            failed_steps=np.flatnonzero(mismatch).tolist(),
        )
    return errors


def compare(first: Path, second: Path, out: Path, *, history=False) -> bool:
    """同一入力の観測量だけを比較。速度と数値の一致は別に扱う。"""
    import numpy as np

    if out.exists():
        raise FileExistsError(f"既存の比較を上書きしません {out}")

    def load(root):
        report = json.loads((root / "report.json").read_text("utf8"))
        if not report["ok"] or not report["jobs"]:
            raise ValueError(f"未合格の結果は比較できません {root}")
        return {r["id"]: r for r in report["jobs"]}

    a, b = load(first), load(second)
    if a.keys() != b.keys():
        raise ValueError("two different sets of cases")
    if history:
        inputs = [{c.key: (job, c, meta) for job, c, meta in batches(root)} for root in (first, second)]
        if any(jobs.keys() != a.keys() for jobs in inputs):
            raise ValueError("時系列の試験と検査済み試験が異なります")
    changes = {}
    passed = True
    for key, left in a.items():
        right = b[key]
        if left["input_sha256"] != right["input_sha256"] or left["metrics"].keys() != right["metrics"].keys():
            raise ValueError(f"{key}: 入力または出力量が異なります")
        delta = {}
        for name, x in left["metrics"].items():
            y = right["metrics"][name]
            if np.shape(x) != np.shape(y):
                raise ValueError(f"{key}: 異なる配列形状 {name}")
            delta[name] = float(np.max(np.abs(np.subtract(x, y))))
            if not np.allclose(x, y, atol=1e-7, rtol=1e-4):
                passed = False
        changes[key] = {"max_abs_diff": delta, "solve_seconds": [left["solve_s"], right["solve_s"]]}
        if history:
            signals = []
            for group in inputs:
                trial = read_trial(*group[key])
                if trial.row["status"] != "completed" or trial.row["input_sha256"] != left["input_sha256"]:
                    raise ValueError(f"一次出力の再検査が不合格です {key}")
                signals.append(trial.series)
                del trial
            errors = history_difference(*signals)
            changes[key]["series"] = errors
            if any(v["failed_steps"] for v in errors.values()):
                passed = False
    save(out, {"ok": passed, "rtol": 1e-4, "atol": 1e-7, "history": history, "jobs": changes})
    print(out, len(changes), "PASS" if passed else "FAIL")
    return passed
