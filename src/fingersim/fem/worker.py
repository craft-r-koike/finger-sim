"""外部依存なしの実行ワーカー。WSL では作業を Linux 側で行い、一次出力だけを戻す。"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


# FEBio 4.13 で反転した要素を記録する診断専用の設定。解法・許容値は指定しない。
JACOBIAN_LOG = b'<?xml version="1.0"?>\n<febio_config version="3.0">\n<output_negative_jacobians>-1</output_negative_jacobians>\n</febio_config>\n'


def solve(exe: str, directory: Path, threads: int, timeout: float, *, log_inversions: bool = False) -> dict:
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), MKL_DYNAMIC="FALSE")
    start = time.monotonic()
    stats = {"system": platform.platform(), "threads": threads, "peak_rss_bytes": None}
    # このモジュールは一試行につき一プロセス。Linux の子の最大 RSS が他の試行を含まない。
    with tempfile.TemporaryDirectory(prefix="fem-") as scratch:
        tmp = Path(scratch)
        shutil.copyfile(directory / "input/model.feb", tmp / "model.feb")
        command = [exe, "-i", "model.feb", "-o", "solve.log", "-p", "solve.xplt", "-nosplash"]
        if log_inversions:
            config = tmp / "negative-jacobians.xml"
            config.write_bytes(JACOBIAN_LOG)
            command.extend(["-config", config.name])
            stats["jacobian_log_config_sha256"] = digest(config)
        before = time.monotonic()
        with (tmp / "console.txt").open("wb") as out:
            try:
                result = subprocess.run(
                    command,
                    cwd=tmp,
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    env=env,
                    timeout=timeout,
                    check=False,
                )
                stats["returncode"] = result.returncode
            except subprocess.TimeoutExpired:
                stats["returncode"] = -1
                stats["timeout"] = True
        stats["process_s"] = time.monotonic() - before
        if sys.platform.startswith("linux"):
            import resource

            stats["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024
        raw = directory / "raw"
        raw.mkdir(exist_ok=False)
        for name in ("console.txt", "solve.log", "solve.xplt"):
            if (tmp / name).is_file():
                shutil.copyfile(tmp / name, raw / name)
        stats["files"] = {p.name: digest(p) for p in raw.iterdir()}
    stats["exe"] = exe
    stats["exe_sha256"] = digest(Path(exe))
    resolved = Path(exe).resolve()
    base = resolved.parent
    if resolved.name == "run" and (base / "bin/febio4").is_file():
        stats["binary_sha256"] = digest(base / "bin/febio4")
    if base.name == "bin":
        base = base.parent
    patch = base / "febio-4.13-contact.patch"
    if patch.is_file():
        stats["contact_patch_sha256"] = digest(patch)
        stats["libraries"] = {lib.name: digest(lib) for lib in (base / "lib").glob("*.so")}
    for name in (
        "visibility",
        "contact16",
        "quadrature",
        "lattice",
        "section",
        "paired",
        "variation",
        "compression",
        "distortion",
        "precision",
        "trace",
    ):
        extra = base / f"febio-4.13-{name}.patch"
        if extra.is_file():
            stats[name + "_patch_sha256"] = digest(extra)
    for name in ("section", "variation", "visibility"):
        header = base / f"febio-4.13-{name}.hpp"
        if header.is_file():
            stats[name + "_header_sha256"] = digest(header)
    stats["worker_s"] = time.monotonic() - start
    return stats


def run_one(directory: Path, solver: str, threads: int, timeout: float, *, log_inversions: bool = False):
    if not 1 <= threads <= 64 or not 0 < timeout <= 86400:
        raise ValueError("invalid threads or timeout")
    if solver in {"wsl-local", "wsl-contact-r5"}:
        name = "febio-4.13" if solver == "wsl-local" else "febio-4.13-contact-r5"
        solver = str(Path.home() / ".local/opt/fingersim" / name / "run")
    exe = shutil.which(solver)
    if not exe:
        raise FileNotFoundError(f"FEBio 4.13 が見つかりません ({solver})")
    meta = json.loads((directory / "case.json").read_text(encoding="utf-8"))
    if digest(directory / "input/model.feb") != meta["input_sha256"]:
        raise ValueError("FEBio 入力のハッシュが一致しません")
    if (directory / "raw").exists():
        raise FileExistsError(f"出力済みの試行です {directory}")
    stats = solve(str(Path(exe).absolute()), directory, threads, timeout, log_inversions=log_inversions)
    console = (directory / "raw/console.txt").read_text(encoding="utf-8", errors="replace")
    match = re.search(r"Default linear solver:\s*(\S+)", console)
    stats["linear_solver"] = match[1] if match else None
    (directory / "worker.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


def _children(folder: Path, filename: str, key: str):
    doc = json.loads((folder / filename).read_text("utf8"))
    names = doc.get(key)
    if doc.get("format") != 1 or not isinstance(names, list) or not names:
        raise ValueError(f"invalid {filename}")
    unique = set()
    for name in names:
        if not isinstance(name, str) or not re.fullmatch("[a-zA-Z0-9-]+", name) or name in unique:
            raise ValueError(f"invalid batch entry: {name}")
        unique.add(name)
        path = folder / name
        if path.resolve().parent != folder.resolve() or path.is_symlink():
            raise ValueError(f"invalid batch directory: {path}")
        yield path


def prepared_batches(root: Path):
    """全試行のファイルを先に照合する。出力済みの計算とは混ぜない。"""
    folders = list(_children(root, "study-input.json", "batches")) if (root / "study-input.json").exists() else [root]
    groups = []
    for folder in folders:
        jobs = list(_children(folder, "batch.json", "jobs"))
        if (folder / "execution.json").exists():
            raise FileExistsError(folder)
        for job in jobs:
            for output in ("raw", "worker.json", "launch.json"):
                if (job / output).exists() or (job / output).is_symlink():
                    raise FileExistsError(job / output)
            meta = json.loads((job / "case.json").read_text("utf8"))
            if meta.get("format") != 1 or digest(job / "input/model.feb") != meta.get("input_sha256"):
                raise ValueError(f"invalid input: {job}")
        groups.append((folder, jobs))
    return groups


def run_batch(root: Path, solver: str, threads: int, timeout: float):
    """Linux 計算機用。個々に独立したプロセスで計測し、数値検査は入力を作った側で行う。"""
    if not 1 <= threads <= 64 or not 0 < timeout <= 86400:
        raise ValueError("invalid threads or timeout")
    ok = True
    for folder, jobs in prepared_batches(root):
        start = time.monotonic()
        for job in jobs:
            before = time.monotonic()
            subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), str(job), solver, str(threads), str(timeout)],
                stdin=subprocess.DEVNULL,
                check=True,
            )
            elapsed = time.monotonic() - before
            meta = json.loads((job / "worker.json").read_text("utf8"))
            (job / "launch.json").write_text(
                json.dumps(dict(elapsed_s=elapsed, host=platform.system())), encoding="utf8"
            )
            print(f"{folder.name}/{job.name} solver exit={meta['returncode']} {elapsed:.3f}s", flush=True)
            ok = ok and meta["returncode"] == 0
        (folder / "execution.json").write_text(
            json.dumps(dict(elapsed_s=time.monotonic() - start, threads=threads)), encoding="utf8"
        )
    return ok


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--batch", action="store_true")
    options.add_argument(
        "--log-inversions", action="store_true", help="診断用。負のヤコビアンを生じた要素と積分点を記録"
    )
    parser.add_argument("directory", type=Path)
    parser.add_argument("solver")
    parser.add_argument("threads", type=int)
    parser.add_argument("timeout", type=float)
    args = parser.parse_args()
    if args.batch:
        sys.exit(int(not run_batch(args.directory, args.solver, args.threads, args.timeout)))
    run_one(args.directory, args.solver, args.threads, args.timeout, log_inversions=args.log_inversions)
