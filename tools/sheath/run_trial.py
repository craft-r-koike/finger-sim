"""WSL/Ubuntu 上で、専用の FEBio プラグインを当該試行に限って使用する。"""

import argparse
import json
import shlex
import tempfile
from pathlib import Path

from fingersim.fem import worker


def run(path, plugin, engine, threads, timeout):
    params = json.loads((path / "case.json").read_bytes())
    profile = params.get("extended_profile", False)
    exe = engine.resolve()
    if not exe.is_file() or (profile and (plugin is None or not plugin.is_file())):
        raise FileNotFoundError("FEBio R5 または profile.so がありません")
    with tempfile.TemporaryDirectory(prefix="sheath-") as tmp:
        driver = Path(tmp) / "launch"
        line = "exec " + shlex.quote(str(exe))
        if profile:
            line += " -import " + shlex.quote(str(plugin.resolve()))
        driver.write_text("#!/bin/sh\n" + line + ' "$@"\n', encoding="utf8")
        driver.chmod(0o700)
        worker.run_one(path, str(driver), threads, timeout)
    target = path / "worker.json"
    rec = json.loads(target.read_bytes())
    base = exe.parent
    rec.update(
        solver_path=str(exe),
        binary_sha256=worker.digest(base / "bin/febio4"),
        contact_patch_sha256=worker.digest(base / "febio-4.13-contact.patch"),
        libraries={lib.name: worker.digest(lib) for lib in (base / "lib").glob("*.so")},
    )
    if profile:
        rec["profile_sha256"] = worker.digest(plugin)
        rec["profile_source_sha256"] = worker.digest(Path(__file__).with_name("profile.cpp"))
    target.write_text(json.dumps(rec, indent=2), encoding="utf8")
    print(path, rec["returncode"], rec["process_s"])
    if rec["returncode"]:
        print((path / "raw/console.txt").read_text(errors="replace")[-1000:])
    return rec["returncode"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", type=Path)
    ap.add_argument("--plugin", type=Path)
    ap.add_argument("--engine", type=Path, default=Path.home() / ".local/opt/fingersim/febio-4.13-contact-r5/run")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=10800)
    raise SystemExit(run(**vars(ap.parse_args())))
