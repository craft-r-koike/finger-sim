"""別積分の検算。保存変位と独立な体積積分、仮想仕事、荷重、増分の再計算を照合する。"""

import argparse
import json
from pathlib import Path

import numpy as np
from flex import System, input_at

from fingersim.fem import jobs, worker
from fingersim.fem.pip.sheath_metrics import material_state
from fingersim.fem.pip.wide import WideCase, WideDeck


def check(path):
    report = json.loads((path / "summary.json").read_bytes())
    params = report["solver_settings"]
    if report["status"] != "diagnostic":
        raise ValueError("補助計算の出力が必要です")
    d = WideDeck(WideCase(sheath="full", duration=0.18, steps=60))
    if (path / "reference.feb").read_bytes() != d.xml() or worker.digest(path / "states.npz") != report[
        "states_sha256"
    ]:
        raise ValueError("入力または保存データが不一致です")
    s = System(d, params["penalty"], not params["volume_contact"])
    with np.load(path / "states.npz") as f:
        q = f["unknowns"]
        t = f["time_s"]
        u = f["displacement_mm"]
    dt = report["dt_s"]
    np.testing.assert_allclose(t, np.arange(len(t)) * dt, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(q[0], s.q0)
    loads = input_at(d, t, params["hold_ms"] * 0.001)
    indices = sorted(set([1, len(t) // 3, 2 * len(t) // 3, len(t) - 1]))
    max_energy = max_virtual = max_node = max_replay = 0.0
    for i in indices:
        x, P = s.pose(q[i], True)
        max_node = max(max_node, float(abs(x - u[i] - s.x0).max()))
        W, F = s.material(x, False)
        Du = u[i][s.conn].transpose(0, 2, 1)[:, None]
        gradients = np.eye(3) + Du @ s.G
        E = s.prop[:, 0] * 2.6
        k = s.prop[:, [2, 6]]
        axis = np.stack([s.prop[:, 3:6], s.prop[:, 7:10]], axis=1)
        _, energy, _ = material_state(gradients, axis, E, k)
        cell = (energy * s.vol).sum(1)
        max_energy = max(max_energy, float(abs(cell - s.state[:, 0]).max()), abs(float(cell.sum() - W)))
        # 全自由節点および骨回転を含む変分に対する中心差分
        direction = np.random.default_rng(i).standard_normal(s.nq)
        direction[-3:-1] *= 0.025
        eps = 1.0e-7
        work = F.ravel() @ (P @ direction)
        finite = (
            s.material(s.pose(q[i] + eps * direction), False)[0] - s.material(s.pose(q[i] - eps * direction), False)[0]
        ) / (2 * eps)
        max_virtual = max(max_virtual, float(abs(work - finite) / max(1, abs(work))))
        predict = i > params["predict_after"]
        limit = params["corrections"] if predict else 4
        # 保存された前2状態だけから、同じ時刻の解を再生成する。
        predicted, _ = s.step(q[i - 1], q[max(0, i - 2)], dt, loads[i], limit, predict)
        max_replay = max(max_replay, float(abs(s.pose(predicted) - x).max()))
    info = dict(
        steps=indices,
        energy_error_N_mm=max_energy,
        virtual_work_relative_error=max_virtual,
        coordinate_error_mm=max_node,
        step_replay_error_mm=max_replay,
    )
    ok = bool(
        np.isfinite(list(info.values())[1:]).all()
        and max_energy < 1e-7
        and max_virtual < 1e-5
        and max_node < 1e-9
        and max_replay < 1e-5
    )
    jobs.save(path / "numerical-check.json", dict(**info, ok=ok))
    print(info, ok)
    return ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    raise SystemExit(0 if check(parser.parse_args().directory) else 1)
