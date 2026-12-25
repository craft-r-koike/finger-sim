"""陽解法の安定性の判定（線形化した系の固有値から）。

モデルの組み立て時（:mod:`fingersim.model.build` の積分器の選択）と、実行中の診断
（:func:`fingersim.sim.diagnostics.stiffness_margin`）の両方がここを使う。判定基準を 1 か所にまとめるためのモジュールで、
MuJoCo には依存しない。

線形化した系は 1 階の形 d/dt [q, v] = A [q, v]、A = [[0, I], [-M⁻¹K, -M⁻¹C]] で扱う（K: 剛性、C: 減衰）。
このモデルで刻み幅を決めるのは振動（虚部の大きい固有値）ではなく、軽い結節点（0.5 g）に付く索の減衰が作る
速い実固有値（時定数 45 µs 前後）で、無減衰の最高振動数 ω_max だけを見ると安定限界を見誤る。
"""

from __future__ import annotations

import numpy as np

#: RK4 の安定領域が左半平面で原点から最も近い距離（角度 120° 付近で 2.62。実軸上は 2.785、虚軸上は 2√2）。
#: |λ|×dt がこれ以下なら、固有値の向きによらず安定。表示用の目安で、判定そのものは :func:`rk4_stable` で行う。
RK4_RADIUS = 2.6
#: 剛性を陽的に扱う 1 段法（MuJoCo の Euler / implicitfast）を信用できる |λ|×dt の上限。
#: 線形の安定限界は 2 だが、1 を超えると速いモードが 1 ステップごとに符号を変えながら減衰するようになり、
#: 引っ張り専用の索が「張る / たるむ」を毎ステップ行き来して平均張力がずれる。全組織モデルでの実測:
#: 1.10 では RK4 の参照解と一致、1.33 では姿勢は 0.03° 以内でも張力が 10〜40 % ずれ、1.55 で姿勢も 0.2〜0.4° ずれる。
ONE_STEP_LIMIT = 1.2

#: 陽的に扱う部分がある積分器。値は「関節の粘性も陽的に積分するか」。
#: RK4 は全てを陽的に積分する。Euler と implicitfast は関節の粘性（dof damping）を陰的に扱うが、
#: 索（腱）の剛性は陽的。discrete と implicit は剛性も陰的に扱うので、ここには入らない（線形には無条件安定）。
EXPLICIT_JOINT_DAMPING = {"RK4": True, "Euler": False, "implicitfast": False}


def first_order_eigenvalues(minv: np.ndarray, stiff: np.ndarray, damp: np.ndarray) -> np.ndarray:
    """A = [[0, I], [-M⁻¹K, -M⁻¹C]] の固有値 [1/s]。

    K も C も半正定値なので実部は理論上 0 以下。ばねの無い関節が作る重複した 0 固有値は、数値的には
    ±1e-4 /s 程度の実部を持って出てくるので 0 以下に切り詰める（残すと増幅率が 1 をわずかに超えて見える）。
    """
    nv = minv.shape[0]
    if nv == 0:
        return np.zeros(0, dtype=complex)
    system = np.block([[np.zeros((nv, nv)), np.eye(nv)], [-minv @ stiff, -minv @ damp]])
    lam = np.linalg.eigvals(system).astype(complex)
    return np.where(lam.real > 0.0, 1j * lam.imag, lam)


def rk4_amplification(z: np.ndarray) -> float:
    """4 次ルンゲ・クッタの増幅率 |R(z)| の最大値（z = λ×dt）。1 以下なら、そのモードは発散しない。"""
    if z.size == 0:
        return 0.0
    return float(np.max(np.abs(1.0 + z * (1.0 + z / 2.0 * (1.0 + z / 3.0 * (1.0 + z / 4.0))))))


def rk4_stable(lam: np.ndarray, dt: float, safety: float = 1.0) -> bool:
    """全ての固有値 λ について、z = s×λ×dt が 0 < s <= ``safety`` の範囲でずっと RK4 の安定領域にあるか。

    安定領域は虚軸の近くで外へ張り出している（|z| が 3 近くまで）。安全率を掛けた 1 点だけを調べると、
    その張り出しにたまたま入った固有値を「余裕あり」と見誤るので、原点からの線分全体で確かめる。
    """
    return all(rk4_amplification(s * lam * dt) <= 1.0 + 1e-9 for s in np.linspace(safety / 8.0, safety, 8))


def one_step_violation(lam: np.ndarray, dt: float) -> tuple[str, float, float] | None:
    """剛性を陽的に扱う 1 段法（Euler / implicitfast）を信用できない理由。信用できれば None。

    ``lam`` は関節の粘性を除いた系の固有値（それらの積分器は関節の粘性を陰的に扱う）。条件は 2 つ:

    * 全ての固有値で |λ|×dt <= :data:`ONE_STEP_LIMIT`（実測に基づく。上の定数の説明を参照）
      → 破れていれば ``("rate", 最大の |λ|×dt, 0.0)``
    * 振動するモード（固有振動数 ω、減衰比 ζ）について、減衰を陽的に扱う半陰的オイラーの線形の安定条件
      (ω dt)² + 4 ζ (ω dt) < 4 → 破れていれば ``("damped_mode", そのモードの ω×dt, ζ)``

    2 つ目は線形の条件で、引っ張り専用の索では減衰力に上限があるため、破れていても発散せずに済むことがある
    （減衰比が 1 に近いモードで、実行は参照解と一致した例がある）。それでも安全側に倒して知らせる。
    """
    if lam.size == 0:
        return None
    w = np.abs(lam) * dt
    if float(np.max(w)) > ONE_STEP_LIMIT:
        return "rate", float(np.max(w)), 0.0
    zeta = -lam.real / np.maximum(np.abs(lam), 1e-300)
    oscillatory = np.abs(lam.imag) > 1e-9 * np.maximum(np.abs(lam), 1e-300)
    excess = np.where(oscillatory, w * w + 4.0 * zeta * w, -np.inf)
    worst = int(np.argmax(excess))
    if excess[worst] >= 4.0:
        return "damped_mode", float(w[worst]), float(zeta[worst])
    return None


def one_step_reliable(lam: np.ndarray, dt: float) -> bool:
    """剛性を陽的に扱う 1 段法（Euler / implicitfast）を、この刻み幅で信用できるか（:func:`one_step_violation`）。"""
    return one_step_violation(lam, dt) is None
