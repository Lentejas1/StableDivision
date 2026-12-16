"""
Statistical analysis of hyperplane optimisation minima.

Performs ``N`` independent runs of
:meth:`Polynomial.find_minimizing_hyperplane` over random seeds,
classifies each resulting normal vector by its rounded integer factor
key, and produces:

- A distribution table (count, percentage, mean/std loss, std of integer coefficients).
- A 3D scatter plot of the normal vectors on :math:`S^2` coloured by factor.
- Loss trajectories (individual + median per factor).
- A histogram of final losses per factor.

Output figures are saved to ``minima_distribution.png``,
``loss_trajectories.png``, and ``loss_histogram.png``.
"""

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
from tensor import SymmetricTensor
from polynomial import Polynomial


def best_int_normal(n):
    r"""Convert a floating-point normal vector to approximate integer ratios
    using :class:`fractions.Fraction` with ``limit_denominator(20)``.

    If the resulting integers exceed 50, a fallback min-abs scaling is used
    to avoid overflow in display.  The result is sign-canonicalised so that
    the first non‑zero variable coefficient (x₁, x₂, …) is positive.

    .. math::

        n_{\text{int}} = \argmin_{r \in \mathbb{Z}^n} \|n/\|n\| - r/\|r\|\|
    """
    from math import lcm
    from fractions import Fraction
    a = np.asarray(n, dtype=float)
    nz = np.where(np.abs(a) > 1e-10)[0]
    if len(nz) == 0:
        return None
    ref = nz[0]
    ratios = [a[i] / a[ref] for i in range(len(a))]
    fracs = []
    for r in ratios:
        if abs(r) < 1e-10:
            fracs.append(Fraction(0, 1))
        else:
            fracs.append(Fraction(r).limit_denominator(20))
    denoms = [f.denominator for f in fracs if f.numerator != 0]
    cd = 1
    for d in denoms:
        cd = lcm(cd, d)
    result = np.array([f.numerator * cd // f.denominator for f in fracs])
    if np.max(np.abs(result)) > 50:
        abs_vals = np.abs(a)
        mask = abs_vals > 0.1
        if not np.any(mask):
            return None
        scale = np.min(abs_vals[mask])
        result = np.round(a / scale).astype(int)

    # Sign-canonicalise: make first non‑zero entry (starting from x₀) positive
    for i in range(len(result)):
        if result[i] != 0:
            if result[i] < 0:
                result = -result
            break
    return result


def normal_to_str(n):
    r"""Render an integer normal vector as a LaTeX factor string.

    Example: ``(4, 2, -5)`` → ``"$2x_1-5x_2+4x_0$"``.
    """
    parts = []
    for i in range(1, len(n)):
        coeff = n[i]
        if coeff != 0:
            sgn = '+' if coeff > 0 else '-'
            if not parts:
                sgn = '' if coeff > 0 else '-'
            val = '' if abs(coeff) == 1 else str(abs(coeff))
            parts.append(f"{sgn}{val}x_{i}")
    if n[0] != 0:
        sgn = '+' if n[0] > 0 else '-'
        if not parts:
            sgn = '' if n[0] > 0 else '-'
        val = '' if abs(n[0]) == 1 else str(abs(n[0]))
        parts.append(f"{sgn}{val}x_0")
    if not parts:
        return "$0$"
    return "$" + "".join(parts) + "$"


def factor_key(n):
    """Return a string key identifying the factor class of a normal vector.

    The key is produced by rounding *n* to integers via
    :func:`best_int_normal` and then formatting via :func:`normal_to_str`,
    which yields a LaTeX math string such as ``\"$-2x_1+4x_0$\"``.
    Degenerate normals are labelled ``\"degenerate\"``.
    """
    r = best_int_normal(n)
    if r is None:
        return "degenerate"
    return normal_to_str(r)


def _run_one(seed, poly):
    """Run find_minimizing_hyperplane for a single seed (used by ProcessPoolExecutor)."""
    n, hist = poly.find_minimizing_hyperplane(
        seed=seed, return_history=True, optimizer="adam",
        n_iter=250, lr=0.05, grid=True, grid_mode="pivot")
    return n.copy(), min(hist), np.array(hist)


def minima_main():
    """Run ``N=200`` hyperparameter searches on ``Tfact``, classify the
    minima, and produce a table and three figures."""
    np.set_printoptions(precision=4, suppress=True)

    t = SymmetricTensor.from_mat("mostres_pol2vars.mat", "Tfact")
    poly = t.to_polynomial()
    #poly = Polynomial("(3x_1+x_2-1)(3x_1+2x_2-1)(x_1-1)(3x_1+x_2-x_3)")

    N = 200

    with ProcessPoolExecutor() as ex:
        futures = {ex.submit(_run_one, seed, poly): seed for seed in range(N)}
        results = [None] * N
        for f in tqdm(as_completed(futures), total=N, desc="Finding minima", unit="run"):
            seed = futures[f]
            results[seed] = f.result()

    clusters = {}
    for n, loss, hist in results:
        k = factor_key(n)
        if k not in clusters:
            clusters[k] = {"normals": [], "losses": [], "histories": []}
        clusters[k]["normals"].append(n)
        clusters[k]["losses"].append(loss)
        clusters[k]["histories"].append(hist)

    sorted_clusters = sorted(clusters.items(), key=lambda x: -len(x[1]["losses"]))

    # ---- Table ----
    print(f"\n  Polynomial: {poly.to_expression()}")
    print(f"  Minima distribution over {N} runs (first factor only)")
    print(f"  {'Factor':<30s} {'Count':>6s}  {'%':>6s}  {'Mean loss':>10s}  {'Std loss':>10s}  {'Std coeff':>10s}")
    print(f"  {'-'*30}  {'-'*6}  {'-'*6}  {'-'*10}  {'-'*10}  {'-'*10}")
    for label, data in sorted_clusters:
        losses = data["losses"]
        count = len(losses)
        pct = 100 * count / N
        mean_l = np.mean(losses)
        std_l = np.std(losses)
        nz = data["normals"][0]
        r = best_int_normal(nz)
        std_c = np.std(r) if r is not None else 0.0
        print(f"  {label:<30s} {count:>6d}  {pct:>5.1f}%  {mean_l:>10.3e}  {std_l:>10.3e}  {std_c:>10.3f}")

    # ---- Colour palette ----
    colors = plt.cm.tab10(np.linspace(0, 1, len(sorted_clusters)))
    major_threshold = 0.05 * N  # only label clusters ≥ 5%

    # ---- 3D scatter of normals on S² (only for dim ≤ 3) ----
    if poly.dimension <= 3:
        fig1 = plt.figure(figsize=(10, 8))
        ax = fig1.add_subplot(111, projection="3d")
        for (label, data), color in zip(sorted_clusters, colors):
            ns = np.array(data["normals"])
            losses = np.array(data["losses"])
            sizes = 10 + 40 * (1 - np.clip(losses / losses.max(), 0, 1))
            lbl = label if len(data["losses"]) >= major_threshold else None
            ax.scatter(ns[:, 0], ns[:, 1], ns[:, 2],
                       s=sizes, c=[color], alpha=0.6, label=lbl)
        u, v = np.mgrid[0:2 * np.pi:20j, 0:np.pi:10j]
        x = np.cos(u) * np.sin(v)
        y = np.sin(u) * np.sin(v)
        z = np.cos(v)
        ax.plot_wireframe(x, y, z, color="gray", alpha=0.15, linewidth=0.5)
        ax.set_xlabel("$n_0$"); ax.set_ylabel("$n_1$"); ax.set_zlabel("$n_2$")
        ax.set_title(r"Normal vectors on $S^2$, colored by rounded factor")
        ax.legend(loc="upper left", fontsize=8)
        fig1.tight_layout()
        fig1.savefig("minima_distribution.png", dpi=150)
        print(f"\n  3D plot -> minima_distribution.png")
        plt.close(fig1)

    # ---- Loss trajectories coloured by factor ----
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    for (label, data), color in zip(sorted_clusters, colors):
        for hist in data["histories"]:
            ax2.plot(hist, color=color, alpha=0.3, lw=0.5)
        if data["histories"]:
            stacked = np.array(data["histories"])
            median = np.median(stacked, axis=0)
            lbl = label if len(data["losses"]) >= major_threshold else None
            ax2.plot(median, color=color, lw=2.5, label=lbl)
    ax2.set_yscale("log")
    ax2.set_xlabel(r"Iteration"); ax2.set_ylabel(r"Loss")
    ax2.set_title(r"Loss trajectories (thin = individual, thick = median per factor)")
    ax2.legend(fontsize=8)
    fig2.tight_layout()
    fig2.savefig("loss_trajectories.png", dpi=150)
    print(f"  Trajectories -> loss_trajectories.png")
    plt.close(fig2)

    # ---- Histogram of final losses by factor ----
    fig3, ax3 = plt.subplots(figsize=(10, 6))
    all_losses = np.concatenate([data["losses"] for _, data in sorted_clusters])
    lo = max(1e-12, np.min(all_losses) * 0.5)
    hi = max(lo * 2, np.max(all_losses) * 2)
    bins = np.logspace(np.log10(lo), np.log10(hi), 40)
    for (label, data), color in zip(sorted_clusters, colors):
        lbl = label if len(data["losses"]) >= major_threshold else None
        ax3.hist(data["losses"], bins=bins, alpha=0.5, color=color, label=lbl)
    ax3.set_xscale("log")
    ax3.set_xlabel(r"Final loss"); ax3.set_ylabel(r"Count")
    ax3.set_title(r"Histogram of final losses by factor")
    ax3.legend(fontsize=8)
    fig3.tight_layout()
    fig3.savefig("loss_histogram.png", dpi=150)
    print(f"  Histogram   -> loss_histogram.png")
    plt.close(fig3)


if __name__ == '__main__':
    minima_main()
