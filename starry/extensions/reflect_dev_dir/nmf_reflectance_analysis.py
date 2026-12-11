"""
NMF (Non-negative Matrix Factorization) analysis of Proxima b reflected-
light simulation output.

Loads the same HDF5 grids as pca_reflectance_analysis.py -- either
proxima_phase_grid.py (orbital-phase grid, one spectrum per (obliquity,
inclination, theta_orb) point) or proxima_rotational_phase_grid.py
(rotational-phase co-added grid, one spectrum per (obliquity, inclination,
theta_rot0) point) -- pools every grid point's spectrum into a single
(n_points, nwav) matrix, and runs sklearn.decomposition.NMF on:

  - the full pooled set of spectra ("the full run"), and
  - each inclination anchor's own subset of spectra, pooled across every
    obliquity and phase at that inclination ("subsets of the run").

Reuses pca_reflectance_analysis.py's load_orbital_grid/load_rotational_grid
unchanged (plain "pool spectra into a matrix" utilities, not specific to
PCA) rather than duplicating that HDF5-parsing logic.

Why NMF, and how it differs from the existing PCA analysis
------------------------------------------------------------
NMF factorizes the (non-negative) spectra matrix X (n_obs, nwav) as
X ~= W @ H, with W (n_obs, n_components) and H (n_components, nwav) BOTH
constrained to be non-negative. Unlike PCA/SVD's eigenspectra (which are
orthogonal but can go negative and are only interpretable as *contrasts*
away from a mean), NMF's components are themselves non-negative spectra
that only ever ADD to reconstruct each observation -- a "parts-based"
decomposition that's often more directly interpretable as physical
endmember-like spectra (e.g. something closer to ocean/land/cloud/snow-like
basis shapes) than PCA's mean-plus-contrast representation. The tradeoffs:
NMF components are not orthogonal, there's no exact analog of PCA's
explained-variance decomposition (see `compute_nmf`'s docstring for the
relative-contribution proxy used here instead), and NMF requires an
iterative solver rather than a single deterministic SVD (seeded via
`--random-state` for reproducibility).

NMF is run on reflectance (signal / perfect-reflector-signal) by default,
same reasoning as the PCA script: raw flux varies over orders of magnitude
purely from illumination-geometry/distance effects, which would dominate
the components with a trivial "overall brightness" mode rather than
surface-reflectance shape. Pass --quantity flux to disable this
normalization.

Non-negativity: reflectance and flux are both physically non-negative
quantities in this pipeline's noiseless simulated output, so this is
normally a non-issue -- `compute_nmf` clips any small negative values
(floating-point residue) to zero and prints a loud warning if it ever has
to clip something non-negligible, rather than silently corrupting data.

Usage:
    python nmf_reflectance_analysis.py --source rotational --rotation-mode tidally_locked
    python nmf_reflectance_analysis.py --source rotational --rotation-mode resonant_3_2
    python nmf_reflectance_analysis.py --source rotational --rotation-mode sidereal_24h
    python nmf_reflectance_analysis.py --source orbital
"""

import argparse
import os
import sys

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
# reflect_dev_dir is starry/extensions/reflect_dev_dir -- three levels below
# the repo root that needs to be on sys.path for `starry.extensions...`
# imports to resolve. Computed from __file__ (not hardcoded) so this works
# from any checkout/worktree, not just the one this was written in.
_REPO_ROOT = os.path.abspath(os.path.join(OUT_DIR, "..", "..", ".."))
sys.path.insert(0, _REPO_ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import NMF

from starry.extensions.reflect_dev_dir.pca_reflectance_analysis import (
    ORBITAL_DATA_DIR, ROTATIONAL_DATA_DIR, load_orbital_grid, load_rotational_grid,
)

NMF_OUT_DIR = os.path.join(OUT_DIR, "nmf_analysis_output")

N_COMPONENTS_DEFAULT = 5
MIN_POINTS_PER_SUBSET = 3  # need at least n_components+1 rows for a meaningful fit
NEGATIVE_CLIP_WARN_TOL = 1e-6  # relative to the matrix's own max magnitude -- values
                                # more negative than this (relative to scale) are
                                # reported explicitly, not silently clipped away


# ---------------------------------------------------------------------------
# NMF (sklearn.decomposition.NMF)
# ---------------------------------------------------------------------------
def compute_nmf(spectra, n_components=N_COMPONENTS_DEFAULT, random_state=0,
                  init="nndsvda", max_iter=500, tol=1e-4):
    """
    Non-negative Matrix Factorization via sklearn.decomposition.NMF.
    `spectra` is (n_obs, n_features) with each row one grid point's
    spectrum; unlike PCA, NOT mean-centered (that would introduce negative
    values, defeating the point of a non-negative factorization).

    Rows containing any non-finite value are dropped first (same as the PCA
    script). Any remaining negative values (should only be floating-point
    residue -- reflectance/flux are physically non-negative quantities in
    this pipeline's noiseless output) are clipped to zero; if the most
    negative value is more than `NEGATIVE_CLIP_WARN_TOL` of the matrix's
    own max magnitude, a warning is printed rather than clipping silently.

    Components are sorted by descending "relative contribution" --
    ||outer(W[:, k], H[k, :])||_F / sum_j ||outer(W[:, j], H[j, :])||_F --
    the Frobenius norm of each rank-1 term's own contribution to the
    reconstruction, normalized to sum to 1. This is NOT an explained-
    variance decomposition in PCA's sense (NMF components aren't
    orthogonal, so individual contributions don't add up to the total
    reconstructed variance the way PCA's do) -- it's the standard practical
    way to rank/report NMF component importance, kept separately labeled
    from PCA's `explained_variance_ratio` to avoid conflating the two.

    Returns a dict with:
      components : (n_components, n_features) non-negative basis spectra
          (H), ordered by descending relative contribution
      weights : (n_obs_finite, n_components) non-negative activation
          weights (W) for each (finite) row, same component ordering
      relative_contribution : (n_components,) fraction of total
          reconstructed Frobenius norm attributable to each component
          (see docstring above -- not a variance decomposition)
      reconstruction_err_ : Frobenius norm of (X - W @ H), from sklearn
      fit_quality : 1 - (reconstruction_err_^2 / ||X||_F^2), a PCA-
          explained-variance-like global fit-quality scalar (fraction of
          total squared Frobenius norm captured by the whole factorization)
      n_iter : number of solver iterations actually run
      n_dropped : number of rows dropped for containing non-finite values
      mean : (n_features,) mean spectrum of the (cleaned) input, for
          plotting context only -- NOT subtracted from the data
    """
    spectra = np.asarray(spectra, dtype=float)
    finite_rows = np.all(np.isfinite(spectra), axis=1)
    n_dropped = int(np.sum(~finite_rows))
    X = spectra[finite_rows]

    min_val = float(np.min(X)) if X.size else 0.0
    if min_val < 0.0:
        scale = float(np.max(np.abs(X))) if X.size else 1.0
        if scale > 0 and abs(min_val) / scale > NEGATIVE_CLIP_WARN_TOL:
            n_neg = int(np.sum(X < 0.0))
            print(f"  WARNING: clipping {n_neg} negative values to 0 before NMF "
                  f"(most negative = {min_val:.4g}, {abs(min_val) / scale * 100:.2f}% "
                  f"of the matrix's own max magnitude -- larger than expected "
                  f"floating-point residue; check the input data).", flush=True)
        X = np.clip(X, 0.0, None)

    mean = np.mean(X, axis=0) if X.shape[0] else np.zeros(spectra.shape[1])

    n_components = min(n_components, max(1, min(X.shape))) if X.shape[0] else 1
    model = NMF(n_components=n_components, init=init, random_state=random_state,
                 max_iter=max_iter, tol=tol)
    W = model.fit_transform(X)
    H = model.components_

    contribution = np.array([
        np.linalg.norm(np.outer(W[:, k], H[k])) for k in range(n_components)
    ])
    total_contribution = np.sum(contribution)
    relative_contribution = (
        contribution / total_contribution if total_contribution > 0
        else np.zeros(n_components)
    )
    order = np.argsort(relative_contribution)[::-1]

    total_norm = np.linalg.norm(X)
    fit_quality = (
        1.0 - (model.reconstruction_err_ ** 2) / (total_norm ** 2) if total_norm > 0 else 0.0
    )

    return dict(
        components=H[order],
        weights=W[:, order],
        relative_contribution=relative_contribution[order],
        reconstruction_err_=float(model.reconstruction_err_),
        fit_quality=float(fit_quality),
        n_iter=int(model.n_iter_),
        n_dropped=n_dropped,
        n_obs=X.shape[0],
        mean=mean,
    )


def save_nmf_npz(path, wav, nmf_result):
    np.savez_compressed(
        path, wav=wav, mean=nmf_result["mean"], components=nmf_result["components"],
        weights=nmf_result["weights"], relative_contribution=nmf_result["relative_contribution"],
        reconstruction_err_=nmf_result["reconstruction_err_"], fit_quality=nmf_result["fit_quality"],
        n_iter=nmf_result["n_iter"], n_obs=nmf_result["n_obs"], n_dropped=nmf_result["n_dropped"],
    )


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_nmf_components(wav, nmf_result, title, save_path, n_plot=None):
    """
    One figure: mean spectrum on top (context only -- NOT subtracted from
    the data NMF was fit on), then each non-negative NMF component in its
    own panel below, labeled with its relative-contribution fraction and
    the running cumulative total.
    """
    n_plot = n_plot or len(nmf_result["components"])
    n_plot = min(n_plot, len(nmf_result["components"]))

    fig, axs = plt.subplots(n_plot + 1, 1, figsize=(8, 2.0 * (n_plot + 1)), sharex=True)

    axs[0].plot(wav, nmf_result["mean"], color="k")
    axs[0].set_ylabel("Mean\n(not subtracted)")
    n_dropped = nmf_result["n_dropped"]
    fig.suptitle(
        title + (f"  ({n_dropped} rows dropped, non-finite)" if n_dropped else "")
        + f"\nfit quality={nmf_result['fit_quality'] * 100:.1f}%",
        fontsize=10,
    )

    cum = np.cumsum(nmf_result["relative_contribution"])
    for i in range(n_plot):
        ax = axs[i + 1]
        ax.plot(wav, nmf_result["components"][i], color=f"C{i % 10}")
        ax.axhline(0.0, color="0.7", lw=0.7, ls="--")
        contrib_pct = nmf_result["relative_contribution"][i] * 100
        cum_pct = cum[i] * 100
        ax.set_ylabel(f"NMF{i + 1}\n({contrib_pct:.1f}%)")
        ax.text(0.98, 0.85, f"cum={cum_pct:.1f}%", transform=ax.transAxes,
                 ha="right", va="top", fontsize=8, color="0.4")

    axs[-1].set_xlabel("Wavelength (um)")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(save_path, dpi=130)
    plt.close(fig)


def plot_component_comparison(wav, nmf_by_label, component_index, title, save_path):
    """
    Overlay a single NMF component (e.g. NMF1) across several NMF runs (the
    full run and each inclination subset) on one axes, to compare how the
    dominant non-negative basis spectrum differs between subsets.
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, nmf_result in nmf_by_label.items():
        if component_index >= len(nmf_result["components"]):
            continue
        contrib_pct = nmf_result["relative_contribution"][component_index] * 100
        ax.plot(wav, nmf_result["components"][component_index],
                 label=f"{label} ({contrib_pct:.1f}%)")
    ax.axhline(0.0, color="0.7", lw=0.7, ls="--")
    ax.set_xlabel("Wavelength (um)")
    ax.set_ylabel(f"NMF{component_index + 1} amplitude")
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(source="rotational", rotation_mode="tidally_locked", variant="glint_on",
         quantity="reflectance", n_components=N_COMPONENTS_DEFAULT, random_state=0,
         max_iter=500, init="nndsvda", data_dir=None, out_dir=None):
    out_dir = out_dir or NMF_OUT_DIR
    os.makedirs(out_dir, exist_ok=True)

    print(f"Loading {source} grid (variant={variant}, quantity={quantity})...", flush=True)
    if source == "orbital":
        data_dir = data_dir or ORBITAL_DATA_DIR
        data = load_orbital_grid(variant=variant, quantity=quantity, data_dir=data_dir)
        tag = f"orbital_{variant}_{quantity}"
    elif source == "rotational":
        data_dir = data_dir or ROTATIONAL_DATA_DIR
        data = load_rotational_grid(rotation_mode, variant=variant, quantity=quantity,
                                      data_dir=data_dir)
        tag = f"rotational_{rotation_mode}_{variant}_{quantity}"
    else:
        raise ValueError(f"Unknown source: {source!r}")

    wav = data["wav"]
    spectra = data["spectra"]
    inclination_deg = data["inclination_deg"]
    n_points = spectra.shape[0]
    print(f"Loaded {n_points} grid-point spectra "
          f"({len(np.unique(data['obliquity_deg']))} obliquities, "
          f"{len(np.unique(inclination_deg))} inclinations).", flush=True)

    nmf_kwargs = dict(random_state=random_state, init=init, max_iter=max_iter)

    # --- Full run ---
    nmf_full = compute_nmf(spectra, n_components=n_components, **nmf_kwargs)
    print(f"Full run ({nmf_full['n_obs']} finite spectra, {nmf_full['n_dropped']} dropped, "
          f"{nmf_full['n_iter']} solver iterations): relative contribution "
          f"(top {len(nmf_full['relative_contribution'])}) = "
          f"{np.round(nmf_full['relative_contribution'] * 100, 2)}%, "
          f"fit quality = {nmf_full['fit_quality'] * 100:.2f}%.", flush=True)
    plot_nmf_components(
        wav, nmf_full, f"Full run NMF ({n_points} spectra) -- {tag}",
        os.path.join(out_dir, f"nmf_{tag}_full.png"),
    )
    save_nmf_npz(os.path.join(out_dir, f"nmf_{tag}_full.npz"), wav, nmf_full)

    # --- Subsets: per inclination anchor, pooled across obliquity + phase ---
    nmf_by_label = {"full": nmf_full}
    for inc in np.unique(inclination_deg):
        mask = inclination_deg == inc
        n_sub = int(np.sum(mask))
        if n_sub < MIN_POINTS_PER_SUBSET:
            print(f"  skipping inclination={inc:.2f} deg subset -- only {n_sub} points "
                  f"(need >= {MIN_POINTS_PER_SUBSET}).", flush=True)
            continue
        n_comp_sub = min(n_components, n_sub - 1)
        nmf_sub = compute_nmf(spectra[mask], n_components=n_comp_sub, **nmf_kwargs)
        label = f"i={inc:.1f} deg"
        nmf_by_label[label] = nmf_sub
        print(f"  inclination={inc:.2f} deg ({nmf_sub['n_obs']} finite spectra, "
              f"{nmf_sub['n_dropped']} dropped, {nmf_sub['n_iter']} solver iterations): "
              f"relative contribution (top {len(nmf_sub['relative_contribution'])}) = "
              f"{np.round(nmf_sub['relative_contribution'] * 100, 2)}%, "
              f"fit quality = {nmf_sub['fit_quality'] * 100:.2f}%.", flush=True)
        plot_nmf_components(
            wav, nmf_sub, f"Inclination={inc:.1f} deg subset NMF ({n_sub} spectra) -- {tag}",
            os.path.join(out_dir, f"nmf_{tag}_inc{inc:.1f}.png"),
        )
        save_nmf_npz(os.path.join(out_dir, f"nmf_{tag}_inc{inc:.1f}.npz"), wav, nmf_sub)

    # --- Comparison: NMF1 (and NMF2 if available) across full run + subsets ---
    for comp_idx in range(min(2, n_components)):
        plot_component_comparison(
            wav, nmf_by_label, comp_idx,
            f"NMF{comp_idx + 1} comparison: full run vs inclination subsets -- {tag}",
            os.path.join(out_dir, f"nmf_{tag}_NMF{comp_idx + 1}_comparison.png"),
        )

    print(f"\nWrote NMF plots (.png) and numeric results (.npz) to {out_dir}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source", choices=["orbital", "rotational"], default="rotational",
        help="Which simulation output to load: 'orbital' (proxima_phase_grid.py, "
             "proxima_grid_obl*.h5) or 'rotational' (proxima_rotational_phase_grid.py, "
             "proxima_rot_grid_{rotation_mode}_obl*.h5). Default 'rotational'.",
    )
    parser.add_argument(
        "--rotation-mode", choices=["tidally_locked", "resonant_3_2", "sidereal_24h", "sidereal_8h", "sidereal_72h"],
        default="tidally_locked", help="Only used when --source=rotational.",
    )
    parser.add_argument("--variant", choices=["glint_on", "glint_off"], default="glint_on")
    parser.add_argument(
        "--quantity", choices=["reflectance", "flux"], default="reflectance",
        help="NMF on the reflectance (signal/perfect-reflector-signal, isolates "
             "wavelength-dependent surface shape) or raw flux (dominated by "
             "illumination-geometry brightness variation). Default 'reflectance'.",
    )
    parser.add_argument("--n-components", type=int, default=N_COMPONENTS_DEFAULT)
    parser.add_argument(
        "--random-state", type=int, default=0,
        help="Seed for NMF's iterative solver (reproducibility). Default 0.",
    )
    parser.add_argument(
        "--max-iter", type=int, default=500,
        help="Max solver iterations (sklearn's own default is 200; NMF convergence can "
             "be slow, so this is bumped up). Default 500.",
    )
    parser.add_argument(
        "--init", type=str, default="nndsvda",
        choices=["nndsvda", "nndsvd", "nndsvdar", "random"],
        help="NMF initialization method (sklearn.decomposition.NMF's `init`). "
             "'nndsvda' (default) is a deterministic, SVD-based initialization well "
             "suited to dense non-negative data with no zeros -- generally faster and "
             "more reproducible than 'random' init.",
    )
    parser.add_argument(
        "--data-dir", type=str, default=None,
        help="Override the default output directory to load from.",
    )
    parser.add_argument(
        "--out-dir", type=str, default=None,
        help=f"Override where NMF plots/.npz results are written. Defaults to {NMF_OUT_DIR}.",
    )
    args = parser.parse_args()
    main(source=args.source, rotation_mode=args.rotation_mode, variant=args.variant,
         quantity=args.quantity, n_components=args.n_components, random_state=args.random_state,
         max_iter=args.max_iter, init=args.init, data_dir=args.data_dir, out_dir=args.out_dir)
