"""
PCA (eigenspectrum) analysis of Proxima b reflected-light simulation output.

Loads the HDF5 grids produced by proxima_phase_grid.py (orbital-phase grid,
one spectrum per (obliquity, inclination, theta_orb) point) or
proxima_rotational_phase_grid.py (rotational-phase co-added grid, one
spectrum per (obliquity, inclination, theta_rot0) point), pools every grid
point's spectrum into a single (n_points, nwav) matrix, and runs PCA
(mean-centered, via SVD -- no new dependency on scikit-learn) on:

  - the full pooled set of spectra ("the full run"), and
  - each inclination anchor's own subset of spectra, pooled across every
    obliquity and phase at that inclination ("subsets of the run").

Each PCA's orthogonal principal-component spectra (eigenspectra) are
plotted -- one figure per PCA run, mean spectrum plus the top N components,
each labeled with its explained-variance fraction -- and written to disk
alongside a compact .npz of the numeric results (mean, components,
explained variance, singular values) for downstream reuse. A second set of
comparison figures overlays a single component (PC1, PC2) across the full
run and every inclination subset, to see how the dominant modes of
spectral variation differ by inclination.

PCA is run on reflectance (signal / perfect-reflector-signal) by default,
not raw flux: raw flux varies over orders of magnitude across the grid
purely from illumination-geometry/distance effects (see this session's
`plot_reflectance_spectra`/`compute_perfect_reflector_*` work), which would
dominate the principal components with a trivial "overall brightness" mode
rather than surface-reflectance shape. Pass --quantity flux to disable this
normalization.

Usage:
    python pca_reflectance_analysis.py --source rotational --rotation-mode tidally_locked
    python pca_reflectance_analysis.py --source rotational --rotation-mode sidereal_24h
    python pca_reflectance_analysis.py --source orbital
"""

import argparse
import glob
import os

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
ORBITAL_DATA_DIR = os.path.join(OUT_DIR, "proxima_phase_grid_output")
ROTATIONAL_DATA_DIR = os.path.join(OUT_DIR, "proxima_rotational_phase_grid_output")
PCA_OUT_DIR = os.path.join(OUT_DIR, "pca_analysis_output")

N_COMPONENTS_DEFAULT = 5
MIN_POINTS_PER_SUBSET = 3  # need at least n_components+1 rows to mean-center + SVD meaningfully


# ---------------------------------------------------------------------------
# Data loading: pool every grid point's spectrum into one (n_points, nwav)
# matrix, tagged with metadata for subsetting.
# ---------------------------------------------------------------------------
def load_orbital_grid(variant="glint_on", quantity="reflectance", data_dir=ORBITAL_DATA_DIR):
    """
    Load every proxima_grid_obl*.h5 file in `data_dir` (one per obliquity,
    from proxima_phase_grid.py), pooling all (obliquity, inclination,
    theta_orb) grid points into a single (n_points, nwav) spectra matrix.

    Returns dict with `wav` (nwav,), `spectra` (n_points, nwav), and
    per-point metadata arrays `inclination_deg`, `obliquity_deg`,
    `phase_label` (theta_orb_deg), each length n_points.
    """
    paths = sorted(glob.glob(os.path.join(data_dir, "proxima_grid_obl*.h5")))
    if not paths:
        raise FileNotFoundError(f"No proxima_grid_obl*.h5 files found in {data_dir}")

    all_spectra, all_inc, all_obl, all_theta = [], [], [], []
    wav = None
    for path in paths:
        with h5py.File(path, "r") as f:
            if wav is None:
                wav = f["wav_um"][:]
            elif not np.allclose(wav, f["wav_um"][:]):
                raise ValueError(f"{path} has a different wavelength grid -- can't pool.")
            obl = float(f.attrs["obliquity_deg"])
            inclination_deg = f["inclination_deg"][:]
            theta_orb_deg = f["theta_orb_deg"][:]
            spectra = f[f"spectra_{variant}"][:]  # (n_inc, n_theta, nwav)
            if quantity == "reflectance":
                perfect = f["perfect_reflector"][:]  # (n_inc, n_theta, nwav)
                with np.errstate(divide="ignore", invalid="ignore"):
                    spectra = np.where(perfect > 0, spectra / perfect, np.nan)

            n_inc, n_theta, nwav = spectra.shape
            all_spectra.append(spectra.reshape(n_inc * n_theta, nwav))
            all_inc.append(np.repeat(inclination_deg, n_theta))
            all_obl.append(np.full(n_inc * n_theta, obl))
            all_theta.append(np.tile(theta_orb_deg, n_inc))
        print(f"  loaded {path} (obliquity={obl} deg)", flush=True)

    return dict(
        wav=wav,
        spectra=np.concatenate(all_spectra, axis=0),
        inclination_deg=np.concatenate(all_inc),
        obliquity_deg=np.concatenate(all_obl),
        phase_label=np.concatenate(all_theta),
        phase_axis_name="theta_orb_deg",
    )


def load_rotational_grid(rotation_mode, variant="glint_on", quantity="reflectance",
                           data_dir=ROTATIONAL_DATA_DIR):
    """
    Load every proxima_rot_grid_{rotation_mode}_obl*.h5 file in `data_dir`
    (one per obliquity, from proxima_rotational_phase_grid.py), pooling all
    (obliquity, inclination, theta_rot0) grid points into a single
    (n_points, nwav) spectra matrix.
    """
    paths = sorted(glob.glob(os.path.join(data_dir, f"proxima_rot_grid_{rotation_mode}_obl*.h5")))
    if not paths:
        raise FileNotFoundError(
            f"No proxima_rot_grid_{rotation_mode}_obl*.h5 files found in {data_dir}"
        )

    all_spectra, all_inc, all_obl, all_theta = [], [], [], []
    wav = None
    for path in paths:
        with h5py.File(path, "r") as f:
            if wav is None:
                wav = f["wav_um"][:]
            elif not np.allclose(wav, f["wav_um"][:]):
                raise ValueError(f"{path} has a different wavelength grid -- can't pool.")
            obl = float(f.attrs["obliquity_deg"])
            inclination_deg = f["inclination_deg"][:]
            theta_rot0_deg = f["theta_rot0_deg"][:]
            if quantity == "reflectance":
                spectra = f[f"reflectance_{variant}"][:]  # (n_inc, n_phases, nwav)
            else:
                spectra = f[f"spectra_{variant}/full"][:]

            n_inc, n_phases, nwav = spectra.shape
            all_spectra.append(spectra.reshape(n_inc * n_phases, nwav))
            all_inc.append(np.repeat(inclination_deg, n_phases))
            all_obl.append(np.full(n_inc * n_phases, obl))
            all_theta.append(np.tile(theta_rot0_deg, n_inc))
        print(f"  loaded {path} (obliquity={obl} deg)", flush=True)

    return dict(
        wav=wav,
        spectra=np.concatenate(all_spectra, axis=0),
        inclination_deg=np.concatenate(all_inc),
        obliquity_deg=np.concatenate(all_obl),
        phase_label=np.concatenate(all_theta),
        phase_axis_name="theta_rot0_deg",
    )


# ---------------------------------------------------------------------------
# PCA (mean-centered SVD -- no new dependency on scikit-learn)
# ---------------------------------------------------------------------------
def compute_pca(spectra, n_components=N_COMPONENTS_DEFAULT):
    """
    Mean-centered PCA via SVD. `spectra` is (n_obs, n_features) with each
    row one grid point's spectrum.

    Returns a dict with:
      mean : (n_features,) mean spectrum
      components : (n_components, n_features) orthonormal eigenspectra,
          ordered by decreasing explained variance
      explained_variance_ratio : (n_components,)
      singular_values : (n_components,)
      scores : (n_obs_finite, n_components) projection of each (finite) row
          onto the components
      n_dropped : number of rows dropped for containing non-finite values
    """
    spectra = np.asarray(spectra, dtype=float)
    finite_rows = np.all(np.isfinite(spectra), axis=1)
    n_dropped = int(np.sum(~finite_rows))
    X = spectra[finite_rows]

    mean = np.mean(X, axis=0)
    X_centered = X - mean
    U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)

    n_components = min(n_components, Vt.shape[0])
    total_variance = np.sum(S ** 2)
    explained_variance_ratio = (S[:n_components] ** 2) / total_variance
    scores = U[:, :n_components] * S[:n_components]

    return dict(
        mean=mean,
        components=Vt[:n_components],
        explained_variance_ratio=explained_variance_ratio,
        singular_values=S[:n_components],
        scores=scores,
        n_dropped=n_dropped,
        n_obs=X.shape[0],
    )


def save_pca_npz(path, wav, pca_result):
    np.savez_compressed(
        path, wav=wav, mean=pca_result["mean"], components=pca_result["components"],
        explained_variance_ratio=pca_result["explained_variance_ratio"],
        singular_values=pca_result["singular_values"], n_obs=pca_result["n_obs"],
        n_dropped=pca_result["n_dropped"],
    )


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_pca_components(wav, pca_result, title, save_path, n_plot=None):
    """
    One figure: mean spectrum on top, then each orthogonal PCA component
    (eigenspectrum) in its own panel below, labeled with its explained-
    variance fraction and the running cumulative total.
    """
    n_plot = n_plot or len(pca_result["components"])
    n_plot = min(n_plot, len(pca_result["components"]))

    fig, axs = plt.subplots(n_plot + 1, 1, figsize=(8, 2.0 * (n_plot + 1)), sharex=True)

    axs[0].plot(wav, pca_result["mean"], color="k")
    axs[0].set_ylabel("Mean")
    n_dropped = pca_result["n_dropped"]
    axs[0].set_title(
        title + (f"  ({n_dropped} rows dropped, non-finite)" if n_dropped else "")
    )

    cumvar = np.cumsum(pca_result["explained_variance_ratio"])
    for i in range(n_plot):
        ax = axs[i + 1]
        ax.plot(wav, pca_result["components"][i], color=f"C{i % 10}")
        ax.axhline(0.0, color="0.7", lw=0.7, ls="--")
        var_pct = pca_result["explained_variance_ratio"][i] * 100
        cum_pct = cumvar[i] * 100
        ax.set_ylabel(f"PC{i + 1}\n({var_pct:.1f}%)")
        ax.text(0.98, 0.85, f"cum={cum_pct:.1f}%", transform=ax.transAxes,
                 ha="right", va="top", fontsize=8, color="0.4")

    axs[-1].set_xlabel("Wavelength (um)")
    fig.tight_layout()
    fig.savefig(save_path, dpi=130)
    plt.close(fig)


def plot_component_comparison(wav, pca_by_label, component_index, title, save_path):
    """
    Overlay a single PCA component (e.g. PC1) across several PCA runs (the
    full run and each inclination subset) on one axes, to compare how the
    dominant mode of spectral variation differs between subsets.
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, pca_result in pca_by_label.items():
        if component_index >= len(pca_result["components"]):
            continue
        var_pct = pca_result["explained_variance_ratio"][component_index] * 100
        ax.plot(wav, pca_result["components"][component_index],
                 label=f"{label} ({var_pct:.1f}%)")
    ax.axhline(0.0, color="0.7", lw=0.7, ls="--")
    ax.set_xlabel("Wavelength (um)")
    ax.set_ylabel(f"PC{component_index + 1} amplitude")
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(source="rotational", rotation_mode="tidally_locked", variant="glint_on",
         quantity="reflectance", n_components=N_COMPONENTS_DEFAULT, data_dir=None, out_dir=None):
    out_dir = out_dir or PCA_OUT_DIR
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

    # --- Full run ---
    pca_full = compute_pca(spectra, n_components=n_components)
    print(f"Full run ({pca_full['n_obs']} finite spectra, {pca_full['n_dropped']} dropped): "
          f"explained variance (top {len(pca_full['explained_variance_ratio'])}) = "
          f"{np.round(pca_full['explained_variance_ratio'] * 100, 2)}%, "
          f"cumulative = {np.sum(pca_full['explained_variance_ratio']) * 100:.2f}%.", flush=True)
    plot_pca_components(
        wav, pca_full, f"Full run PCA ({n_points} spectra) -- {tag}",
        os.path.join(out_dir, f"pca_{tag}_full.png"),
    )
    save_pca_npz(os.path.join(out_dir, f"pca_{tag}_full.npz"), wav, pca_full)

    # --- Subsets: per inclination anchor, pooled across obliquity + phase ---
    pca_by_label = {"full": pca_full}
    for inc in np.unique(inclination_deg):
        mask = inclination_deg == inc
        n_sub = int(np.sum(mask))
        if n_sub < MIN_POINTS_PER_SUBSET:
            print(f"  skipping inclination={inc:.2f} deg subset -- only {n_sub} points "
                  f"(need >= {MIN_POINTS_PER_SUBSET}).", flush=True)
            continue
        n_comp_sub = min(n_components, n_sub - 1)
        pca_sub = compute_pca(spectra[mask], n_components=n_comp_sub)
        label = f"i={inc:.1f} deg"
        pca_by_label[label] = pca_sub
        print(f"  inclination={inc:.2f} deg ({pca_sub['n_obs']} finite spectra, "
              f"{pca_sub['n_dropped']} dropped): explained variance "
              f"(top {len(pca_sub['explained_variance_ratio'])}) = "
              f"{np.round(pca_sub['explained_variance_ratio'] * 100, 2)}%.", flush=True)
        plot_pca_components(
            wav, pca_sub, f"Inclination={inc:.1f} deg subset PCA ({n_sub} spectra) -- {tag}",
            os.path.join(out_dir, f"pca_{tag}_inc{inc:.1f}.png"),
        )
        save_pca_npz(os.path.join(out_dir, f"pca_{tag}_inc{inc:.1f}.npz"), wav, pca_sub)

    # --- Comparison: PC1 (and PC2 if available) across full run + subsets ---
    for comp_idx in range(min(2, n_components)):
        plot_component_comparison(
            wav, pca_by_label, comp_idx,
            f"PC{comp_idx + 1} comparison: full run vs inclination subsets -- {tag}",
            os.path.join(out_dir, f"pca_{tag}_PC{comp_idx + 1}_comparison.png"),
        )

    print(f"\nWrote PCA plots (.png) and numeric results (.npz) to {out_dir}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source", choices=["orbital", "rotational"], default="rotational",
        help="Which simulation output to load: 'orbital' (proxima_phase_grid.py, "
             "proxima_grid_obl*.h5) or 'rotational' (proxima_rotational_phase_grid.py, "
             "proxima_rot_grid_{rotation_mode}_obl*.h5). Default 'rotational'.",
    )
    parser.add_argument(
        "--rotation-mode", choices=["tidally_locked", "resonant_3_2", "sidereal_24h", "sidereal_8h", "sidereal_72h"], default="tidally_locked",
        help="Only used when --source=rotational.",
    )
    parser.add_argument("--variant", choices=["glint_on", "glint_off"], default="glint_on")
    parser.add_argument(
        "--quantity", choices=["reflectance", "flux"], default="reflectance",
        help="PCA on the reflectance (signal/perfect-reflector-signal, isolates "
             "wavelength-dependent surface shape) or raw flux (dominated by "
             "illumination-geometry brightness variation). Default 'reflectance'.",
    )
    parser.add_argument("--n-components", type=int, default=N_COMPONENTS_DEFAULT)
    parser.add_argument(
        "--data-dir", type=str, default=None,
        help="Override the default output directory to load from.",
    )
    parser.add_argument(
        "--out-dir", type=str, default=None,
        help=f"Override where PCA plots/.npz results are written. Defaults to {PCA_OUT_DIR}.",
    )
    args = parser.parse_args()
    main(source=args.source, rotation_mode=args.rotation_mode, variant=args.variant,
         quantity=args.quantity, n_components=args.n_components, data_dir=args.data_dir,
         out_dir=args.out_dir)
