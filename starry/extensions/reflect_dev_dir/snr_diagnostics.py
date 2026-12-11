"""
SNR-vs-wavelength diagnostics for Proxima b reflected-light simulation
output.

The existing SNR summary plots (`summary_rot_snr_*.png` in
proxima_rotational_phase_grid.py, `summary_lightcurves`-adjacent plots in
proxima_phase_grid.py) only ever show SNR at a single representative
wavelength (the band's midpoint) vs. starting phase / theta_orb. That
hides the actual SNR *spectrum* -- and SNR varies enormously across the
band (see this session's SNR investigation: shot-noise-dominated in the
NIR, background-dominated in the red, near-zero in the blue), so a single
mid-band number can look very different from what you'd see at, say,
0.5-0.8um. This module plots the full SNR vs wavelength curve for a few
representative starting phases (rotational grid) or theta_orb points
(orbital grid), overlaid per inclination, one figure per obliquity.

Same dual-mode pattern as harmonic_diagnostics.py / pca_reflectance_analysis.py:

  1. Live, from an already-completed in-memory `all_results` dict, via
     `snr_data_from_live_results()` -- called from
     proxima_rotational_phase_grid.py's `main()`/`make_summary_plots()`
     right after a run, so this plot is generated automatically on every
     full run.
  2. Standalone, from HDF5 files already written to disk by a prior run,
     via `load_snr_data_rotational()`/`load_snr_data_orbital()` and this
     file's CLI -- no need to re-run the simulation to (re)plot. This is
     the answer to "can I run this on existing data": yes, SNR is already
     computed and saved by every prior run; this just reads and re-plots
     it.

Usage (standalone):
    python snr_diagnostics.py --source rotational --rotation-mode tidally_locked
    python snr_diagnostics.py --source orbital
"""

import argparse
import glob
import os

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ORBITAL_DATA_DIR = os.path.join(_THIS_DIR, "proxima_phase_grid_output")
ROTATIONAL_DATA_DIR = os.path.join(_THIS_DIR, "proxima_rotational_phase_grid_output")
SNR_OUT_DIR = os.path.join(_THIS_DIR, "snr_diagnostics_output")

N_PHASES_TO_SHOW_DEFAULT = 5


def _evenly_spaced_indices(n, n_max):
    """Up to `n_max` evenly-spaced indices into a length-`n` array."""
    if n <= n_max:
        return np.arange(n)
    return np.linspace(0, n - 1, n_max).astype(int)


def _source_label(data):
    label = data["source"]
    if data.get("rotation_mode"):
        label += f"_{data['rotation_mode']}"
    return label


# ---------------------------------------------------------------------------
# Canonical snr_data structure
# ---------------------------------------------------------------------------
def snr_data_from_live_results(all_results, theta_rot0_arr, wav, rotation_mode,
                                  variant="glint_on"):
    """
    Build the canonical snr_data dict from proxima_rotational_phase_grid.py's
    in-memory `all_results[obl][inc]` dicts (each holding
    `process_rotation_combination`'s return value, which already includes
    `snr_glint_on`/`snr_glint_off`, shape (n_phases, nwav)).
    """
    snr_key = f"snr_{variant}"
    snr_by_obl_inc = {
        obl: {inc: res[snr_key] for inc, res in inc_results.items()}
        for obl, inc_results in all_results.items()
    }
    return dict(
        source="rotational", rotation_mode=rotation_mode, variant=variant, wav=wav,
        phase_arr=theta_rot0_arr, phase_axis_name="theta_rot0_deg",
        snr_by_obl_inc=snr_by_obl_inc, texp_hr=None,
    )


def load_snr_data_rotational(rotation_mode, data_dir=None, variant="glint_on"):
    """Load snr_{variant} from every proxima_rot_grid_{rotation_mode}_obl*.h5
    file (proxima_rotational_phase_grid.py output) in `data_dir`."""
    data_dir = data_dir or ROTATIONAL_DATA_DIR
    paths = sorted(glob.glob(os.path.join(data_dir, f"proxima_rot_grid_{rotation_mode}_obl*.h5")))
    if not paths:
        raise FileNotFoundError(
            f"No proxima_rot_grid_{rotation_mode}_obl*.h5 files found in {data_dir}"
        )

    wav = None
    phase_arr = None
    snr_by_obl_inc = {}
    for path in paths:
        with h5py.File(path, "r") as f:
            if wav is None:
                wav = f["wav_um"][:]
                phase_arr = f["theta_rot0_deg"][:]
            obl = float(f.attrs["obliquity_deg"])
            inclination_deg = f["inclination_deg"][:]
            snr_all = f[f"snr_{variant}"][:]  # (n_inc, n_phases, nwav)
            snr_by_obl_inc[obl] = {float(inc): snr_all[i] for i, inc in enumerate(inclination_deg)}
        print(f"  loaded {path} (obliquity={obl} deg)", flush=True)

    return dict(
        source="rotational", rotation_mode=rotation_mode, variant=variant, wav=wav,
        phase_arr=phase_arr, phase_axis_name="theta_rot0_deg",
        snr_by_obl_inc=snr_by_obl_inc, texp_hr=None,
    )


def load_snr_data_orbital(data_dir=None, variant="glint_on", texp_hr=10.0):
    """
    Load exposure_smeared_{variant}/snr from every proxima_grid_obl*.h5 file
    (proxima_phase_grid.py output) in `data_dir`, at the texp closest to
    `texp_hr` (default 10 hr, matching the rotational grid's fixed 10-hour
    co-add exactly -- TEXP_MULTIPLES=40 * CADENCE_MIN=15 min = 600 min).
    """
    data_dir = data_dir or ORBITAL_DATA_DIR
    paths = sorted(glob.glob(os.path.join(data_dir, "proxima_grid_obl*.h5")))
    if not paths:
        raise FileNotFoundError(f"No proxima_grid_obl*.h5 files found in {data_dir}")

    wav = None
    phase_arr = None
    snr_by_obl_inc = {}
    actual_texp_hr = None
    for path in paths:
        with h5py.File(path, "r") as f:
            if wav is None:
                wav = f["wav_um"][:]
                phase_arr = f["theta_orb_deg"][:]
                t_exp_min = f["exposure_smeared/t_exp_min"][:]
                it = int(np.argmin(np.abs(t_exp_min - texp_hr * 60.0)))
                actual_texp_hr = float(t_exp_min[it] / 60.0)
            obl = float(f.attrs["obliquity_deg"])
            inclination_deg = f["inclination_deg"][:]
            snr_all = f[f"exposure_smeared_{variant}/snr"][:, :, it, :]  # (n_inc, n_theta, nwav)
            snr_by_obl_inc[obl] = {float(inc): snr_all[i] for i, inc in enumerate(inclination_deg)}
        print(f"  loaded {path} (obliquity={obl} deg)", flush=True)

    return dict(
        source="orbital", rotation_mode=None, variant=variant, wav=wav,
        phase_arr=phase_arr, phase_axis_name="theta_orb_deg",
        snr_by_obl_inc=snr_by_obl_inc, texp_hr=actual_texp_hr,
    )


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_snr_vs_wavelength(data, out_dir=SNR_OUT_DIR, n_phases_to_show=N_PHASES_TO_SHOW_DEFAULT):
    """
    For each obliquity: one figure, one subplot per inclination, SNR vs
    wavelength overlaid for a few evenly-spaced representative phases
    (theta_rot0 or theta_orb) -- shows the full spectral shape rather than
    a single mid-band number, so e.g. "SNR~15" in the NIR and "SNR~0.1" in
    the blue aren't hidden behind one representative value.
    """
    os.makedirs(out_dir, exist_ok=True)
    wav = data["wav"]
    phase_arr = data["phase_arr"]
    phase_label = data["phase_axis_name"].replace("_deg", "")
    tag = _source_label(data) + f"_{data['variant']}"
    idx = _evenly_spaced_indices(len(phase_arr), n_phases_to_show)

    for obl, inc_snr in sorted(data["snr_by_obl_inc"].items()):
        inclinations = sorted(inc_snr.keys())
        fig, axs = plt.subplots(len(inclinations), 1, figsize=(9, 3.0 * len(inclinations)),
                                  sharex=True)
        if len(inclinations) == 1:
            axs = [axs]

        for ax, inc in zip(axs, inclinations):
            snr = inc_snr[inc]  # (n_phases, nwav)
            for ip in idx:
                ax.semilogy(wav, np.clip(snr[ip], 1e-6, None),
                             label=f"{phase_label}={phase_arr[ip]:.0f} deg")
            ax.axhline(1.0, color="0.5", ls="--", lw=0.8)
            ax.set_ylabel(f"i={inc:.1f} deg\nSNR")
            ax.legend(fontsize=7, ncol=2)

        axs[-1].set_xlabel("Wavelength (um)")
        title = f"SNR vs wavelength -- {_source_label(data)}, {data['variant']}, obliquity={obl:g} deg"
        if data.get("texp_hr"):
            title += f" (texp={data['texp_hr']:.1f} hr)"
        fig.suptitle(title, fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"snr_vs_wavelength_{tag}_obl{obl:g}.png"), dpi=120)
        plt.close(fig)

    print(f"Wrote SNR-vs-wavelength plots ({tag}) to {out_dir}", flush=True)


# ---------------------------------------------------------------------------
# Standalone CLI
# ---------------------------------------------------------------------------
def main(source="rotational", rotation_mode="tidally_locked", variant="glint_on",
         data_dir=None, out_dir=None, n_phases_to_show=N_PHASES_TO_SHOW_DEFAULT, texp_hr=10.0):
    out_dir = out_dir or SNR_OUT_DIR
    print(f"Loading {source} SNR results (variant={variant})...", flush=True)
    if source == "orbital":
        data = load_snr_data_orbital(data_dir=data_dir, variant=variant, texp_hr=texp_hr)
    elif source == "rotational":
        data = load_snr_data_rotational(rotation_mode, data_dir=data_dir, variant=variant)
    else:
        raise ValueError(f"Unknown source: {source!r}")

    n_obl = len(data["snr_by_obl_inc"])
    n_inc = len(next(iter(data["snr_by_obl_inc"].values())))
    print(f"Loaded {n_obl} obliquities x {n_inc} inclinations.", flush=True)
    plot_snr_vs_wavelength(data, out_dir=out_dir, n_phases_to_show=n_phases_to_show)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source", choices=["orbital", "rotational"], default="rotational",
        help="Which simulation output to load: 'orbital' (proxima_phase_grid.py) or "
             "'rotational' (proxima_rotational_phase_grid.py). Default 'rotational'.",
    )
    parser.add_argument(
        "--rotation-mode", choices=["tidally_locked", "resonant_3_2", "sidereal_24h", "sidereal_8h", "sidereal_72h"],
        default="tidally_locked", help="Only used when --source=rotational.",
    )
    parser.add_argument("--variant", choices=["glint_on", "glint_off"], default="glint_on")
    parser.add_argument(
        "--texp-hr", type=float, default=10.0,
        help="Only used when --source=orbital: pick the exposure-smearing texp closest to "
             "this many hours (default 10, matching the rotational grid's fixed co-add).",
    )
    parser.add_argument("--n-phases", type=int, default=N_PHASES_TO_SHOW_DEFAULT,
                         help="Number of representative phases to overlay per subplot.")
    parser.add_argument("--data-dir", type=str, default=None,
                         help="Override the default output directory to load from.")
    parser.add_argument("--out-dir", type=str, default=None,
                         help=f"Override where plots are written. Defaults to {SNR_OUT_DIR}.")
    args = parser.parse_args()
    main(source=args.source, rotation_mode=args.rotation_mode, variant=args.variant,
         data_dir=args.data_dir, out_dir=args.out_dir, n_phases_to_show=args.n_phases,
         texp_hr=args.texp_hr)
