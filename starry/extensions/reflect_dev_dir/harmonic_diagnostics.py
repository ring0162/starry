"""
Harmonic/Fourier decomposition diagnostics (spec section 7) for Proxima b
reflected-light simulation output.

For each (obliquity, inclination, wavelength channel), the underlying
decomposition -- the discrete Fourier transform of flux vs. the periodic
grid variable (theta_orb for proxima_phase_grid.py's orbital-phase grid,
theta_rot0 for proxima_rotational_phase_grid.py's rotational-phase grid),
the resulting power spectrum, and the number of harmonics needed to
capture a variance threshold (99% default) of the AC power -- is computed
by `harmonic_decomposition()` in proxima_phase_grid.py and reused
unchanged by both grid scripts (it only needs a (n_periodic_points, nwav)
array, so it applies equally to either periodic axis).

This module aggregates that per-combination decomposition across the full
3x4 (obliquity x inclination) grid and plots it two ways this file can be
used:

  1. Live, from an already-completed in-memory `all_results` dict, via
     `harmonic_data_from_live_results()` -- called from
     proxima_phase_grid.py / proxima_rotational_phase_grid.py's
     `main()`/`make_summary_plots()` right after a run, so these plots are
     generated automatically on every full run.
  2. Standalone, from HDF5 files already written to disk by a prior run,
     via `load_harmonic_data_orbital()`/`load_harmonic_data_rotational()`
     and this file's CLI -- no need to re-run the simulation to (re)plot.

Both paths build the same canonical `harmonic_data` dict and hand it to
the same plotting functions, so there is exactly one implementation of
each plot regardless of where the data came from.

Usage (standalone):
    python harmonic_diagnostics.py --source orbital
    python harmonic_diagnostics.py --source rotational --rotation-mode tidally_locked
    python harmonic_diagnostics.py --source rotational --rotation-mode sidereal_24h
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
HARMONIC_OUT_DIR = os.path.join(_THIS_DIR, "harmonic_diagnostics_output")


# ---------------------------------------------------------------------------
# Canonical harmonic_data structure
# ---------------------------------------------------------------------------
def harmonic_data_from_live_results(all_results, wav, source, rotation_mode=None,
                                       variant="glint_on"):
    """
    Build the canonical harmonic_data dict from an in-memory `all_results`
    dict as produced by proxima_phase_grid.py's or
    proxima_rotational_phase_grid.py's `main()` (`all_results[obl][inc]`
    holding each combination's `process_combination`/
    `process_rotation_combination` return dict).
    """
    harm_key = "harmonic" if variant == "glint_on" else "harmonic_glint_off"
    obliquities = sorted(all_results.keys())
    inclinations = sorted(next(iter(all_results.values())).keys())

    retained, power, n_periodic, vis_frac = {}, {}, {}, {}
    for obl in obliquities:
        for inc in inclinations:
            res = all_results[obl][inc]
            harm = res[harm_key]
            retained[(obl, inc)] = harm["retained_harmonics"]
            power[(obl, inc)] = harm["power"]
            n_periodic[(obl, inc)] = harm["ntheta"]
            if "iwa_visible" in res:  # orbital grid: per-theta_orb boolean array
                vis_frac[(obl, inc)] = float(np.mean(res["iwa_visible"]))
            elif "visible_fraction" in res:  # rotational grid: per-phase fraction array
                vis_frac[(obl, inc)] = float(np.mean(res["visible_fraction"]))

    return dict(
        source=source, rotation_mode=rotation_mode, variant=variant, wav=wav,
        obliquities=obliquities, inclinations=inclinations,
        retained_harmonics=retained, power_spectrum=power,
        n_periodic_points=n_periodic, visible_fraction=vis_frac,
    )


def load_harmonic_data_orbital(data_dir=None, variant="glint_on"):
    """Load harmonic_decomposition_{variant} results from every
    proxima_grid_obl*.h5 file (proxima_phase_grid.py output) in `data_dir`."""
    data_dir = data_dir or ORBITAL_DATA_DIR
    paths = sorted(glob.glob(os.path.join(data_dir, "proxima_grid_obl*.h5")))
    if not paths:
        raise FileNotFoundError(f"No proxima_grid_obl*.h5 files found in {data_dir}")

    retained, power, n_periodic, vis_frac = {}, {}, {}, {}
    wav = None
    obliquities = []
    inclinations_set = set()
    for path in paths:
        with h5py.File(path, "r") as f:
            if wav is None:
                wav = f["wav_um"][:]
            obl = float(f.attrs["obliquity_deg"])
            obliquities.append(obl)
            inclination_deg = f["inclination_deg"][:]
            n_theta = f["theta_orb_deg"].shape[0]
            power_all = f[f"harmonic_decomposition_{variant}/power_spectrum"][:]
            retained_all = f[f"harmonic_decomposition_{variant}/retained_harmonic_count"][:]
            iwa_vis = f["grid/iwa_visible"][:]
            for i, inc in enumerate(inclination_deg):
                inc = float(inc)
                inclinations_set.add(inc)
                retained[(obl, inc)] = retained_all[i]
                power[(obl, inc)] = power_all[i]
                n_periodic[(obl, inc)] = n_theta
                vis_frac[(obl, inc)] = float(np.mean(iwa_vis[i]))
        print(f"  loaded {path} (obliquity={obl} deg)", flush=True)

    return dict(
        source="orbital", rotation_mode=None, variant=variant, wav=wav,
        obliquities=sorted(obliquities), inclinations=sorted(inclinations_set),
        retained_harmonics=retained, power_spectrum=power,
        n_periodic_points=n_periodic, visible_fraction=vis_frac,
    )


def load_harmonic_data_rotational(rotation_mode, data_dir=None, variant="glint_on"):
    """Load harmonic_decomposition_{variant} results from every
    proxima_rot_grid_{rotation_mode}_obl*.h5 file (proxima_rotational_phase_grid.py
    output) in `data_dir`."""
    data_dir = data_dir or ROTATIONAL_DATA_DIR
    paths = sorted(glob.glob(os.path.join(data_dir, f"proxima_rot_grid_{rotation_mode}_obl*.h5")))
    if not paths:
        raise FileNotFoundError(
            f"No proxima_rot_grid_{rotation_mode}_obl*.h5 files found in {data_dir}"
        )

    retained, power, n_periodic, vis_frac = {}, {}, {}, {}
    wav = None
    obliquities = []
    inclinations_set = set()
    for path in paths:
        with h5py.File(path, "r") as f:
            if wav is None:
                wav = f["wav_um"][:]
            obl = float(f.attrs["obliquity_deg"])
            obliquities.append(obl)
            inclination_deg = f["inclination_deg"][:]
            n_phases = f["theta_rot0_deg"].shape[0]
            power_all = f[f"harmonic_decomposition_{variant}/power_spectrum"][:]
            retained_all = f[f"harmonic_decomposition_{variant}/retained_harmonic_count"][:]
            vis_frac_all = f["visible_fraction"][:]
            for i, inc in enumerate(inclination_deg):
                inc = float(inc)
                inclinations_set.add(inc)
                retained[(obl, inc)] = retained_all[i]
                power[(obl, inc)] = power_all[i]
                n_periodic[(obl, inc)] = n_phases
                vis_frac[(obl, inc)] = float(np.mean(vis_frac_all[i]))
        print(f"  loaded {path} (obliquity={obl} deg)", flush=True)

    return dict(
        source="rotational", rotation_mode=rotation_mode, variant=variant, wav=wav,
        obliquities=sorted(obliquities), inclinations=sorted(inclinations_set),
        retained_harmonics=retained, power_spectrum=power,
        n_periodic_points=n_periodic, visible_fraction=vis_frac,
    )


def _source_label(data):
    label = data["source"]
    if data["rotation_mode"]:
        label += f"_{data['rotation_mode']}"
    return label


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_retained_harmonics_heatmap(data, save_path, normalize=False):
    """
    Median (over wavelength) retained-harmonic count vs (obliquity,
    inclination). If `normalize`, divides by the Nyquist limit
    (n_periodic_points // 2) first -- raw counts are NOT comparable across
    grids with very different sampling density (1074 theta_orb points vs.
    72 or 8 theta_rot0 points), but the Nyquist-normalized fraction is.
    """
    obliquities = data["obliquities"]
    inclinations = data["inclinations"]
    heat = np.full((len(inclinations), len(obliquities)), np.nan)
    for j, obl in enumerate(obliquities):
        for i, inc in enumerate(inclinations):
            key = (obl, inc)
            if key not in data["retained_harmonics"]:
                continue
            val = float(np.median(data["retained_harmonics"][key]))
            if normalize:
                nyquist = max(1, data["n_periodic_points"][key] // 2)
                val = val / nyquist
            heat[i, j] = val

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(heat, aspect="auto", origin="lower")
    ax.set_xticks(range(len(obliquities)))
    ax.set_xticklabels([f"{o:g}" for o in obliquities])
    ax.set_yticks(range(len(inclinations)))
    ax.set_yticklabels([f"{i:.1f}" for i in inclinations])
    ax.set_xlabel("Obliquity (deg)")
    ax.set_ylabel("Inclination (deg)")
    label = "fraction of Nyquist limit" if normalize else "count"
    ax.set_title(f"Median retained-harmonic {label}\n{_source_label(data)}, {data['variant']}")
    plt.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def plot_power_spectrum_by_inclination(data, save_path):
    """
    Wavelength-mean AC power spectrum vs harmonic number, one subplot per
    obliquity, one line per inclination anchor -- directly shows how
    harmonic content varies with inclination regime (near-DC-only as
    i -> i_min, richer content near 45 deg, altered/truncated content in
    the IWA-masked regime near i_max).
    """
    obliquities = data["obliquities"]
    inclinations = data["inclinations"]
    fig, axs = plt.subplots(len(obliquities), 1, figsize=(8, 3.2 * len(obliquities)))
    if len(obliquities) == 1:
        axs = [axs]

    for ax, obl in zip(axs, obliquities):
        for inc in inclinations:
            key = (obl, inc)
            if key not in data["power_spectrum"]:
                continue
            power = data["power_spectrum"][key]  # (nfreq, nwav)
            mean_ac_power = np.mean(power[1:], axis=1)  # AC only, wavelength-averaged
            harmonics = np.arange(1, len(mean_ac_power) + 1)
            vis = data["visible_fraction"].get(key, np.nan)
            ax.semilogy(harmonics, mean_ac_power + 1e-300,
                         label=f"i={inc:.1f} deg (vis={vis:.2f})")
        ax.set_ylabel(f"obl={obl:g} deg\nmean AC power")
        ax.set_xlabel("Harmonic number")
        ax.legend(fontsize=7)

    fig.suptitle(f"Power spectrum vs inclination regime -- {_source_label(data)}, {data['variant']}")
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def plot_retained_harmonics_vs_inclination(data, save_path):
    """
    Median retained-harmonic count vs inclination, one line per obliquity,
    with the IWA-visible fraction overlaid on a twin axis -- summarizes how
    harmonic-content requirements track the inclination regime (and, via
    the visible-fraction overlay, how much of that is explained by IWA
    masking specifically) in one plot.
    """
    obliquities = data["obliquities"]
    inclinations = data["inclinations"]

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax2 = ax1.twinx()
    for obl in obliquities:
        med = [
            float(np.median(data["retained_harmonics"][(obl, inc)]))
            if (obl, inc) in data["retained_harmonics"] else np.nan
            for inc in inclinations
        ]
        ax1.plot(inclinations, med, "o-", label=f"obl={obl:g} deg")
    for obl in obliquities:
        vis = [data["visible_fraction"].get((obl, inc), np.nan) for inc in inclinations]
        ax2.plot(inclinations, vis, "x--", color="0.6", alpha=0.6)

    ax1.set_xlabel("Inclination (deg)")
    ax1.set_ylabel("Median retained-harmonic count")
    ax2.set_ylabel("IWA-visible fraction (dashed gray)", color="0.5")
    ax2.tick_params(axis="y", colors="0.5")
    ax1.legend(fontsize=8)
    ax1.set_title(f"Retained harmonics vs inclination -- {_source_label(data)}, {data['variant']}")
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def plot_harmonic_diagnostics(data, out_dir=HARMONIC_OUT_DIR):
    """Generate the full set of harmonic diagnostic plots for `data`
    (see harmonic_data_from_live_results/load_harmonic_data_*), writing
    them to `out_dir`."""
    os.makedirs(out_dir, exist_ok=True)
    tag = f"{_source_label(data)}_{data['variant']}"

    plot_retained_harmonics_heatmap(
        data, os.path.join(out_dir, f"harmonic_heatmap_{tag}.png"), normalize=False,
    )
    plot_retained_harmonics_heatmap(
        data, os.path.join(out_dir, f"harmonic_heatmap_normalized_{tag}.png"), normalize=True,
    )
    plot_power_spectrum_by_inclination(
        data, os.path.join(out_dir, f"harmonic_power_spectrum_{tag}.png"),
    )
    plot_retained_harmonics_vs_inclination(
        data, os.path.join(out_dir, f"harmonic_vs_inclination_{tag}.png"),
    )
    print(f"Wrote harmonic diagnostic plots ({tag}) to {out_dir}", flush=True)


# ---------------------------------------------------------------------------
# Standalone CLI
# ---------------------------------------------------------------------------
def main(source="rotational", rotation_mode="tidally_locked", variant="glint_on",
         data_dir=None, out_dir=None):
    out_dir = out_dir or HARMONIC_OUT_DIR
    print(f"Loading {source} harmonic-decomposition results (variant={variant})...", flush=True)
    if source == "orbital":
        data = load_harmonic_data_orbital(data_dir=data_dir, variant=variant)
    elif source == "rotational":
        data = load_harmonic_data_rotational(rotation_mode, data_dir=data_dir, variant=variant)
    else:
        raise ValueError(f"Unknown source: {source!r}")

    print(f"Loaded {len(data['obliquities'])} obliquities x {len(data['inclinations'])} "
          f"inclinations.", flush=True)
    plot_harmonic_diagnostics(data, out_dir=out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source", choices=["orbital", "rotational"], default="rotational",
        help="Which simulation output to load: 'orbital' (proxima_phase_grid.py) or "
             "'rotational' (proxima_rotational_phase_grid.py). Default 'rotational'.",
    )
    parser.add_argument(
        "--rotation-mode", choices=["tidally_locked", "resonant_3_2", "sidereal_24h", "sidereal_8h", "sidereal_72h"], default="tidally_locked",
        help="Only used when --source=rotational.",
    )
    parser.add_argument("--variant", choices=["glint_on", "glint_off"], default="glint_on")
    parser.add_argument("--data-dir", type=str, default=None,
                         help="Override the default output directory to load from.")
    parser.add_argument("--out-dir", type=str, default=None,
                         help=f"Override where plots are written. Defaults to {HARMONIC_OUT_DIR}.")
    args = parser.parse_args()
    main(source=args.source, rotation_mode=args.rotation_mode, variant=args.variant,
         data_dir=args.data_dir, out_dir=args.out_dir)
