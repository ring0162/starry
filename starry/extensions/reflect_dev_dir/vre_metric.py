"""
Vegetation red edge (VRE) metric for the simulated reflectance spectra, following
the definition used in the paper cited for this analysis
(https://iopscience.iop.org/article/10.3847/1538-4357/abd6ff):

    VRE = (Ri - Rr) / Rr

    Rr = mean reflectance in the 667-682 nm band   (inside the chlorophyll absorption)
    Ri = mean reflectance in the 730-755 nm band   (the NIR plateau just past the edge)

Both bands are inclusive of their endpoints and the mean is an unweighted mean over
the wavelength PIXELS that fall in the band. NOTE this pipeline's native grid is
10 nm spaced (400-2500 nm), so the bands hold only 2 pixels (670, 680 nm) and 3
pixels (730, 740, 750 nm) -- a coarse band average. A band with no pixel at all
(e.g. a user-restricted or much coarser wavelength grid) gives NaN rather than a
silently wrong value, and so does Rr <= 0 (VRE is undefined there).

This module has no dependency on `starry`, so it runs anywhere h5py + numpy are
available (e.g. on a cluster without the full starry/theano stack).

Two uses:

  * `compute_vre(wav_nm, reflectance)` is imported by proxima_rotational_phase_grid.py,
    which writes `vre_glint_{on,off}` (plus the `Rr`/`Ri` band means) into every
    rotational-grid HDF5 as each simulation finishes.

  * Run as a script to compute the same thing for grid files that ALREADY exist
    (written before this metric was added), without modifying them. Writes one CSV
    per file next to it (or in --out-dir) with one row per (inclination, starting
    phase):

        python vre_metric.py proxima_rotational_phase_grid_output/proxima_rot_grid_*.h5
        python vre_metric.py --out-dir vre_tables  <files...>
"""

import argparse
import csv
import glob
import os

import h5py
import numpy as np

RR_BAND_NM = (667.0, 682.0)  # "red" reference band, inside the chlorophyll absorption
RI_BAND_NM = (730.0, 755.0)  # NIR band past the red edge


def band_mean(wav_nm, reflectance, band_nm):
    """Mean of `reflectance` (last axis = wavelength) over wav in [band_nm[0], band_nm[1]]
    (inclusive). NaN (not an exception) if no pixel falls in the band."""
    wav_nm = np.asarray(wav_nm, dtype=float)
    mask = (wav_nm >= band_nm[0]) & (wav_nm <= band_nm[1])
    if not mask.any():
        shape = np.shape(reflectance)[:-1]
        return np.full(shape, np.nan)
    return np.mean(np.asarray(reflectance, dtype=float)[..., mask], axis=-1)


def compute_vre(wav_nm, reflectance, rr_band_nm=RR_BAND_NM, ri_band_nm=RI_BAND_NM):
    """
    VRE = (Ri - Rr) / Rr for `reflectance` of shape (..., nwav), with `wav_nm` the
    matching 1-D wavelength array in NANOMETERS. Returns (vre, Rr, Ri), each of shape
    reflectance.shape[:-1]. VRE is NaN wherever Rr <= 0 or not finite.
    """
    rr = band_mean(wav_nm, reflectance, rr_band_nm)
    ri = band_mean(wav_nm, reflectance, ri_band_nm)
    with np.errstate(divide="ignore", invalid="ignore"):
        vre = np.where(rr > 0, (ri - rr) / rr, np.nan)
    return vre, rr, ri


def vre_for_file(path, variants=("glint_on", "glint_off")):
    """Read-only: VRE for every (inclination, starting phase) in one rotational-grid HDF5.
    Returns a dict with the wavelength-band metadata and, per variant, arrays of shape
    (n_inc, n_phases). Only rotational-grid files carry `reflectance_{variant}`."""
    with h5py.File(path, "r") as f:
        wav_nm = f["wav_um"][:].astype(float) * 1000.0
        out = dict(
            path=path,
            obliquity_deg=float(f.attrs["obliquity_deg"]),
            inclination_deg=f["inclination_deg"][:],
            theta_rot0_deg=f["theta_rot0_deg"][:],
        )
        for v in variants:
            vre, rr, ri = compute_vre(wav_nm, f[f"reflectance_{v}"][:])
            out[v] = dict(vre=vre, Rr=rr, Ri=ri)
    return out


def write_csv(res, csv_path, variants=("glint_on", "glint_off")):
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        header = ["obliquity_deg", "inclination_deg", "theta_rot0_deg"]
        for v in variants:
            header += [f"vre_{v}", f"Rr_{v}", f"Ri_{v}"]
        w.writerow(header)
        for i, inc in enumerate(res["inclination_deg"]):
            for j, th in enumerate(res["theta_rot0_deg"]):
                row = [res["obliquity_deg"], inc, th]
                for v in variants:
                    row += [res[v]["vre"][i, j], res[v]["Rr"][i, j], res[v]["Ri"][i, j]]
                w.writerow(row)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="+", help="rotational-grid HDF5 file(s) (globs ok)")
    ap.add_argument("--out-dir", default=None,
                    help="where to write the CSVs (default: next to each input file)")
    args = ap.parse_args()
    paths = sorted(p for pat in args.files for p in (glob.glob(pat) or [pat]))
    for p in paths:
        res = vre_for_file(p)
        out_dir = args.out_dir or os.path.dirname(os.path.abspath(p))
        os.makedirs(out_dir, exist_ok=True)
        csv_path = os.path.join(out_dir, os.path.basename(p).replace(".h5", "_vre.csv"))
        write_csv(res, csv_path)
        v = res["glint_on"]["vre"]
        print(f"{os.path.basename(p)}: VRE(glint_on) median={np.nanmedian(v):.4f} "
              f"min={np.nanmin(v):.4f} max={np.nanmax(v):.4f} -> {csv_path}", flush=True)
