"""
Test whether spatially binning real hyperspectral Earth albedo data down to
a resolution matched to the spherical-harmonic fit's own resolvable scale
reduces ringing, using actual HAMSTER (Roccetti et al. 2024) data.

HAMSTER ("Hyperspectral Albedo Maps dataset with high Spatial and TEmporal
Resolution") provides, for a chosen day of year, per-pixel spectral albedo
on a native 0.05-degree lat/lon grid at 211 wavelengths (400-2500 nm, 10 nm
steps). One day's file is ~3 GB (3600 x 7200 x 211 float32), so this script
never loads more than one wavelength slice (~100 MB) into memory at a time.

This directly tests the discussion from this session's ringing-check work:
ringing/`force_psd`-driven contrast collapse is caused by sharp, spatially
coherent, high-contrast reflectance boundaries relative to the spherical
harmonic fit's resolvable scale -- not simply by "how many boundaries" a
map has. `starry.Map.load()`'s own downsampling targets ~4*ydeg samples
across 360 degrees (~80 samples, i.e. ~4.5 deg/pixel, at ydeg=20), so this
script bin-averages the native HAMSTER grid down to a range of candidate
resolutions (both finer and coarser than that natural target) and measures
ringing severity at each, using the exact reconstruction methodology
validated in reflect_corrections.py's `SpectralMap.check_ringing()`:

    image_reconstructed(lat, lon) = amp * pi * (P(lat, lon) @ y)

fit both with and without `force_psd=True`, reporting:
- overshoot/undershoot of the raw (pre-force_psd) fit beyond the data's own
  true [min, max] -- the actual measure of whether ydeg=20 resolves this
  map's boundaries without Gibbs artifacts.
- contrast_retained -- the fraction of the raw fit's peak-to-peak spread
  that survives `force_psd`'s correction, i.e. how much real contrast gets
  silently discarded to enforce physical bounds.

Does NOT use the `SpectralMap`/discrete-surface-type machinery: HAMSTER
gives a continuous per-pixel spectrum, not a small number of surface-type
IDs with associated spectra, so this works directly with `starry.Map` on
the real, continuous binned reflectance field -- which is the actually
relevant thing to test, rather than SpectralMap's synthetic worst-case
per-ID stress test.
"""

import os
import sys
import time

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
# reflect_dev_dir is starry/extensions/reflect_dev_dir -- three levels below
# the repo root that needs to be on sys.path for `starry.extensions...`
# imports to resolve. Computed from __file__ (not hardcoded) so this works
# from any checkout/worktree, not just the one this was written in.
sys.path.insert(0, os.path.abspath(os.path.join(_THIS_DIR, "..", "..", "..")))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import netCDF4 as nc
import numpy as np
from scipy.ndimage import distance_transform_edt

import starry

starry.config.lazy = False
starry.config.quiet = True

OUT_DIR = _THIS_DIR
DATA_DIR = os.path.join(OUT_DIR, "hamster_ringing_test_output")

# Arbitrary, representative day -- HAMSTER data exists per-DOY; any single
# day is fine per the request ("pull a day").
HAMSTER_PATH = "/Volumes/AndrewEXT/hamster/kXZksootPPjK6XC/DOY002.nc"

YDEG = 20  # fixed, per the user's constraint (Luger et al. numerical
           # concerns above ydeg ~25) -- this script never varies ydeg.
NATIVE_DEG = 0.05  # HAMSTER's native grid spacing

# Candidate bin sizes: from well below starry.Map.load()'s own natural
# target resolution (~4*ydeg samples across 360 deg = ~4.5 deg/pixel at
# ydeg=20) up to comfortably coarser than it.
BIN_SIZES_DEG = [0.25, 0.5, 1.0, 2.5, 5.0]

# A handful of representative wavelengths spanning HAMSTER's 400-2500 nm
# range, chosen to span low- and high-contrast spectral regimes (e.g. NIR
# vegetation/water contrast is typically much larger than visible).
TEST_WAVELENGTHS_NM = [500.0, 700.0, 1600.0]


def load_native_wavelength_slice(nc_path, wav_nm):
    """
    Read one wavelength's full-globe native-resolution (0.05 deg) albedo
    slice from a HAMSTER DOYxxx.nc file. HAMSTER's on-disk chunking is
    (lat, lon, wvl)-blocked with small wvl-chunks, so slicing a single
    wavelength index only touches a small fraction of the file's total
    chunk volume (~100 MB result, ~10s of seconds of I/O for a ~3 GB file)
    rather than requiring the full ~22 GB in memory.
    """
    ds = nc.Dataset(nc_path, "r")
    lat_native = np.asarray(ds.variables["Latitude"][:])  # descending, 90->-90
    lon_native = np.asarray(ds.variables["Longitude"][:])  # ascending, -180->180
    wvl = np.asarray(ds.variables["Wavelength"][:])
    wav_idx = int(np.argmin(np.abs(wvl - wav_nm)))

    t0 = time.time()
    data = ds.variables["Black_Sky_Albedo"][:, :, wav_idx]
    read_s = time.time() - t0
    ds.close()

    mask = np.ma.getmaskarray(data) if np.ma.is_masked(data) else np.zeros(data.shape, dtype=bool)
    data = np.asarray(np.ma.filled(data, np.nan), dtype=np.float64)

    # Nearest-neighbor fill of masked pixels (mostly polar-night gaps at
    # this DOY). Deliberately NOT a constant fill: a constant fill value
    # would inject its own artificial sharp boundary at the mask edge,
    # confounding the very ringing measurement this script is trying to
    # make. Nearest-neighbor extends the closest valid data smoothly
    # across the gap instead.
    if np.any(mask):
        _, (iy, ix) = distance_transform_edt(mask, return_indices=True)
        data = data[iy, ix]

    # Reorient to starry's convention (row 0 = lat -90, ascending; lon
    # ascending -180 -> 180 -- lon is already ascending in this file).
    if lat_native[0] > lat_native[-1]:
        data = data[::-1, :]
        lat_native = lat_native[::-1]

    return dict(
        data=data, lat=lat_native, lon=lon_native, wav_idx=wav_idx,
        wav_actual_nm=float(wvl[wav_idx]), masked_fraction=float(np.mean(mask)),
        read_seconds=read_s,
    )


def block_average(data, native_deg, bin_deg):
    """Block-mean-average a native-resolution 2D grid down to `bin_deg`."""
    block = int(round(bin_deg / native_deg))
    nlat, nlon = data.shape
    assert nlat % block == 0 and nlon % block == 0, (
        f"bin_deg={bin_deg} (block={block}) does not evenly divide the "
        f"native grid ({nlat} x {nlon})"
    )
    nlat_out, nlon_out = nlat // block, nlon // block
    reshaped = data.reshape(nlat_out, block, nlon_out, block)
    return np.nanmean(reshaped, axis=(1, 3))


def ringing_test(albedo_2d, ydeg=YDEG, smoothing=0.0):
    """
    Fit `albedo_2d` (ascending lat, [-90,90] x [-180,180], values in
    [0, 1]) with a reflected=True starry.Map at the given ydeg, both with
    and without force_psd, using the exact reconstruction methodology
    validated in reflect_corrections.py's SpectralMap.check_ringing():
    image_reconstructed = amp * pi * (P(lat, lon) @ y).
    """
    nlat, nlon = albedo_2d.shape
    lat_rad = np.linspace(-90, 90, nlat) * np.pi / 180
    lon_rad = np.linspace(-180, 180, nlon) * np.pi / 180
    lon_grid, lat_grid = np.meshgrid(lon_rad, lat_rad)

    def fit_and_reconstruct(force_psd):
        m = starry.Map(ydeg=ydeg, reflected=True)
        m.load(albedo_2d, smoothing=smoothing, force_psd=force_psd)
        P = np.asarray(m.ops.P(lat_grid.flatten(), lon_grid.flatten()))
        recon = np.pi * m.amp * (P.dot(np.asarray(m.y)))
        # starry.Map.load() downsamples the input if it's finer than its
        # own ~4*ydeg-sample target (scipy.ndimage.zoom); report whether
        # that happened so results are interpretable.
        downsampled = (nlon > 4 * ydeg)
        return m.amp, recon.reshape(nlat, nlon), downsampled

    amp_raw, recon_raw, downsampled = fit_and_reconstruct(force_psd=False)
    amp_psd, recon_psd, _ = fit_and_reconstruct(force_psd=True)

    true_min, true_max = float(np.nanmin(albedo_2d)), float(np.nanmax(albedo_2d))
    overshoot = max(0.0, float(recon_raw.max()) - true_max)
    undershoot = max(0.0, true_min - float(recon_raw.min()))

    raw_spread = float(recon_raw.max() - recon_raw.min())
    psd_spread = float(recon_psd.max() - recon_psd.min())
    contrast_retained = 1.0 if raw_spread == 0 else psd_spread / raw_spread

    return dict(
        overshoot=overshoot, undershoot=undershoot, contrast_retained=contrast_retained,
        true_min=true_min, true_max=true_max,
        recon_raw=recon_raw, recon_psd=recon_psd,
        amp_raw=amp_raw, amp_psd=amp_psd,
        nlat=nlat, nlon=nlon, downsampled_by_load=downsampled,
    )


def _per_wav_csv_path(wav_nm):
    return os.path.join(DATA_DIR, f"ringing_{int(round(wav_nm))}nm.csv")


def _per_wav_npz_path(wav_nm):
    return os.path.join(DATA_DIR, f"example_maps_{int(round(wav_nm))}nm.npz")


def run_one_wavelength(wav_nm):
    """
    Process a single wavelength's full bin-size sweep, in isolation. Run as
    its own subprocess by the coordinator (see main()): this machine has
    only 8 GB RAM and theano appears to accumulate compiled-graph state
    across repeated starry.Map(...).load() calls without releasing it --
    a single wavelength's ~10 distinct (bin size x force_psd) map fits was
    fine, but starting a second wavelength on top of that accumulated
    state triggered an OOM kill (exit 137, no Python traceback) in the
    original single-process version of this script. Isolating each
    wavelength in its own interpreter sidesteps this entirely -- all of a
    subprocess's memory, including theano's cache, is reclaimed by the OS
    when it exits.
    """
    import gc

    print(f"\n=== [{wav_nm:.0f} nm] Loading native-resolution slice ===", flush=True)
    native = load_native_wavelength_slice(HAMSTER_PATH, wav_nm)
    print(f"  Actual wavelength: {native['wav_actual_nm']:.0f} nm "
          f"(index {native['wav_idx']}), read in {native['read_seconds']:.1f}s, "
          f"masked fraction={native['masked_fraction']:.3f}", flush=True)

    rows = []
    example_arrays = {}  # f"{bin_deg}" -> arrays, saved to one npz per wavelength

    for bin_deg in BIN_SIZES_DEG:
        binned = block_average(native["data"], NATIVE_DEG, bin_deg)
        nlat, nlon = binned.shape
        r = ringing_test(binned)
        status = "note: load() downsampled further" if r["downsampled_by_load"] else "load() used as-is"
        print(
            f"  [{wav_nm:.0f} nm] bin={bin_deg:>4.2f} deg (grid {nlat}x{nlon}, {status}): "
            f"overshoot={r['overshoot']:.4f} undershoot={r['undershoot']:.4f} "
            f"contrast_retained={r['contrast_retained']:.3f} "
            f"(true range [{r['true_min']:.3f}, {r['true_max']:.3f}])",
            flush=True,
        )
        rows.append(dict(
            wav_nm=native["wav_actual_nm"], bin_deg=bin_deg, nlat=nlat, nlon=nlon,
            overshoot=r["overshoot"], undershoot=r["undershoot"],
            contrast_retained=r["contrast_retained"],
            downsampled_by_load=r["downsampled_by_load"],
            true_min=r["true_min"], true_max=r["true_max"],
        ))
        if bin_deg in (min(BIN_SIZES_DEG), 2.5, max(BIN_SIZES_DEG)):
            example_arrays[f"binned_{bin_deg}"] = binned
            example_arrays[f"recon_psd_{bin_deg}"] = r["recon_psd"]
        del r, binned
        gc.collect()

    del native
    gc.collect()

    csv_path = _per_wav_csv_path(wav_nm)
    with open(csv_path, "w") as fh:
        fh.write("wav_nm,bin_deg,nlat,nlon,overshoot,undershoot,contrast_retained,"
                 "downsampled_by_load,true_min,true_max\n")
        for row in rows:
            fh.write(
                f"{row['wav_nm']:.0f},{row['bin_deg']},{row['nlat']},{row['nlon']},"
                f"{row['overshoot']:.5f},{row['undershoot']:.5f},"
                f"{row['contrast_retained']:.5f},{row['downsampled_by_load']},"
                f"{row['true_min']:.5f},{row['true_max']:.5f}\n"
            )
    np.savez_compressed(_per_wav_npz_path(wav_nm), **example_arrays)
    print(f"  [{wav_nm:.0f} nm] wrote {csv_path} and example-maps npz.", flush=True)


def combine_and_plot():
    """Combine each wavelength's per-process CSV/npz outputs into the final summary table and plots."""
    results = []
    for wav_nm in TEST_WAVELENGTHS_NM:
        with open(_per_wav_csv_path(wav_nm)) as fh:
            header = fh.readline().strip().split(",")
            for line in fh:
                vals = line.strip().split(",")
                row = dict(zip(header, vals))
                row = dict(
                    wav_nm=float(row["wav_nm"]), bin_deg=float(row["bin_deg"]),
                    nlat=int(row["nlat"]), nlon=int(row["nlon"]),
                    overshoot=float(row["overshoot"]), undershoot=float(row["undershoot"]),
                    contrast_retained=float(row["contrast_retained"]),
                    downsampled_by_load=row["downsampled_by_load"] == "True",
                    true_min=float(row["true_min"]), true_max=float(row["true_max"]),
                )
                results.append(row)

    csv_path = os.path.join(DATA_DIR, "ringing_vs_binsize.csv")
    with open(csv_path, "w") as fh:
        fh.write("wav_nm,bin_deg,nlat,nlon,overshoot,undershoot,contrast_retained,"
                 "downsampled_by_load,true_min,true_max\n")
        for row in results:
            fh.write(
                f"{row['wav_nm']:.0f},{row['bin_deg']},{row['nlat']},{row['nlon']},"
                f"{row['overshoot']:.5f},{row['undershoot']:.5f},"
                f"{row['contrast_retained']:.5f},{row['downsampled_by_load']},"
                f"{row['true_min']:.5f},{row['true_max']:.5f}\n"
            )
    print(f"\nWrote {csv_path}", flush=True)

    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    for wav_nm in TEST_WAVELENGTHS_NM:
        rows = [r for r in results if abs(r["wav_nm"] - wav_nm) < 1]
        rows.sort(key=lambda r: r["bin_deg"])
        bins = [r["bin_deg"] for r in rows]
        axs[0].plot(bins, [r["contrast_retained"] for r in rows], "o-", label=f"{wav_nm:.0f} nm")
        axs[1].plot(bins, [max(r["overshoot"], r["undershoot"]) for r in rows], "o-", label=f"{wav_nm:.0f} nm")
    axs[0].axhline(0.5, color="k", ls="--", lw=1, label="check_ringing() default tol")
    axs[0].set_xlabel("Bin size (deg)")
    axs[0].set_ylabel("contrast_retained")
    axs[0].set_title("Contrast retained after force_psd vs. bin size")
    axs[0].legend(fontsize=8)
    axs[1].set_xlabel("Bin size (deg)")
    axs[1].set_ylabel("max(overshoot, undershoot)")
    axs[1].set_title("Raw (pre-force_psd) ringing vs. bin size")
    axs[1].legend(fontsize=8)
    axs[1].axhline(0.15, color="k", ls="--", lw=1, label="check_ringing() default tol")
    fig.tight_layout()
    fig.savefig(os.path.join(DATA_DIR, "ringing_vs_binsize.png"), dpi=130)
    plt.close(fig)

    show_wav = TEST_WAVELENGTHS_NM[len(TEST_WAVELENGTHS_NM) // 2]
    # Matches the set of bin sizes run_one_wavelength() actually saved
    # arrays for (see its `bin_deg in (min(...), 2.5, max(...))` check).
    show_bins = sorted({min(BIN_SIZES_DEG), 2.5, max(BIN_SIZES_DEG)} & set(BIN_SIZES_DEG))
    npz = np.load(_per_wav_npz_path(show_wav))
    fig, axs = plt.subplots(len(show_bins), 2, figsize=(11, 4 * len(show_bins)))
    if len(show_bins) == 1:
        axs = axs[None, :]
    for row, bin_deg in enumerate(show_bins):
        binned = npz[f"binned_{bin_deg}"]
        recon_psd = npz[f"recon_psd_{bin_deg}"]
        im0 = axs[row, 0].imshow(binned, origin="lower", extent=[-180, 180, -90, 90],
                                   vmin=0, vmax=1, cmap="viridis")
        axs[row, 0].set_title(f"Input (binned to {bin_deg} deg)")
        plt.colorbar(im0, ax=axs[row, 0], fraction=0.025)
        im1 = axs[row, 1].imshow(recon_psd, origin="lower", extent=[-180, 180, -90, 90],
                                   vmin=0, vmax=1, cmap="viridis")
        axs[row, 1].set_title(f"ydeg={YDEG} fit (force_psd), {bin_deg} deg bin")
        plt.colorbar(im1, ax=axs[row, 1], fraction=0.025)
    fig.suptitle(f"HAMSTER albedo near {show_wav:.0f} nm, DOY002")
    fig.tight_layout()
    fig.savefig(os.path.join(DATA_DIR, "example_maps.png"), dpi=130)
    plt.close(fig)

    print("\nDone. See:", flush=True)
    print(f"  {csv_path}", flush=True)
    print(f"  {os.path.join(DATA_DIR, 'ringing_vs_binsize.png')}", flush=True)
    print(f"  {os.path.join(DATA_DIR, 'example_maps.png')}", flush=True)


def main():
    import argparse
    import subprocess

    os.makedirs(DATA_DIR, exist_ok=True)

    if not os.path.exists(HAMSTER_PATH):
        raise FileNotFoundError(
            f"HAMSTER file not found at {HAMSTER_PATH} -- is the external "
            f"volume mounted?"
        )

    parser = argparse.ArgumentParser()
    parser.add_argument("--wavelength", type=float, default=None,
                         help="Internal: process only this one wavelength (nm), then exit.")
    args = parser.parse_args()

    if args.wavelength is not None:
        run_one_wavelength(args.wavelength)
        return

    print(f"Using HAMSTER day-of-year file: {HAMSTER_PATH}", flush=True)
    print(f"Fixed ydeg={YDEG}; bin sizes to test: {BIN_SIZES_DEG} deg; "
          f"wavelengths: {TEST_WAVELENGTHS_NM} nm", flush=True)
    print("Running each wavelength in its own subprocess (memory isolation "
          "-- see run_one_wavelength() docstring).", flush=True)

    for wav_nm in TEST_WAVELENGTHS_NM:
        print(f"\n--- Launching subprocess for {wav_nm:.0f} nm ---", flush=True)
        subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--wavelength", str(wav_nm)],
            check=True,
        )

    combine_and_plot()


if __name__ == "__main__":
    main()
