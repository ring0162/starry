"""
Build the multi-wavelength spherical-harmonic surface map for Proxima b's
simulated Earth-like surface directly from HAMSTER DOY081 hyperspectral
reflectance data (Roccetti et al. 2024), using the smoothing value tuned
via `find_minimal_smoothing()` (reflect_corrections.py) against this same
map, at a handful of representative wavelengths.

DOY081 (March 22, right at the equinox) was chosen because it is the only
day found (of the available HAMSTER files) with zero masked pixels at
every wavelength -- see this session's DOY-coverage scan. DOY002
(originally used for the ringing investigation) has 72%-masked Arctic
coverage at that time of year (deep Northern-hemisphere polar night).

Fits HAMSTER's full native wavelength grid directly -- 211 channels,
400-2500 nm at 10 nm spacing -- rather than resampling down to a coarser
instrument grid first; any resampling to match a specific instrument's
resolving power is left for downstream analysis of the resulting flux
spectra to do, not baked into the surface map itself.

This is a SEPARATE, one-time preprocessing script, not run as part of
`proxima_phase_grid.py`'s main orchestration loop, for a specific reason:
fitting 211 wavelength channels sequentially, each via a fresh
`starry.Map.load()` call, accumulates enough theano-compiled-artifact
memory within a single process to risk an OOM kill on this machine (8 GB
RAM) -- confirmed empirically this session, where a similar ~70-fit run
(the `hamster_ringing_test.py` per-wavelength ringing sweep) died mid-way
through its second wavelength's fits. Processing wavelengths in small
per-subprocess batches isolates that memory growth: each subprocess gets a
fresh interpreter and theano cache, well within the machine's ceiling.

Usage:
    python build_hamster_surface_map.py             # full build (coordinator)
    python build_hamster_surface_map.py --batch A B  # worker mode (internal)

Output: doy081_surface_map.npz, containing:
    y (nwav, (ydeg+1)**2), amp (nwav,), wav (nwav,) [microns],
    ydeg, smoothing, bin_deg
"""

import argparse
import os
import sys
import subprocess

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
# reflect_dev_dir is starry/extensions/reflect_dev_dir -- three levels below
# the repo root that needs to be on sys.path for `starry.extensions...`
# imports to resolve. Computed from __file__ (not hardcoded) so this works
# from any checkout/worktree, not just the one this was written in.
sys.path.insert(0, os.path.abspath(os.path.join(OUT_DIR, "..", "..", "..")))

import numpy as np
OUTPUT_SUBDIR = os.path.join(OUT_DIR, "hamster_ringing_test_output")
CUBE_CACHE = os.path.join(OUTPUT_SUBDIR, "doy081_binned_cube.npz")
MAP_CACHE = os.path.join(OUTPUT_SUBDIR, "doy081_surface_map.npz")

YDEG = 20
BIN_DEG = 2.5
# Fixed, single smoothing value for all wavelength channels. Chosen from a
# find_minimal_smoothing() sweep across 8 representative wavelengths
# (400-2400 nm), which gave individually-optimal values in a narrow
# 0.055-0.071 range; 0.07 sits at/near the upper end of that range
# (matching 700nm's and 1600nm's own optima), erring slightly conservative
# to control the one wavelength (400nm) whose individually-optimal
# smoothing still let the reconstruction overshoot to ~1.06 (see
# check_fixed_smoothing verification run in this session).
SMOOTHING = 0.07

BATCH_SIZE = 12  # wavelengths per subprocess call -- well within the safe
                  # zone observed this session (a ~70-single-fit run was
                  # already risky; 12 is comfortably safe on 8 GB RAM).


def resampled_cube():
    """
    Load the cached spatially-binned (2.5 deg) HAMSTER DOY081 cube (see
    scratchpad build_doy081_cube.py from this session; native 211
    wavelength channels, 400-2500 nm) at HAMSTER's own native wavelength
    grid -- no spectral resampling. Any resampling to a coarser/different
    grid (e.g. to match an instrument's resolving power) is left for
    downstream analysis to do on the resulting flux spectra, not baked
    into the surface map itself.
    """
    if not os.path.exists(CUBE_CACHE):
        raise FileNotFoundError(
            f"{CUBE_CACHE} not found -- build the binned HAMSTER cube first "
            f"(see this session's build_doy081_cube.py)."
        )

    data = np.load(CUBE_CACHE)
    cube = data["cube"].astype(np.float64)  # (n_native_wav, nlat, nlon)
    wav = data["wavelength_nm"] / 1000.0  # native grid, microns
    # Native data is bounded [0, 1] (HAMSTER's own valid range) by
    # construction (see build_doy081_cube.py); clip defensively against
    # any float32->float64 cast noise at the boundary.
    cube = np.clip(cube, 0.0, 1.0)
    return wav, cube


def run_batch(start, end, ydeg, smoothing, batch_tag):
    """Fit wavelength channels [start, end) and save their y/amp arrays."""
    import starry
    starry.config.lazy = False
    starry.config.quiet = True

    wav, cube = resampled_cube()
    ny = (ydeg + 1) ** 2
    y_out = np.zeros((end - start, ny))
    amp_out = np.zeros(end - start)

    for i, wl in enumerate(range(start, end)):
        m = starry.Map(ydeg=ydeg, reflected=True)
        m.load(cube[wl], smoothing=smoothing, force_psd=True)
        y_out[i] = np.asarray(m.y)
        amp_out[i] = m.amp
        print(f"  [batch {start}-{end}] wl={wl} ({wav[wl]:.3f} um): "
              f"amp={m.amp:.5f}", flush=True)

    out_path = os.path.join(OUTPUT_SUBDIR, f"_batch_{batch_tag}_{start}_{end}.npz")
    np.savez(out_path, y=y_out, amp=amp_out, start=start, end=end)
    print(f"  wrote {out_path}", flush=True)


def main(ydeg=YDEG, smoothing=SMOOTHING, batch_size=BATCH_SIZE, map_cache=MAP_CACHE):
    # Larger ydeg means larger per-fit coefficient arrays/compiled graphs;
    # scale the batch size down accordingly to stay within the same
    # empirically-safe memory envelope observed at ydeg=20 (batch_size=12).
    batch_size = min(batch_size, max(4, int(round(12 * (21.0 / (ydeg + 1)) ** 2))))
    batch_tag = f"ydeg{ydeg}"

    wav, cube = resampled_cube()
    nwav = len(wav)
    print(f"Wavelength grid: {nwav} channels, {wav[0]:.3f}-{wav[-1]:.3f} um "
          f"(HAMSTER native resolution, 10nm linear spacing)", flush=True)
    print(f"Surface grid: {cube.shape[1]} x {cube.shape[2]} ({BIN_DEG} deg bins)", flush=True)
    print(f"ydeg={ydeg}, smoothing={smoothing} (fixed across all wavelengths)", flush=True)
    print(f"Processing in batches of {batch_size} wavelengths "
          f"({len(range(0, nwav, batch_size))} subprocess calls)...", flush=True)

    batch_starts = list(range(0, nwav, batch_size))
    for bstart in batch_starts:
        bend = min(bstart + batch_size, nwav)
        print(f"\n--- Launching subprocess for wavelengths {bstart}-{bend} (ydeg={ydeg}) ---", flush=True)
        subprocess.run(
            [sys.executable, __file__, "--batch", str(bstart), str(bend),
             "--ydeg", str(ydeg), "--smoothing", str(smoothing), "--batch-tag", batch_tag],
            check=True,
        )

    ny = (ydeg + 1) ** 2
    y_full = np.zeros((nwav, ny))
    amp_full = np.zeros(nwav)
    for bstart in batch_starts:
        bend = min(bstart + batch_size, nwav)
        batch_path = os.path.join(OUTPUT_SUBDIR, f"_batch_{batch_tag}_{bstart}_{bend}.npz")
        d = np.load(batch_path)
        y_full[bstart:bend] = d["y"]
        amp_full[bstart:bend] = d["amp"]
        os.remove(batch_path)

    np.savez_compressed(
        map_cache, y=y_full, amp=amp_full, wav=wav,
        ydeg=ydeg, smoothing=smoothing, bin_deg=BIN_DEG,
    )
    print(f"\nWrote {map_cache}", flush=True)
    print(f"amp range across all wavelengths: [{amp_full.min():.5f}, {amp_full.max():.5f}]", flush=True)
    print("\nMAP BUILD COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", nargs=2, type=int, default=None,
                         help="Internal worker mode: fit wavelengths [A, B).")
    parser.add_argument("--ydeg", type=int, default=YDEG)
    parser.add_argument("--smoothing", type=float, default=SMOOTHING)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--map-cache", type=str, default=MAP_CACHE)
    parser.add_argument("--batch-tag", type=str, default="default")
    args = parser.parse_args()
    if args.batch:
        run_batch(int(args.batch[0]), int(args.batch[1]), args.ydeg, args.smoothing, args.batch_tag)
    else:
        main(ydeg=args.ydeg, smoothing=args.smoothing, batch_size=args.batch_size, map_cache=args.map_cache)
