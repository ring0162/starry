"""
Build the HAMSTER DOY081 surface map with an INDEPENDENTLY-OPTIMIZED
smoothing value per wavelength channel (all 211, 400-2500nm), rather than
the single fixed value used by build_hamster_surface_map.py.

For each channel: run find_minimal_smoothing() (reflect_corrections.py) to
locate that channel's own contrast-maximizing smoothing, then do one final
fit at that value (force_psd=True) to get the y/amp coefficients actually
used in the map.

Timing (measured this session, ydeg=20, one channel): ~90s for the
find_minimal_smoothing search (52 fits) + ~2s for the final fit. Across
211 channels, plus per-subprocess Python/theano startup overhead, this is
a multi-hour job (~5.5-6 hours) -- run in the background.

Memory safety: each channel's ~53 fits runs in its OWN subprocess (one
channel per subprocess), matching the safe zone repeatedly confirmed this
session (single-wavelength find_minimal_smoothing calls never OOM'd;
multi-wavelength ones in a single process did, twice). This is
DELIBERATELY more conservative than build_hamster_surface_map.py's
multi-channel batches, since higher fit-count-per-process is exactly what
triggered the earlier failures.

Resumable: each channel's result is written to its own small per-channel
.npz file as soon as it's done; the coordinator skips channels whose file
already exists, so an interrupted run can just be restarted with the same
command. Run again after `main()` completes to combine into the final
combined cache.

Usage:
    python build_hamster_surface_map_per_wavelength.py              # coordinator (resumable)
    python build_hamster_surface_map_per_wavelength.py --channel N  # worker mode (internal)
    python build_hamster_surface_map_per_wavelength.py --combine    # combine per-channel files into final cache
"""

import argparse
import os
import sys
import subprocess
import time

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
# reflect_dev_dir is starry/extensions/reflect_dev_dir -- three levels below
# the repo root that needs to be on sys.path for `starry.extensions...`
# imports to resolve. Computed from __file__ (not hardcoded) so this works
# from any checkout/worktree, not just the one this was written in.
sys.path.insert(0, os.path.abspath(os.path.join(OUT_DIR, "..", "..", "..")))

import numpy as np
OUTPUT_SUBDIR = os.path.join(OUT_DIR, "hamster_ringing_test_output")
CUBE_CACHE = os.path.join(OUTPUT_SUBDIR, "doy081_binned_cube.npz")
PER_CHANNEL_DIR = os.path.join(OUTPUT_SUBDIR, "per_wavelength_smoothing_channels")
MAP_CACHE = os.path.join(OUTPUT_SUBDIR, "doy081_surface_map_per_wavelength_smoothing.npz")

YDEG = 20
SMOOTHING_MAX = 0.2
SMOOTHING_TOL = 0.003


def resampled_cube():
    if not os.path.exists(CUBE_CACHE):
        raise FileNotFoundError(f"{CUBE_CACHE} not found.")
    data = np.load(CUBE_CACHE)
    cube = data["cube"].astype(np.float64)
    wav = data["wavelength_nm"] / 1000.0
    cube = np.clip(cube, 0.0, 1.0)
    return wav, cube


def channel_path(wl):
    return os.path.join(PER_CHANNEL_DIR, f"channel_{wl:03d}.npz")


def run_channel(wl):
    """Find the optimal smoothing for channel `wl`, fit at that value, save."""
    import starry
    starry.config.lazy = False
    starry.config.quiet = True
    from starry.extensions.reflect_dev_dir.reflect_corrections import find_minimal_smoothing

    wav, cube = resampled_cube()
    image = cube[wl]

    t0 = time.time()
    result = find_minimal_smoothing(
        image, YDEG, smoothing_max=SMOOTHING_MAX, smoothing_tol=SMOOTHING_TOL, verbose=False,
    )
    smoothing = result["smoothing"]

    m = starry.Map(ydeg=YDEG, reflected=True)
    m.load(image, smoothing=smoothing, force_psd=True)
    y = np.asarray(m.y)
    amp = float(m.amp)
    dt = time.time() - t0

    best_row = [row for row in result["sweep"] if abs(row["smoothing"] - smoothing) < 1e-6]
    recon_max = best_row[0]["recon_psd_max"] if best_row else float("nan")

    os.makedirs(PER_CHANNEL_DIR, exist_ok=True)
    np.savez(
        channel_path(wl), wl=wl, wav_um=wav[wl], y=y, amp=amp,
        smoothing=smoothing, smoothing_ringing_free=result["smoothing_ringing_free"],
        converged=result["converged"], recon_max=recon_max, elapsed_s=dt,
    )
    print(f"  [channel {wl:03d}] {wav[wl]:.3f} um: smoothing={smoothing:.4f} "
          f"(ringing_free={result['smoothing_ringing_free']:.4f}), amp={amp:.5f}, "
          f"recon_max={recon_max:.4f}, {dt:.1f}s", flush=True)


def combine():
    wav, cube = resampled_cube()
    nwav = len(wav)
    ny = (YDEG + 1) ** 2
    y_full = np.zeros((nwav, ny))
    amp_full = np.zeros(nwav)
    smoothing_full = np.zeros(nwav)
    smoothing_ringing_free_full = np.zeros(nwav)
    recon_max_full = np.zeros(nwav)
    missing = []
    for wl in range(nwav):
        p = channel_path(wl)
        if not os.path.exists(p):
            missing.append(wl)
            continue
        d = np.load(p)
        y_full[wl] = d["y"]
        amp_full[wl] = d["amp"]
        smoothing_full[wl] = d["smoothing"]
        smoothing_ringing_free_full[wl] = d["smoothing_ringing_free"]
        recon_max_full[wl] = d["recon_max"]

    if missing:
        print(f"WARNING: {len(missing)} channels still missing: {missing[:20]}"
              f"{'...' if len(missing) > 20 else ''}. Run the coordinator again "
              f"to fill them in before combining.", flush=True)
        return False

    np.savez_compressed(
        MAP_CACHE, y=y_full, amp=amp_full, wav=wav, ydeg=YDEG,
        smoothing=smoothing_full, smoothing_ringing_free=smoothing_ringing_free_full,
        recon_max=recon_max_full, bin_deg=2.5,
    )
    print(f"Wrote {MAP_CACHE}", flush=True)
    print(f"smoothing range: [{smoothing_full.min():.4f}, {smoothing_full.max():.4f}], "
          f"median={np.median(smoothing_full):.4f}", flush=True)
    print(f"amp range: [{amp_full.min():.5f}, {amp_full.max():.5f}]", flush=True)
    return True


def main():
    wav, cube = resampled_cube()
    nwav = len(wav)
    os.makedirs(PER_CHANNEL_DIR, exist_ok=True)

    remaining = [wl for wl in range(nwav) if not os.path.exists(channel_path(wl))]
    print(f"Per-wavelength smoothing optimization: {nwav} channels total, "
          f"{nwav - len(remaining)} already done, {len(remaining)} remaining.", flush=True)
    print(f"Estimated remaining time: ~{len(remaining) * 95 / 60:.0f} minutes "
          f"(~95s/channel including subprocess overhead).", flush=True)

    t_start = time.time()
    for i, wl in enumerate(remaining):
        subprocess.run(
            [sys.executable, __file__, "--channel", str(wl)],
            check=True,
        )
        if (i + 1) % 10 == 0:
            elapsed = time.time() - t_start
            rate = elapsed / (i + 1)
            eta_min = rate * (len(remaining) - i - 1) / 60
            print(f"  progress: {i + 1}/{len(remaining)} channels this run "
                  f"({elapsed / 60:.1f} min elapsed, ~{eta_min:.0f} min remaining)", flush=True)

    print(f"\nAll channels processed in {(time.time() - t_start) / 60:.1f} min this run.", flush=True)
    print("Combining into final cache...", flush=True)
    combine()
    print("\nPER-WAVELENGTH MAP BUILD COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--channel", type=int, default=None, help="Internal worker mode.")
    parser.add_argument("--combine", action="store_true", help="Combine existing per-channel files only.")
    args = parser.parse_args()
    if args.channel is not None:
        run_channel(args.channel)
    elif args.combine:
        combine()
    else:
        main()
