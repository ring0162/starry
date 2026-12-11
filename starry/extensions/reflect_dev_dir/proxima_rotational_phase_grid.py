"""
Proxima Centauri b rotational-phase co-added-spectrum grid.

Compares a single 10-hour observing run's reflected spectrum (co-adding all
15-minute, 1-minute-oversampled exposures taken during the run) across a
grid of different STARTING planet rotational phases, at fixed orbital
position: each run is timed so the planet is at quadrature (phase angle
alpha = arccos(z/r) = 90 deg) at mid-run, 5 hours in. Run under any of
three rotation-period assumptions -- tidally locked (prot=porb), a 3:2
spin-orbit resonance (prot=(2/3)*porb, as observed for Mercury -- the
planet completes 3 rotations for every 2 orbits, so it rotates faster than
it orbits without being synchronous), and a 24-hour sidereal rotation --
over the same coarse obliquity/inclination grid and the same HAMSTER
DOY081 (Roccetti et al. 2024) Earth surface map as `proxima_phase_grid.py`.

Design principle (same as proxima_phase_grid.py): reuse starry's own
orbital/rotational geometry and this repo's own already-vetted primitives
rather than re-deriving or duplicating them. Specifically reused, unchanged,
from `proxima_phase_grid.py`: `compute_chunk` (oversampled diffuse+glint
flux and per-point geometry), `compute_inclination_anchors`,
`build_noise_context`/`compute_snr` (ELT noise model), and
`build_hamster_specmap_and_stellar_spectrum` (the HAMSTER surface map).

Key physical facts this script relies on:
- Orbital position (x, y, z, hence the phase angle alpha) depends only on
  orbital inclination (`orb_inc`), not on obliquity or rotation period --
  see `Planet.get_system_positions`, which only calls
  `self.system.position(t)` from the star/planet Keplerian elements (`obl`
  is a map-only property). So the quadrature timing is found once per
  inclination and reused across every obliquity and rotation-mode
  combination at that inclination.
- `prot` and `porb` are independent `Planet` constructor parameters, so
  switching between rotation-period assumptions is a single `prot` change;
  no orbital-geometry code differs between modes.
- A single run's sub-observer-longitude sweep width is
  360*(run_duration_hr/24)/prot_days, entirely independent of orbital
  motion. Starting rotational phases are spaced at less than this sweep
  width (default 50% overlap) so consecutive runs' surface coverage
  overlaps and the full 360 deg of longitude is covered without gaps.
- Non-synchronous spin-orbit resonances like 3:2 are a purely eccentric-
  orbit phenomenon (see e.g. Goldreich & Peale 1966): for a circular orbit
  the tidal torque has only one stable equilibrium, exact 1:1 (synchronous)
  rotation, since the orbital angular velocity never varies. An eccentric
  orbit's angular velocity is highest at periapsis (Kepler's second law),
  and tidal coupling is strongest there too, so a spin rate that is fast
  enough to match the *periapsis* angular velocity -- rather than the mean
  motion -- can also be a stable equilibrium. This script sets e=0
  elsewhere (see SEMI_A_AU/build_planet_for_run), so the 3:2 mode here is
  a kinematic "what if" (fixing prot=(2/3)*porb by hand, matching Mercury's
  actual ratio) rather than a self-consistently tidally-evolved state for
  this system.

Usage:
    python proxima_rotational_phase_grid.py --rotation-mode tidally_locked
    python proxima_rotational_phase_grid.py --rotation-mode resonant_3_2
    python proxima_rotational_phase_grid.py --rotation-mode sidereal_24h
    python proxima_rotational_phase_grid.py --rotation-mode sidereal_8h
    python proxima_rotational_phase_grid.py --rotation-mode sidereal_72h
    python proxima_rotational_phase_grid.py --test --rotation-mode tidally_locked  # smoke test
"""

import argparse
import datetime
import json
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
import h5py
import numpy as np

import starry

starry.config.lazy = False
starry.config.quiet = True

from starry.extensions.reflect_dev_dir.reflect_corrections import (
    Planet, _bilinear_sample, _doppler_shift_rows,
)
from starry.extensions.reflect_dev_dir.proxima_phase_grid import (
    OUT_DIR, SLIT_EFF_DIR,
    P_ORB_DAYS, SEMI_A_AU, DIST_PC, RSTAR_RSUN, MSINI_MEARTH, M_MAX_MEARTH,
    D_TELESCOPE_M, IWA_TEST_WAV_NM, AU_KM, RSUN_KM,
    OBLIQUITIES_DEG, CADENCE_MIN, OVERSAMPLE_N, OVERSAMPLE_ORDER,
    CONVERGENCE_VARIANCE_THRESHOLD,
    compute_inclination_anchors, compute_chunk, oversample_stencil,
    build_noise_context, compute_snr, resolution_element_rpow,
    build_hamster_specmap_and_stellar_spectrum, build_kofman_specmap_and_stellar_spectrum,
    KOFMAN_YDEG_DEFAULT, harmonic_decomposition, _git_commit,
)
from starry.extensions.reflect_dev_dir.vre_metric import (
    compute_vre, RR_BAND_NM, RI_BAND_NM,
)

SURFACE_MODEL_BUILDERS = {
    "hamster": build_hamster_specmap_and_stellar_spectrum,
    "kofman": build_kofman_specmap_and_stellar_spectrum,
}
SURFACE_MAP_ID_TEXT = {
    "hamster": (
        "HAMSTER DOY081.nc (Roccetti et al. 2024 hyperspectral Earth albedo, "
        "March equinox, 0% masked pixels), spatially binned to 2.5 deg -- see "
        "build_hamster_surface_map.py / HAMSTER_MAP_CACHE in "
        "proxima_phase_grid.py for the exact ydeg/smoothing used."
    ),
    "kofman": (
        "Kofman et al. (2024) 5-class surface classification (ocean, snow, "
        "soil, forest, grass -- pre-mixed into ocean/continent-composite/"
        "cloud/snow SpectralMap regions), see earth_kofman2024_reflection.py "
        "/ build_kofman_specmap_and_stellar_spectrum in proxima_phase_grid.py."
    ),
}

DATA_DIR = os.path.join(OUT_DIR, "proxima_rotational_phase_grid_output")
CODE_VERSION_DATE = datetime.datetime.now().isoformat()

# ---------------------------------------------------------------------------
# Section 1: fixed scenario parameters
# ---------------------------------------------------------------------------
RUN_DURATION_HR = 10.0
N_EXP_PER_RUN = int(round(RUN_DURATION_HR * 60.0 / CADENCE_MIN))  # 40

ROTATION_MODES = {
    "tidally_locked": P_ORB_DAYS,          # prot = porb = 11.18465 days
    "resonant_3_2": (2.0 / 3.0) * P_ORB_DAYS,  # 3:2 spin-orbit resonance (as
                                             # for Mercury): 3 rotations per
                                             # 2 orbits, prot = (2/3)*porb =
                                             # 7.4564 days -- faster than the
                                             # orbit but not synchronous.
    "sidereal_24h": 1.0,                    # prot = 1 day, independent of porb
    "sidereal_8h": 1.0 / 3.0,               # prot = 8 hours (1/3 day)
    "sidereal_72h": 3.0,                    # prot = 3 days
}

OVERLAP_FRACTION = 0.5  # fallback: consecutive starting-phase run windows
                         # overlap by this fraction of a single run's
                         # rotational sweep, if no explicit step is given.
STEP_DEG_BY_MODE = {
    "tidally_locked": 5.0,    # -> 72 starting phases (sweep=13.41 deg/run,
                               #    so still >60% overlap between neighbors)
    "resonant_3_2": 8.0,       # -> 45 starting phases (sweep=20.12 deg/run,
                               #    ~60% overlap between neighbors)
    "sidereal_24h": 45.0,      # -> 8 starting phases (sweep=150 deg/run,
                               #    still 70% overlap between neighbors)
    "sidereal_8h": 360.0,      # sweep=450 deg/run > 360, so compute_rotational_
                               #    phase_grid() collapses this to ONE starting
                               #    phase (every run already sees the full
                               #    surface); step is unused
    "sidereal_72h": 15.0,      # -> 24 starting phases (sweep=50 deg/run,
                               #    70% overlap between neighbors)
}
QUADRATURE_SCAN_N = 7201  # theta_orb scan resolution for root-finding alpha=90
QUADRATURE_DEGENERATE_TOL_DEG = 0.5  # if alpha never departs this far from
                                      # 90 deg across the whole orbit (true
                                      # for near-face-on inclinations),
                                      # quadrature is degenerate -- every
                                      # phase is ~quadrature already.

PROGRESS_EVERY = 8  # live-plot/log refresh cadence, in # of starting phases

N_SNAPSHOT_PHASES = 10  # cap on per-combination surface/glint-region
                          # snapshot subplots for dense starting-phase grids
                          # (e.g. 72 for tidally_locked) -- evenly spaced
                          # across the grid, all composited into one file.


# ---------------------------------------------------------------------------
# Section 2: quadrature timing (orbital phase_init at which alpha=90 deg)
# ---------------------------------------------------------------------------
def find_quadrature_phase_init(specmap, scalarmap, star_spec, inclination_deg,
                                 n_scan=QUADRATURE_SCAN_N,
                                 degenerate_tol_deg=QUADRATURE_DEGENERATE_TOL_DEG):
    """
    Find the orbital phase (starry's native `phase`, i.e. the `theta_orb`
    of proxima_phase_grid.py) at which the phase angle
    alpha = arccos(z/r) first crosses 90 deg (quadrature) ascending,
    scanning from phase=0.

    Position depends only on orbital inclination, not on obliquity or
    rotation period (see module docstring), so this is computed once per
    inclination and reused across every obliquity/rotation-mode
    combination at that inclination.

    Returns (phase_init_quad_deg, diagnostics_dict).
    """
    # obl/prot/theta_init are irrelevant to orbital position; harmless
    # placeholders. phase_init=0 makes theta_orb_scan equal planet.get_phase(t)
    # directly (matches build_theta_orb_grid/build_planet's convention).
    planet = Planet(
        specmap, scalarmap,
        Rp=1.07 * 6371.0, Rstar=RSTAR_RSUN * RSUN_KM, star_spec=star_spec,
        semi_a=SEMI_A_AU * AU_KM, dist=DIST_PC,
        phase_init=0.0, theta_init=0.0,
        prot=P_ORB_DAYS, porb=P_ORB_DAYS,
        obl=0.0, p_inc=inclination_deg, orb_inc=inclination_deg, ecc=0.0,
    )
    theta_orb_scan = np.linspace(0.0, 360.0, n_scan, endpoint=False)
    t_scan_min = theta_orb_scan / 360.0 * P_ORB_DAYS * 24.0 * 60.0
    x, y, z, _ = planet.get_system_positions(t_scan_min)
    r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    alpha_deg = np.degrees(np.arccos(np.clip(z / r, -1.0, 1.0)))
    dev = alpha_deg - 90.0
    max_abs_dev = float(np.max(np.abs(dev)))

    diagnostics = dict(inclination_deg=float(inclination_deg), max_abs_dev_deg=max_abs_dev)

    if max_abs_dev < degenerate_tol_deg:
        diagnostics["degenerate"] = True
        diagnostics["note"] = (
            f"alpha stays within {max_abs_dev:.3f} deg of 90 across the whole "
            f"orbit (near-face-on inclination) -- quadrature is degenerate; "
            f"using theta_orb=90 deg by convention."
        )
        return 90.0, diagnostics

    sign = np.sign(dev)
    crossings = np.where((sign[:-1] < 0) & (sign[1:] >= 0))[0]
    diagnostics["degenerate"] = False
    if len(crossings) == 0:
        idx = int(np.argmin(np.abs(dev)))
        diagnostics["fallback"] = "nearest_point_no_ascending_crossing"
        return float(theta_orb_scan[idx]), diagnostics

    i0 = int(crossings[0])
    i1 = i0 + 1 if i0 + 1 < n_scan else 0
    th0 = theta_orb_scan[i0]
    th1 = theta_orb_scan[i1] if i1 != 0 else 360.0
    d0, d1 = dev[i0], dev[i1]
    frac = -d0 / (d1 - d0)
    theta_quad = th0 + frac * (th1 - th0)
    diagnostics["n_crossings_found"] = int(len(crossings))
    return float(theta_quad), diagnostics


# ---------------------------------------------------------------------------
# Section 3: overlapping starting-rotational-phase grid
# ---------------------------------------------------------------------------
def compute_rotational_phase_grid(prot_days, run_duration_hr=RUN_DURATION_HR,
                                    step_deg=None, overlap_frac=OVERLAP_FRACTION):
    """
    Starting rotational phase grid for a `run_duration_hr`-long run. If
    `step_deg` is given, starting phases are spaced exactly that far apart
    (rounded to the nearest divisor of 360 deg); otherwise they're spaced so
    consecutive runs' sub-observer-longitude sweeps overlap by
    `overlap_frac` of a single run's sweep width. Either way this
    guarantees full 360-deg surface coverage with redundancy, not just
    edge-to-edge tiling, as long as `step_deg` < the sweep width.

    Returns (theta_rot0_deg, sweep_deg, actual_step_deg, actual_overlap_frac,
    n_phases).
    """
    sweep_deg = 360.0 * (run_duration_hr / 24.0) / prot_days
    if sweep_deg >= 360.0:
        # A single run already spans (at least) a full rotation -- one
        # starting phase suffices; every starting phase would see the
        # entire surface within that one run anyway.
        return np.array([0.0]), sweep_deg, 360.0, 1.0, 1

    if step_deg is None:
        step_deg = sweep_deg * (1.0 - overlap_frac)
    n_phases = max(1, int(np.ceil(360.0 / step_deg)))
    theta_rot0 = np.linspace(0.0, 360.0, n_phases, endpoint=False)
    actual_step_deg = 360.0 / n_phases
    actual_overlap_frac = 1.0 - actual_step_deg / sweep_deg
    return theta_rot0, sweep_deg, actual_step_deg, actual_overlap_frac, n_phases


# ---------------------------------------------------------------------------
# Section 4: per-run planet + exposure-center geometry
# ---------------------------------------------------------------------------
def run_exposure_centers_min(run_duration_hr=RUN_DURATION_HR, cadence_min=CADENCE_MIN):
    """
    N_EXP_PER_RUN evenly-spaced 15-min exposure centers spanning
    [-run_duration_hr*60/2, +run_duration_hr*60/2] minutes, symmetric about
    t=0 (mid-run) -- matches `build_planet_for_run`'s theta_init/phase_init
    convention, under which t=0 is exactly the quadrature time.
    """
    n_exp = int(round(run_duration_hr * 60.0 / cadence_min))
    half_span = n_exp * cadence_min / 2.0
    centers = np.linspace(-half_span + cadence_min / 2.0, half_span - cadence_min / 2.0, n_exp)
    return centers, n_exp


def build_planet_for_run(specmap, scalarmap, star_spec, obliquity_deg, inclination_deg,
                           prot_days, phase_init_quad_deg, theta_rot0_deg, sweep_deg,
                           ocean_mask=None):
    """
    Build a Planet for one (obliquity, inclination, rotation_mode,
    starting-phase) run. `theta_init` is set so the rotational phase
    (sub-observer longitude) at the START of the run (t=-run_duration/2)
    equals `theta_rot0_deg`; `phase_init` is the pre-computed quadrature
    orbital phase for this inclination, so the planet reaches quadrature
    exactly at mid-run (t=0).
    """
    theta_init = theta_rot0_deg + sweep_deg / 2.0
    return Planet(
        specmap, scalarmap,
        Rp=1.07 * 6371.0, Rstar=RSTAR_RSUN * RSUN_KM, star_spec=star_spec,
        semi_a=SEMI_A_AU * AU_KM, dist=DIST_PC,
        phase_init=phase_init_quad_deg, theta_init=theta_init,
        prot=prot_days, porb=P_ORB_DAYS,
        obl=obliquity_deg, p_inc=inclination_deg, orb_inc=inclination_deg,
        ecc=0.0, ocean_mask=ocean_mask,
    )


# ---------------------------------------------------------------------------
# Section 5: co-adding a run's exposures
# ---------------------------------------------------------------------------
def coadd_run(spectra, iwa_visible):
    """
    Equal-weight co-add of a run's per-exposure spectra. All exposures have
    the same t_exp, so co-adding N equal-duration exposures is a straight
    mean -- unlike `proxima_phase_grid.py`'s `smear_exposure`, which
    Simpson-weights a *sliding* window approximating a continuous integral
    over the periodic orbital-phase grid; here there is no sliding window,
    just one fixed 10-hour stack.

    Returns (full, visible_only, visible_fraction): `full` averages every
    exposure; `visible_only` averages only the IWA-visible exposures
    (renormalized), NaN if none are visible; `visible_fraction` is the
    fraction of the run's exposures that were IWA-visible.
    """
    n_exp = spectra.shape[0]
    weights = np.full(n_exp, 1.0 / n_exp)
    full = np.einsum("e,ew->w", weights, spectra)

    visible_fraction = float(np.mean(iwa_visible))
    if np.any(iwa_visible):
        w_vis = np.where(iwa_visible, weights, 0.0)
        w_vis = w_vis / np.sum(w_vis)
        visible_only = np.einsum("e,ew->w", w_vis, spectra)
    else:
        visible_only = np.full(spectra.shape[1], np.nan)

    return full, visible_only, visible_fraction


# ---------------------------------------------------------------------------
# Section 5b: perfect-reflector reference (for the reflectance-spectrum plot)
# ---------------------------------------------------------------------------
def compute_perfect_reflector_coadd(planet, t_exp_centers_min, wav,
                                       oversample=OVERSAMPLE_N, order=OVERSAMPLE_ORDER,
                                       cadence_min=CADENCE_MIN, include_orbital_doppler=True):
    """
    Idealized 100%-albedo, spatially-uniform ("perfect reflector") reference
    signal, co-added the same way as the real surface (`coadd_run`) at
    exactly the same oversampled exposure geometry (xs, ys, zs, rs; theta is
    irrelevant for a spatially-uniform map). This is the same construction
    already used by `ReflectObservation.compute_flux`'s `flux_perfect`
    (reflect_corrections.py: a fresh `starry.Map(..., reflected=True)` with
    `amp=1`, all higher-order Y coefficients left at their default zero --
    a unit-albedo Lambertian sphere) -- reused here rather than
    re-implemented, just restricted to one run's exposure geometry.

    Dividing the real co-added spectrum by this one cancels the stellar
    spectrum and 1/d^2 geometric dilution exactly (both factors are common
    to numerator and denominator), and cancels the phase-angle illumination
    factor to leading order (exactly, if the real surface's phase function
    matched a Lambert sphere's) -- leaving essentially the wavelength-
    dependent surface reflectance (see `plot_reflectance_spectra`).

    Position (x, y, z) does not depend on theta_init (rotational phase), so
    for a fixed (obliquity, inclination) combination this is identical for
    every starting phase in the grid -- callers should compute it once per
    combination, not once per phase.
    """
    dt_frac, stencil = oversample_stencil(oversample=oversample, order=order)
    dt_min = dt_frac * cadence_min
    t_fine = (t_exp_centers_min[:, None] + dt_min[None, :]).reshape(-1)
    x_fine, y_fine, z_fine, _ = planet.get_system_positions(t_fine)

    perfect_map = starry.Map(ydeg=planet.specmap.ydeg, reflected=True, nw=len(wav), wav=wav)
    perfect_map.amp = 1.0
    flux_fine = (
        perfect_map.flux(
            theta=np.zeros_like(x_fine), xs=x_fine, ys=y_fine, zs=z_fine,
            rs=planet.Rstar / planet.Rp,
        )
        * planet.star_spec
    )

    nchunk = len(t_exp_centers_min)
    nover = len(dt_min)
    nwav = flux_fine.shape[1]
    if include_orbital_doppler:
        # Same radial velocities compute_chunk() will use for the real
        # diffuse flux at these same t_fine times, so the reflectance ratio
        # (real/perfect) stays correct instead of picking up a spurious
        # artifact from shifting only one side of it.
        radial_velocity_fine = planet.get_radial_velocity(t_fine)
        flux_fine = _doppler_shift_rows(wav, flux_fine, radial_velocity_fine)
    flux_fine = flux_fine.reshape(nchunk, nover, nwav)
    spectra_perfect = np.einsum("o,tow->tw", stencil, flux_fine)

    full, _, _ = coadd_run(spectra_perfect, np.ones(nchunk, dtype=bool))
    return full


# ---------------------------------------------------------------------------
# Section 5c: surface/glint-region snapshot visualizations
# ---------------------------------------------------------------------------
def selected_phase_indices(n_phases, n_max=N_SNAPSHOT_PHASES):
    """Up to `n_max` evenly-spaced indices into a length-`n_phases` grid."""
    if n_phases <= n_max:
        return np.arange(n_phases)
    return np.linspace(0, n_phases - 1, n_max).astype(int)


def plot_surface_snapshots(planet, theta_rot0_arr, sweep_deg, rotation_mode, obliquity_deg,
                              inclination_deg, save_path):
    """
    Visualize the planet's illuminated/visible surface -- starry's own
    `Map.show()`, orthographic sky projection -- at the time center
    (mid-run, the quadrature time) of each simulated 10-hr observation, for
    up to `N_SNAPSHOT_PHASES` evenly-spaced starting rotational phases, all
    composited into one figure/file. Reuses `planet.scalarmap.show()`
    exactly as `ReflectObservation.viz_obs` already does
    (reflect_corrections.py) -- same theta/xs/ys/zs convention as
    `Planet.get_theta`/`get_system_positions`.

    Orbital position (xs, ys, zs) is the same at every starting phase
    (quadrature, fixed per combination -- see `compute_perfect_reflector_coadd`'s
    docstring); only `theta` (the sub-observer longitude at mid-run) differs
    per phase.
    """
    idx = selected_phase_indices(len(theta_rot0_arr))
    n = len(idx)
    fig, axs = plt.subplots(1, n, figsize=(1.6 * n, 2.0))
    if n == 1:
        axs = [axs]

    x0, y0, z0, _ = planet.get_system_positions(np.array([0.0]))
    for ax, ip in zip(axs, idx):
        theta_rot0 = theta_rot0_arr[ip]
        theta_mid = theta_rot0 + sweep_deg / 2.0
        planet.scalarmap.show(
            theta=theta_mid, xs=x0[0], ys=y0[0], zs=z0[0], ax=ax, projection="ortho",
        )
        ax.set_title(f"{theta_rot0:.0f} deg", fontsize=7)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        f"Surface at observation-center time\n{rotation_mode}, obliquity={obliquity_deg} deg, "
        f"inclination={inclination_deg:.1f} deg",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=130)
    plt.close(fig)


def compute_glint_patch_latlon(planet, theta_deg, xs, ys, zs, lat0_ortho, lon0_ortho, grid_n=None):
    """
    Body-frame (lat, lon, weight) of the Cox-Munk tangent-plane quadrature
    patch contributing to specular glint at one time (theta, xs, ys, zs),
    for overlaying on a rectangular map projection.

    Mirrors `Planet.specular_flux()`'s geometric patch construction
    (reflect_corrections.py) exactly, restricted to a single time point --
    duplicated here (rather than calling `specular_flux` directly) because
    that method is vectorized over many times/wavelengths and returns only
    the integrated flux, not the patch geometry itself. Keep in sync with
    `specular_flux()` if its glint model ever changes.

    `grid_n` overrides `planet.glint_grid_n` for the tangent-plane quadrature
    grid resolution. Defaults to `planet.glint_grid_n` (the same coarse grid
    -- e.g. 11x11 -- used for the actual flux integral) so this function's
    return value is faithful to the real computation by default. Callers that
    only want a smooth-looking VISUALIZATION of the weight field (not a
    faithful reproduction of the integration nodes) can pass a much finer
    `grid_n` (e.g. 51) -- purely a plotting resolution increase, since this
    function only evaluates the already-cheap analytic Cox-Munk formula and
    bilinear-samples an already-rendered image; it does not call starry's
    `render()` per-point, so raising `grid_n` doesn't add expensive starry
    calls, just more numpy array elements.

    Sky (lx, ly) -> body (lat, lon) uses the same theta=0 reference grid as
    `Map.get_latlon_grid(projection="ortho")` (passed in as `lat0_ortho`/
    `lon0_ortho`, computed once per combination since it doesn't depend on
    theta), sampled at the patch's continuous sky position via the same
    `_bilinear_sample` helper `specular_flux` itself uses for the ocean-mask
    lookup, plus a longitude shift by theta: rotation about the spin axis
    is, by definition, a pure body-frame longitude shift -- verified
    empirically this session against starry's own `render()`/
    `get_latlon_grid()` at several (inc, obl) configurations (a fixed body
    point's apparent grid longitude increases linearly with theta, so for a
    fixed sky pixel, `lon_body = lon0_grid - theta`).

    Returns None if glint is geometrically impossible at this time (no
    ocean mask configured, or the specular point isn't on the visible,
    illuminated hemisphere). Otherwise a dict with `lat`, `lon` (patch
    points, deg), `weight` (Cox-Munk P/cos_n^4), `ocean_frac` (per patch
    point), and `hx`, `hy` (sky position of the geometric specular point).
    """
    ocean_map = getattr(planet, "_ocean_mask_map", None)
    if ocean_map is None:
        return None

    s_norm = np.sqrt(xs ** 2 + ys ** 2 + zs ** 2)
    sx, sy, sz = xs / s_norm, ys / s_norm, zs / s_norm
    hx, hy, hz = sx, sy, sz + 1.0
    h_norm = np.sqrt(hx ** 2 + hy ** 2 + hz ** 2)
    if h_norm < 1e-8:
        return None
    hx, hy, hz = hx / h_norm, hy / h_norm, hz / h_norm
    cos_omega = hx * sx + hy * sy + hz * sz
    if not (cos_omega > 0 and hz > 0):
        return None

    ref = np.array([1.0, 0.0, 0.0])
    if abs(hx) > 0.9:
        ref = np.array([0.0, 1.0, 0.0])
    hvec = np.array([hx, hy, hz])
    e1 = ref - hvec * np.dot(ref, hvec)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(hvec, e1)

    n_grid = planet.glint_grid_n if grid_n is None else grid_n
    w = planet.glint_grid_width
    offsets = np.linspace(-w, w, n_grid) * planet.glint_sigma
    ga, gb = np.meshgrid(offsets, offsets, indexing="ij")
    ga = ga.ravel()
    gb = gb.ravel()

    loc = hvec[None, :] + ga[:, None] * e1[None, :] + gb[:, None] * e2[None, :]
    loc /= np.linalg.norm(loc, axis=-1, keepdims=True)
    lx, ly, lz = loc[:, 0], loc[:, 1], loc[:, 2]

    cos_i = sx * lx + sy * ly + sz * lz
    cos_r = lz
    cos_n = np.clip(hx * lx + hy * ly + hz * lz, 1e-6, 1.0)
    patch_visible = (cos_i > 0) & (cos_r > 0)

    sigma2 = planet.glint_sigma ** 2
    tan2_n = (1.0 - cos_n ** 2) / cos_n ** 2
    P = np.exp(-tan2_n / sigma2) / (np.pi * sigma2)
    weight = np.where(patch_visible, P / cos_n ** 4, 0.0)

    ocean_image = np.asarray(
        ocean_map.render(res=planet.glint_render_res, projection="ortho", theta=theta_deg)
    )
    ocean_image = np.nan_to_num(ocean_image, nan=0.0)
    ocean_frac = np.clip(_bilinear_sample(ocean_image, lx, ly), 0.0, 1.0)

    lat0_filled = np.nan_to_num(lat0_ortho, nan=1e4)
    lon0_filled = np.nan_to_num(lon0_ortho, nan=1e4)
    lat_pts = _bilinear_sample(lat0_filled, lx, ly)
    lon0_pts = _bilinear_sample(lon0_filled, lx, ly)
    # Off-disk detection can't just threshold the blended lat/lon magnitude: near the
    # limb, bilinear interpolation mixes a valid neighbor with the off-disk sentinel
    # (1e4), and that blend can land anywhere between the real value and the sentinel
    # -- e.g. a genuine lat=-70 blended with the sentinel can come out as lat=880,
    # which is unphysical but still under a magnitude threshold like >999. Instead,
    # bilinear-sample a binary on-disk mask: any point whose interpolation kernel
    # touches even one off-disk neighbor is unreliable and must be dropped.
    on_disk_mask = (~np.isnan(lat0_ortho)).astype(float)
    on_disk_frac = _bilinear_sample(on_disk_mask, lx, ly)
    off_disk = on_disk_frac < 1.0 - 1e-9
    lon_pts = ((lon0_pts - theta_deg + 180.0) % 360.0) - 180.0
    weight = np.where(off_disk, 0.0, weight)

    return dict(lat=lat_pts, lon=lon_pts, weight=weight, ocean_frac=ocean_frac, hx=hx, hy=hy)


GLINT_PLOT_GRID_N = 51  # visualization-only quadrature resolution (vs. planet.glint_grid_n=11
                        # used for the real flux integral) -- see compute_glint_patch_latlon's
                        # `grid_n` docstring. Purely a plotting-density increase, doesn't touch
                        # the actual integration grid or the flux computation.


def plot_glint_region_snapshots(planet, theta_rot0_arr, sweep_deg, rotation_mode, obliquity_deg,
                                   inclination_deg, save_path, res_map=201, res_latlon=201,
                                   grid_n=GLINT_PLOT_GRID_N):
    """
    Region of the surface map TRULY contributing to specular glint flux --
    i.e. `weight * ocean_frac` (the Cox-Munk geometric weight, masked by the
    same rendered/bilinear-sampled ocean fraction `Planet.specular_flux()`
    itself uses -- not just the geometric weight alone, which is nonzero
    over land too since land/ocean only enters the real flux integral as a
    multiplicative mask). Overlaid on a rectangular (equirectangular
    lat/lon) projection of the ocean mask, at the time center of each
    simulated observation. Same evenly-spaced-phase / single-file limit as
    `plot_surface_snapshots`.

    Rendered as a dense, color-mapped point cloud (`grid_n` x `grid_n`,
    default 51x51 -- much finer than the 11x11 grid `specular_flux()` uses
    for the actual flux integral) rather than the coarse 11x11 grid sized by
    weight alone: at 11x11 (121 points), only a handful of points end up
    large enough to be visible at all (most of the Cox-Munk weight is
    concentrated near the peak), so the plot read as a sparse scatter of
    disconnected dots rather than the smooth radial falloff the underlying
    Cox-Munk P(theta_n) actually has. Increasing the point density (cheap --
    this only evaluates the analytic Cox-Munk formula and bilinear-samples
    an already-rendered image per point, no extra starry render calls) and
    encoding intensity as color instead of marker size gives a visually
    continuous gradient while still being a faithful, densely-sampled
    evaluation of the same `weight * ocean_frac` field that determines the
    real flux -- so a genuinely land-masked-to-near-zero patch now reads as
    faded/absent, and any residual color over nominal land is a real,
    accurately-plotted (if small) feature of the ocean mask's spherical-
    harmonic fit, not an artifact of this plot.
    """
    ocean_map = getattr(planet, "_ocean_mask_map", None)
    if ocean_map is None:
        print("  (glint region snapshot skipped -- no ocean_mask configured)", flush=True)
        return

    idx = selected_phase_indices(len(theta_rot0_arr))
    n = len(idx)
    fig, axs = plt.subplots(1, n, figsize=(2.0 * n, 2.4))
    if n == 1:
        axs = [axs]

    x0, y0, z0, _ = planet.get_system_positions(np.array([0.0]))
    lat0_ortho, lon0_ortho = ocean_map.get_latlon_grid(res=res_latlon, projection="ortho")

    vmax = 0.0
    patches = []
    for ip in idx:
        theta_rot0 = theta_rot0_arr[ip]
        theta_mid = theta_rot0 + sweep_deg / 2.0
        patch = compute_glint_patch_latlon(
            planet, theta_mid, x0[0], y0[0], z0[0], lat0_ortho, lon0_ortho, grid_n=grid_n,
        )
        contrib = None
        if patch is not None:
            contrib = patch["weight"] * patch["ocean_frac"]
            vmax = max(vmax, np.max(contrib))
        patches.append((theta_rot0, theta_mid, patch, contrib))

    for ax, (theta_rot0, theta_mid, patch, contrib) in zip(axs, patches):
        rect_img = np.asarray(ocean_map.render(res=res_map, projection="rect", theta=theta_mid))
        ax.imshow(rect_img, extent=(-180, 180, -90, 90), origin="lower", cmap="Blues",
                  vmin=0, vmax=1, aspect="auto")

        if patch is not None and vmax > 0:
            # Drop points contributing negligibly (<0.5% of the brightest point across all
            # panels) so the plot isn't cluttered with technically-nonzero-but-meaningless
            # dots -- this only hides points that wouldn't be visible anyway.
            visible = contrib > 5e-3 * vmax
            if np.any(visible):
                ax.scatter(
                    patch["lon"][visible], patch["lat"][visible], c=contrib[visible],
                    cmap="Reds", vmin=0, vmax=vmax, s=6.0, alpha=0.85, linewidths=0,
                )

        ax.set_title(f"{theta_rot0:.0f} deg", fontsize=7)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        f"Glint-contributing region (rect projection, color=weight*ocean_frac)\n{rotation_mode}, "
        f"obliquity={obliquity_deg} deg, inclination={inclination_deg:.1f} deg",
        fontsize=9,
    )
    if vmax > 0:
        sm = plt.cm.ScalarMappable(cmap="Reds", norm=plt.Normalize(vmin=0, vmax=vmax))
        fig.colorbar(sm, ax=axs, orientation="horizontal", fraction=0.06, pad=0.15,
                     label="weight * ocean_frac")
    fig.savefig(save_path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Section 6: live diagnostic plots
# ---------------------------------------------------------------------------
def refresh_live_plots_rot(theta_rot0_arr, full_glint_on_so_far, n_filled, wav,
                             inclination_deg, obliquity_deg):
    wav_idx = np.linspace(0, len(wav) - 1, min(4, len(wav))).astype(int)
    fig, ax = plt.subplots(figsize=(8, 5))
    for wi in wav_idx:
        ax.plot(theta_rot0_arr[:n_filled], full_glint_on_so_far[:n_filled, wi],
                 "o-", label=f"{wav[wi]:.2f} um")
    ax.set_xlabel("Starting rotational phase theta_rot0 (deg)")
    ax.set_ylabel("Co-added flux (10 hr)")
    ax.set_title(f"Live co-added flux vs theta_rot0 -- i={inclination_deg:.1f} deg, "
                 f"obl={obliquity_deg} deg ({n_filled}/{len(theta_rot0_arr)} phases)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(DATA_DIR, "live_flux.png"), dpi=100)
    plt.close(fig)


def plot_surface_coverage(theta_rot0_arr, sweep_deg, rotation_mode, save_path):
    fig, ax = plt.subplots(figsize=(9, max(3, 0.15 * len(theta_rot0_arr))))
    for i, th0 in enumerate(theta_rot0_arr):
        ax.plot([th0, th0 + sweep_deg], [i, i], lw=4, solid_capstyle="butt",
                 color="C0", alpha=0.6)
    ax.set_xlabel("Sub-observer longitude (deg)")
    ax.set_ylabel("Run index")
    ax.set_title(f"Rotational-phase coverage ({rotation_mode}): "
                 f"{len(theta_rot0_arr)} runs, sweep={sweep_deg:.2f} deg each")
    ax.axvline(360, color="k", ls="--", lw=0.5)
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Section 7: HDF5 output
# ---------------------------------------------------------------------------
def open_output_file(rotation_mode, prot_days, obliquity_deg, n_inc, n_phases, n_exp,
                       anchors, bounds, wav, inclinations, quad_phase_init, quad_diag,
                       sweep_deg, actual_step_deg, actual_overlap_frac, theta_rot0_arr,
                       t_exp_centers_min, surface_model="hamster", file_tag=None):
    file_tag = file_tag or rotation_mode
    path = os.path.join(DATA_DIR, f"proxima_rot_grid_{file_tag}_obl{obliquity_deg:g}.h5")
    f = h5py.File(path, "w")

    f.attrs["rotation_mode"] = rotation_mode
    f.attrs["surface_model"] = surface_model
    f.attrs["prot_days"] = prot_days
    f.attrs["p_orb_days"] = P_ORB_DAYS
    f.attrs["semi_major_axis_au"] = SEMI_A_AU
    f.attrs["distance_pc"] = DIST_PC
    f.attrs["eccentricity"] = 0.0
    f.attrs["obliquity_deg"] = obliquity_deg
    f.attrs["rstar_rsun"] = RSTAR_RSUN
    f.attrs["surface_map_id"] = SURFACE_MAP_ID_TEXT[surface_model]
    f.attrs["ydeg"] = -1  # overwritten by caller with the real value
    f.attrs["iwa_mas"] = bounds["iwa_mas"]
    f.attrs["iwa_test_wavelength_nm"] = IWA_TEST_WAV_NM
    f.attrs["d_telescope_m"] = D_TELESCOPE_M
    f.attrs["msini_mearth"] = MSINI_MEARTH
    f.attrs["m_max_mearth"] = M_MAX_MEARTH
    f.attrs["inclination_anchors_deg"] = anchors
    f.attrs["i_min_deg"] = bounds["i_min"]
    f.attrs["i_star_deg"] = bounds["i_star"]
    f.attrs["i_max_deg"] = bounds["i_max"]
    f.attrs["cadence_min"] = CADENCE_MIN
    f.attrs["oversample_n"] = OVERSAMPLE_N
    f.attrs["oversample_order"] = OVERSAMPLE_ORDER
    f.attrs["run_duration_hr"] = RUN_DURATION_HR
    f.attrs["n_exp_per_run"] = n_exp
    f.attrs["run_sweep_deg"] = sweep_deg
    f.attrs["starting_phase_step_deg"] = actual_step_deg
    f.attrs["starting_phase_overlap_frac"] = actual_overlap_frac
    f.attrs["n_starting_phases"] = n_phases
    f.attrs["quadrature_convention"] = (
        "Each run is centered (t=0, mid-run) on the orbital phase at which "
        "the phase angle alpha=arccos(z/r) crosses 90 deg (quadrature), found "
        "by root-finding once per inclination (independent of obliquity/"
        "rotation period). See quadrature_phase_init_deg / "
        "quadrature_max_abs_dev_deg / quadrature_degenerate."
    )
    f.attrs["code_version_date"] = CODE_VERSION_DATE
    f.attrs["git_commit"] = _git_commit()

    f.create_dataset("wav_um", data=wav)
    f.create_dataset("theta_rot0_deg", data=theta_rot0_arr)
    f.create_dataset("t_exp_center_min", data=t_exp_centers_min)
    f.create_dataset("inclination_deg", shape=(n_inc,), maxshape=(n_inc,), dtype="f8")
    f.create_dataset(
        "quadrature_phase_init_deg",
        data=np.array([quad_phase_init[inc] for inc in inclinations]),
    )
    f.create_dataset(
        "quadrature_max_abs_dev_deg",
        data=np.array([quad_diag[inc]["max_abs_dev_deg"] for inc in inclinations]),
    )
    f.create_dataset(
        "quadrature_degenerate",
        data=np.array([quad_diag[inc]["degenerate"] for inc in inclinations], dtype="i1"),
    )

    comp_kwargs = dict(compression="gzip", compression_opts=4)
    nwav = len(wav)
    for variant in ["glint_off", "glint_on"]:
        vgrp = f.create_group(f"spectra_{variant}")
        for name in ["full", "visible_only"]:
            vgrp.create_dataset(
                name, shape=(n_inc, n_phases, nwav), maxshape=(n_inc, n_phases, nwav),
                dtype="f8", **comp_kwargs,
            )
        f.create_dataset(
            f"snr_{variant}", shape=(n_inc, n_phases, nwav),
            maxshape=(n_inc, n_phases, nwav), dtype="f8", **comp_kwargs,
        )
        f.create_dataset(
            f"noise_{variant}", shape=(n_inc, n_phases, nwav),
            maxshape=(n_inc, n_phases, nwav), dtype="f8", **comp_kwargs,
        )

    f.attrs["reflectance_note"] = (
        "reflectance_{variant} = spectra_{variant}/full / perfect_reflector_full "
        "-- the co-added signal divided by the co-added signal of an idealized "
        "unit-albedo Lambertian sphere at the same orbital geometry (see "
        "compute_perfect_reflector_coadd()), which cancels the stellar "
        "spectrum and 1/d^2 dilution exactly and the phase-angle illumination "
        "factor to leading order, isolating the wavelength-dependent surface "
        "reflectance."
    )
    f.create_dataset(
        "perfect_reflector_full", shape=(n_inc, nwav), maxshape=(n_inc, nwav),
        dtype="f8", **comp_kwargs,
    )
    for variant in ["glint_off", "glint_on"]:
        f.create_dataset(
            f"reflectance_{variant}", shape=(n_inc, n_phases, nwav),
            maxshape=(n_inc, n_phases, nwav), dtype="f8", **comp_kwargs,
        )

    # Vegetation red edge (VRE) metric, VRE = (Ri - Rr)/Rr -- see vre_metric.py for the
    # definition/bands. One value per (inclination, starting phase) per glint variant,
    # plus the two band means it's built from.
    for variant in ["glint_off", "glint_on"]:
        for name in ["vre", "vre_Rr", "vre_Ri"]:
            f.create_dataset(
                f"{name}_{variant}", shape=(n_inc, n_phases), maxshape=(n_inc, n_phases),
                dtype="f8", **comp_kwargs,
            )
    f.attrs["vre_definition"] = (
        "VRE = (Ri - Rr)/Rr computed from reflectance_{variant}; Rr = unweighted mean "
        f"reflectance over wav in [{RR_BAND_NM[0]:g}, {RR_BAND_NM[1]:g}] nm, Ri = same "
        f"over [{RI_BAND_NM[0]:g}, {RI_BAND_NM[1]:g}] nm (inclusive; see vre_metric.py). "
        "Datasets vre_{variant}, vre_Rr_{variant}, vre_Ri_{variant}."
    )
    f.attrs["vre_Rr_band_nm"] = np.array(RR_BAND_NM)
    f.attrs["vre_Ri_band_nm"] = np.array(RI_BAND_NM)

    f.create_dataset("visible_fraction", shape=(n_inc, n_phases), maxshape=(n_inc, n_phases), dtype="f8")

    f.attrs["harmonic_decomposition_note"] = (
        "DFT of the co-added signal vs. theta_rot0 (the starting-rotational- "
        "phase grid, which is periodic over 0-360 deg -- see harmonic_decomposition() "
        "in proxima_phase_grid.py, reused unchanged here). power_spectrum has "
        "n_phases//2+1 frequency bins; retained_harmonic_count is the number of "
        "harmonics needed to capture CONVERGENCE_VARIANCE_THRESHOLD of the AC "
        "power. NOTE: n_phases differs hugely by rotation_mode (72 for "
        "tidally_locked, 45 for resonant_3_2, 8 for sidereal_24h, 1 for sidereal_8h, 24 for sidereal_72h), so raw "
        "retained-harmonic counts are NOT directly comparable across rotation "
        "modes or against the "
        "orbital-phase grid's 1074-point theta_orb decomposition -- see "
        "harmonic_diagnostics.py, which also reports a Nyquist-normalized "
        "fraction for cross-grid comparison."
    )
    nfreq = n_phases // 2 + 1
    for variant in ["glint_off", "glint_on"]:
        hgrp = f.create_group(f"harmonic_decomposition_{variant}")
        hgrp.create_dataset(
            "power_spectrum", shape=(n_inc, nfreq, nwav),
            maxshape=(n_inc, nfreq, nwav), dtype="f8", **comp_kwargs,
        )
        hgrp.create_dataset(
            "retained_harmonic_count", shape=(n_inc, nwav), maxshape=(n_inc, nwav), dtype="i8"
        )
        hgrp.attrs["variance_threshold"] = CONVERGENCE_VARIANCE_THRESHOLD

    grid = f.create_group("grid")
    for name in ["theta_rot_deg", "alpha_deg", "rho_mas"]:
        grid.create_dataset(
            name, shape=(n_inc, n_phases, n_exp), maxshape=(n_inc, n_phases, n_exp), dtype="f8",
        )
    grid.create_dataset(
        "iwa_visible", shape=(n_inc, n_phases, n_exp), maxshape=(n_inc, n_phases, n_exp), dtype="i1",
    )

    return f


# ---------------------------------------------------------------------------
# Main per-(obliquity, inclination) processing: loop over starting phases
# ---------------------------------------------------------------------------
def process_rotation_combination(h5f, i_inc, inclination_deg, obliquity_deg, specmap, scalarmap,
                                    star_spec, wav, theta_rot0_arr, t_exp_centers_min, prot_days,
                                    phase_init_quad_deg, sweep_deg, log_fh, rotation_mode,
                                    ocean_mask=None, include_orbital_doppler=True, file_tag=None):
    n_phases = len(theta_rot0_arr)
    nwav = len(wav)
    n_exp = len(t_exp_centers_min)

    full_glint_off = np.zeros((n_phases, nwav))
    vis_glint_off = np.zeros((n_phases, nwav))
    full_glint_on = np.zeros((n_phases, nwav))
    vis_glint_on = np.zeros((n_phases, nwav))
    visible_fraction = np.zeros(n_phases)
    theta_rot_grid = np.zeros((n_phases, n_exp))
    alpha_grid = np.zeros((n_phases, n_exp))
    rho_grid = np.zeros((n_phases, n_exp))
    iwa_grid = np.zeros((n_phases, n_exp), dtype=bool)

    # Build the Planet ONCE for this (obliquity, inclination) combination --
    # matches proxima_phase_grid.py's process_combination, which builds one
    # Planet per combo and reuses it across every grid point. Only
    # `theta_init` (the rotational starting phase) differs between starting
    # phases in this loop; `phase_init` is fixed at the quadrature value for
    # this inclination (orbital position doesn't depend on rotational
    # phase). `theta_init` is a cheap mutable property (Planet.theta_init
    # setter in reflect_corrections.py just updates an attribute used at
    # `flux()` call time -- no Primary/Secondary/System rebuild). Rebuilding
    # a fresh Planet per starting phase instead (this script's first,
    # accidentally-much-slower version) needlessly re-ran the ocean-mask
    # map's `.load()` fit -- itself a SpectralMap-scale spherical-harmonic
    # fit -- on every one of the 72/8 iterations per combination, which
    # dominated the runtime (observed ~13s/run instead of ~1-2s/run).
    planet = build_planet_for_run(
        specmap, scalarmap, star_spec, obliquity_deg, inclination_deg,
        prot_days, phase_init_quad_deg, theta_rot0_arr[0], sweep_deg, ocean_mask=ocean_mask,
    )

    # Perfect-reflector reference (see compute_perfect_reflector_coadd):
    # position (x, y, z) doesn't depend on theta_init, so this is identical
    # for every starting phase in this combination -- compute it once here,
    # not once per phase.
    perfect_full = compute_perfect_reflector_coadd(
        planet, t_exp_centers_min, wav, include_orbital_doppler=include_orbital_doppler,
    )

    t0 = time.time()
    total_nan = 0
    total_failed = 0
    for ip, theta_rot0 in enumerate(theta_rot0_arr):
        planet.theta_init = theta_rot0 + sweep_deg / 2.0
        result = compute_chunk(
            planet, t_exp_centers_min, oversample=OVERSAMPLE_N, order=OVERSAMPLE_ORDER,
            cadence_min=CADENCE_MIN, wav=wav, include_orbital_doppler=include_orbital_doppler,
        )
        diffuse = result["spectra_diffuse"]
        glint = result["spectra_glint"]
        total = diffuse + glint
        iwa_vis = result["iwa_visible"]

        full_glint_off[ip], vis_glint_off[ip], vf = coadd_run(diffuse, iwa_vis)
        full_glint_on[ip], vis_glint_on[ip], _ = coadd_run(total, iwa_vis)
        visible_fraction[ip] = vf
        theta_rot_grid[ip] = result["theta_deg"]
        alpha_grid[ip] = result["alpha_deg"]
        rho_grid[ip] = result["rho_mas"]
        iwa_grid[ip] = iwa_vis
        total_nan += result["nan_count"]
        total_failed += result["n_failed"]

        if (ip + 1) % PROGRESS_EVERY == 0 or ip == n_phases - 1:
            elapsed = time.time() - t0
            finite = full_glint_on[ip][np.isfinite(full_glint_on[ip])]
            fmin = float(np.min(finite)) if finite.size else float("nan")
            fmax = float(np.max(finite)) if finite.size else float("nan")
            msg = (
                f"  [i={inclination_deg:.2f} obl={obliquity_deg}] phase {ip + 1}/{n_phases} "
                f"(theta_rot0={theta_rot0:.1f} deg): co-add flux(glint-on) [{fmin:.4g}, {fmax:.4g}], "
                f"alpha=[{alpha_grid[ip].min():.2f},{alpha_grid[ip].max():.2f}] deg, "
                f"nan={result['nan_count']}, failed={result['n_failed']}, {elapsed:.1f}s elapsed"
            )
            print(msg, flush=True)
            log_fh.write(msg + "\n")
            log_fh.flush()
            refresh_live_plots_rot(theta_rot0_arr, full_glint_on, ip + 1, wav,
                                     inclination_deg, obliquity_deg)

    dt = time.time() - t0
    print(f"  Combination complete in {dt:.1f}s (total nan={total_nan}, failed={total_failed}).",
           flush=True)

    obs_ctx = build_noise_context(planet, wav)
    os.chdir(SLIT_EFF_DIR)  # slit_eff_interp() loads tables via a bare filename
    texp_min_total = RUN_DURATION_HR * 60.0
    snr_off, noise_off = compute_snr(obs_ctx, full_glint_off, texp_min_total)
    snr_on, noise_on = compute_snr(obs_ctx, full_glint_on, texp_min_total)

    with np.errstate(divide="ignore", invalid="ignore"):
        reflectance_off = np.where(perfect_full > 0, full_glint_off / perfect_full[None, :], np.nan)
        reflectance_on = np.where(perfect_full > 0, full_glint_on / perfect_full[None, :], np.nan)

    # Harmonic/Fourier decomposition (spec section 7), reusing
    # proxima_phase_grid.py's harmonic_decomposition() unchanged -- it only
    # needs a (n_periodic_points, nwav) array, and theta_rot0 is just as
    # periodic (0-360 deg) as theta_orb is for the orbital-phase grid, so
    # the same DFT-vs-periodic-grid-variable logic applies directly here.
    harm_off = harmonic_decomposition(full_glint_off)
    harm_on = harmonic_decomposition(full_glint_on)

    h5f["inclination_deg"][i_inc] = inclination_deg
    h5f["spectra_glint_off/full"][i_inc] = full_glint_off
    h5f["spectra_glint_off/visible_only"][i_inc] = vis_glint_off
    h5f["spectra_glint_on/full"][i_inc] = full_glint_on
    h5f["spectra_glint_on/visible_only"][i_inc] = vis_glint_on
    h5f["snr_glint_off"][i_inc] = snr_off
    h5f["noise_glint_off"][i_inc] = noise_off
    h5f["snr_glint_on"][i_inc] = snr_on
    h5f["noise_glint_on"][i_inc] = noise_on
    h5f["perfect_reflector_full"][i_inc] = perfect_full
    h5f["reflectance_glint_off"][i_inc] = reflectance_off
    h5f["reflectance_glint_on"][i_inc] = reflectance_on
    wav_nm = np.asarray(wav, dtype=float) * 1000.0
    for variant, refl in (("glint_off", reflectance_off), ("glint_on", reflectance_on)):
        vre, vre_rr, vre_ri = compute_vre(wav_nm, refl)
        h5f[f"vre_{variant}"][i_inc] = vre
        h5f[f"vre_Rr_{variant}"][i_inc] = vre_rr
        h5f[f"vre_Ri_{variant}"][i_inc] = vre_ri
    h5f["visible_fraction"][i_inc] = visible_fraction
    h5f["grid/theta_rot_deg"][i_inc] = theta_rot_grid
    h5f["grid/alpha_deg"][i_inc] = alpha_grid
    h5f["grid/rho_mas"][i_inc] = rho_grid
    h5f["grid/iwa_visible"][i_inc] = iwa_grid.astype("i1")
    h5f["harmonic_decomposition_glint_off/power_spectrum"][i_inc] = harm_off["power"]
    h5f["harmonic_decomposition_glint_off/retained_harmonic_count"][i_inc] = harm_off["retained_harmonics"]
    h5f["harmonic_decomposition_glint_on/power_spectrum"][i_inc] = harm_on["power"]
    h5f["harmonic_decomposition_glint_on/retained_harmonic_count"][i_inc] = harm_on["retained_harmonics"]
    h5f.flush()

    file_tag = file_tag or rotation_mode
    inc_tag = f"i{inclination_deg:.1f}"
    plot_surface_snapshots(
        planet, theta_rot0_arr, sweep_deg, rotation_mode, obliquity_deg, inclination_deg,
        os.path.join(DATA_DIR, f"surface_snapshots_{file_tag}_obl{obliquity_deg:g}_{inc_tag}.png"),
    )
    plot_glint_region_snapshots(
        planet, theta_rot0_arr, sweep_deg, rotation_mode, obliquity_deg, inclination_deg,
        os.path.join(DATA_DIR, f"glint_region_snapshots_{file_tag}_obl{obliquity_deg:g}_{inc_tag}.png"),
    )

    return dict(
        full_glint_off=full_glint_off, full_glint_on=full_glint_on,
        vis_glint_off=vis_glint_off, vis_glint_on=vis_glint_on,
        visible_fraction=visible_fraction,
        theta_rot_grid=theta_rot_grid, alpha_grid=alpha_grid,
        rho_grid=rho_grid, iwa_grid=iwa_grid,
        snr_glint_on=snr_on, snr_glint_off=snr_off,
        perfect_full=perfect_full,
        reflectance_glint_off=reflectance_off, reflectance_glint_on=reflectance_on,
        harmonic=harm_on, harmonic_glint_off=harm_off,
    )


# ---------------------------------------------------------------------------
# End-of-run summary plots + run manifest
# ---------------------------------------------------------------------------
def plot_reflectance_spectra(inc_results, theta_rot0_arr, wav, rotation_mode, obl, save_path,
                                variant="glint_on"):
    """
    Reflectance spectrum (co-added signal / perfect-reflector signal, see
    `compute_perfect_reflector_coadd`) for every starting rotational phase,
    overplotted on one axes per inclination, colored by theta_rot0 with a
    shared colorbar. `twilight` is used because theta_rot0 is a cyclic
    (0-360 deg) quantity, not a linear one.
    """
    inclinations = sorted(inc_results.keys())
    fig, axs = plt.subplots(len(inclinations), 1, figsize=(9, 3.2 * len(inclinations)), sharex=True)
    if len(inclinations) == 1:
        axs = [axs]

    cmap = plt.get_cmap("twilight")
    norm = plt.Normalize(vmin=0.0, vmax=360.0)

    for ax, inc_deg in zip(axs, inclinations):
        reflectance = inc_results[inc_deg][f"reflectance_{variant}"]  # (n_phases, nwav)
        for ip, theta_rot0 in enumerate(theta_rot0_arr):
            ax.plot(wav, reflectance[ip], color=cmap(norm(theta_rot0 % 360.0)), lw=0.8, alpha=0.85)
        ax.set_ylabel(f"i={inc_deg:.1f} deg\nreflectance")
    axs[-1].set_xlabel("Wavelength (um)")

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axs, pad=0.02)
    cbar.set_label("Starting rotational phase theta_rot0 (deg)")

    fig.suptitle(
        f"Reflectance spectrum (signal / perfect-reflector signal), {variant}, "
        f"{rotation_mode}, obliquity={obl} deg"
    )
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def plot_glint_ratio_spectra(inc_results, theta_rot0_arr, wav, rotation_mode, obl, save_path):
    """
    Glint-enhancement spectrum (glint-on / glint-off co-added signal) for
    every starting rotational phase, overplotted per inclination and
    colored by theta_rot0 -- isolates the spectral signature of the
    specular ocean-glint contribution on its own, independent of the
    underlying surface albedo. Equivalent to
    reflectance_glint_on/reflectance_glint_off (the perfect-reflector
    normalization common to both cancels exactly), computed here directly
    from the raw co-added spectra to avoid an unnecessary indirection.
    """
    inclinations = sorted(inc_results.keys())
    fig, axs = plt.subplots(len(inclinations), 1, figsize=(9, 3.2 * len(inclinations)), sharex=True)
    if len(inclinations) == 1:
        axs = [axs]

    cmap = plt.get_cmap("twilight")
    norm = plt.Normalize(vmin=0.0, vmax=360.0)

    for ax, inc_deg in zip(axs, inclinations):
        full_on = inc_results[inc_deg]["full_glint_on"]
        full_off = inc_results[inc_deg]["full_glint_off"]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(full_off != 0, full_on / full_off, np.nan)
        for ip, theta_rot0 in enumerate(theta_rot0_arr):
            ax.plot(wav, ratio[ip], color=cmap(norm(theta_rot0 % 360.0)), lw=0.8, alpha=0.85)
        ax.axhline(1.0, color="0.6", ls="--", lw=0.8)
        ax.set_ylabel(f"i={inc_deg:.1f} deg\nglint_on / glint_off")
    axs[-1].set_xlabel("Wavelength (um)")

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axs, pad=0.02)
    cbar.set_label("Starting rotational phase theta_rot0 (deg)")

    fig.suptitle(
        f"Glint-enhancement spectrum (glint_on / glint_off), {rotation_mode}, obliquity={obl} deg"
    )
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def make_summary_plots(all_results, theta_rot0_arr, wav, rotation_mode, sweep_deg, file_tag=None):
    file_tag = file_tag or rotation_mode
    mid_wav = len(wav) // 2
    for obl, inc_results in all_results.items():
        plot_reflectance_spectra(
            inc_results, theta_rot0_arr, wav, rotation_mode, obl,
            os.path.join(DATA_DIR, f"summary_rot_reflectance_{file_tag}_obl{obl:g}_glint_on.png"),
            variant="glint_on",
        )
        plot_reflectance_spectra(
            inc_results, theta_rot0_arr, wav, rotation_mode, obl,
            os.path.join(DATA_DIR, f"summary_rot_reflectance_{file_tag}_obl{obl:g}_glint_off.png"),
            variant="glint_off",
        )
        plot_glint_ratio_spectra(
            inc_results, theta_rot0_arr, wav, rotation_mode, obl,
            os.path.join(DATA_DIR, f"summary_rot_reflectance_{file_tag}_obl{obl:g}_glint_ratio.png"),
        )
        fig, ax = plt.subplots(figsize=(10, 6))
        for inc_deg, res in sorted(inc_results.items()):
            ax.plot(theta_rot0_arr, res["full_glint_on"][:, mid_wav], "o-", label=f"i={inc_deg:.1f} deg")
        ax.set_xlabel("Starting rotational phase theta_rot0 (deg)")
        ax.set_ylabel(f"Co-added flux (10 hr) @ {wav[mid_wav]:.2f} um")
        ax.set_title(f"Rotational-phase comparison ({file_tag}), obliquity={obl} deg")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(DATA_DIR, f"summary_rot_lightcurves_{file_tag}_obl{obl:g}.png"), dpi=120)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 6))
        for inc_deg, res in sorted(inc_results.items()):
            ax.plot(theta_rot0_arr, res["snr_glint_on"][:, mid_wav], "o-", label=f"i={inc_deg:.1f} deg")
        ax.set_xlabel("Starting rotational phase theta_rot0 (deg)")
        ax.set_ylabel(f"SNR (10 hr co-add) @ {wav[mid_wav]:.2f} um")
        ax.set_title(f"SNR vs starting rotational phase ({file_tag}), obliquity={obl} deg")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(DATA_DIR, f"summary_rot_snr_{file_tag}_obl{obl:g}.png"), dpi=120)
        plt.close(fig)

    plot_surface_coverage(
        theta_rot0_arr, sweep_deg, rotation_mode,
        os.path.join(DATA_DIR, f"summary_rot_coverage_{file_tag}.png"),
    )

    # Harmonic/Fourier decomposition diagnostics (spec section 7) -- shared
    # with proxima_phase_grid.py via harmonic_diagnostics.py, so there's
    # one implementation of these plots regardless of which grid script
    # produced the data (the DFT is over theta_rot0 here instead of
    # theta_orb, but harmonic_decomposition() itself doesn't care which
    # periodic variable it's given). `file_tag` (not the bare `rotation_mode`)
    # is passed through as this function's own `rotation_mode` labeling
    # argument, since it only uses that value for filenames/titles -- this
    # keeps a kofman-tagged run's harmonic diagnostic files from colliding
    # with an existing hamster run's files of the same rotation_mode.
    from starry.extensions.reflect_dev_dir.harmonic_diagnostics import (
        harmonic_data_from_live_results, plot_harmonic_diagnostics,
    )
    for variant in ["glint_on", "glint_off"]:
        harm_data = harmonic_data_from_live_results(
            all_results, wav, source="rotational", rotation_mode=file_tag, variant=variant,
        )
        plot_harmonic_diagnostics(harm_data, out_dir=DATA_DIR)

    # SNR vs wavelength (full spectrum, a few representative starting
    # phases per inclination) -- the existing summary_rot_snr_*.png only
    # shows a single mid-band wavelength vs phase, which can look very
    # different from the SNR at e.g. 0.5-0.8um given how much SNR varies
    # across the band (shot-noise-dominated in the NIR, background-
    # dominated in the red). Shared with proxima_phase_grid.py via
    # snr_diagnostics.py.
    from starry.extensions.reflect_dev_dir.snr_diagnostics import (
        snr_data_from_live_results, plot_snr_vs_wavelength,
    )
    for variant in ["glint_on", "glint_off"]:
        snr_data = snr_data_from_live_results(
            all_results, theta_rot0_arr, wav, file_tag, variant=variant,
        )
        plot_snr_vs_wavelength(snr_data, out_dir=DATA_DIR)


def write_run_manifest(rotation_mode, prot_days, anchors, bounds, sweep_deg, actual_step_deg,
                         actual_overlap_frac, n_phases, quad_phase_init, quad_diag, wav,
                         include_orbital_doppler=True, surface_model="hamster", file_tag=None):
    file_tag = file_tag or rotation_mode
    manifest = dict(
        timestamp=CODE_VERSION_DATE,
        git_commit=_git_commit(),
        include_orbital_doppler=include_orbital_doppler,
        rotation_mode=rotation_mode,
        surface_model=surface_model,
        prot_days=prot_days,
        p_orb_days=P_ORB_DAYS,
        semi_a_au=SEMI_A_AU, dist_pc=DIST_PC, rstar_rsun=RSTAR_RSUN, eccentricity=0.0,
        obliquities_deg=OBLIQUITIES_DEG,
        msini_mearth=MSINI_MEARTH, m_max_mearth=M_MAX_MEARTH,
        inclination_anchors_deg=anchors, inclination_bounds=bounds,
        run_duration_hr=RUN_DURATION_HR, cadence_min=CADENCE_MIN, n_exp_per_run=N_EXP_PER_RUN,
        oversample_n=OVERSAMPLE_N, oversample_order=OVERSAMPLE_ORDER,
        run_sweep_deg=sweep_deg, starting_phase_step_deg=actual_step_deg,
        starting_phase_overlap_frac=actual_overlap_frac, n_starting_phases=n_phases,
        overlap_fraction_target=OVERLAP_FRACTION,
        quadrature_phase_init_deg={f"{inc:.4f}": phi for inc, phi in quad_phase_init.items()},
        quadrature_diagnostics={f"{inc:.4f}": diag for inc, diag in quad_diag.items()},
        snr_rpow_note=(
            "rpow (spectral resolving power used in the noise model, via "
            "build_noise_context/compute_snr in proxima_phase_grid.py) is a "
            "per-wavelength array R_eff(wav)=wav/delta_lambda, with "
            "delta_lambda taken from the actual local spacing of the wav "
            "grid (np.gradient) -- see resolution_element_rpow(). NOT a "
            "single fixed value; full array reconstructable from wav_um "
            "in the HDF5 output."
        ),
        snr_rpow_min=float(np.min(resolution_element_rpow(wav))),
        snr_rpow_max=float(np.max(resolution_element_rpow(wav))),
        numpy_version=np.__version__, starry_version=getattr(starry, "__version__", "unknown"),
        h5py_version=h5py.__version__,
    )
    with open(os.path.join(DATA_DIR, f"run_manifest_{file_tag}.json"), "w") as fh:
        json.dump(manifest, fh, indent=2, default=str)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(test_mode=False, rotation_mode="tidally_locked", hamster_cache=None,
         include_orbital_doppler=True, surface_model="hamster", kofman_ydeg=KOFMAN_YDEG_DEFAULT,
         kofman_smoothing=None, kofman_include_snow=True, kofman_map_path=None):
    os.makedirs(DATA_DIR, exist_ok=True)
    prot_days = ROTATION_MODES[rotation_mode]
    # Distinguishes output filenames from the default hamster run of the same
    # rotation_mode, so a kofman comparison run never overwrites existing
    # hamster HDF5/PNG output sitting in the same DATA_DIR.
    file_tag = rotation_mode if surface_model == "hamster" else f"{rotation_mode}_{surface_model}"

    anchors, bounds = compute_inclination_anchors()
    print(f"Inclination anchors (deg): {anchors}", flush=True)

    theta_rot0_full, sweep_deg, actual_step_deg, actual_overlap_frac, n_phases_full = (
        compute_rotational_phase_grid(prot_days, step_deg=STEP_DEG_BY_MODE[rotation_mode])
    )
    print(f"Rotation mode={rotation_mode} (prot={prot_days:.5f} d): single-run rotational "
          f"sweep={sweep_deg:.3f} deg, {n_phases_full} starting phases spaced "
          f"{actual_step_deg:.3f} deg apart (actual overlap={actual_overlap_frac * 100:.1f}%).",
           flush=True)

    t_exp_centers_min, n_exp = run_exposure_centers_min()

    if test_mode:
        inclinations = [anchors[1]]
        obliquities = [OBLIQUITIES_DEG[1]]
        theta_rot0_arr = theta_rot0_full[: min(4, n_phases_full)]
        print(f"*** TEST MODE: 1 inc x 1 obl x {len(theta_rot0_arr)} starting phases ***", flush=True)
    else:
        inclinations = anchors
        obliquities = OBLIQUITIES_DEG
        theta_rot0_arr = theta_rot0_full

    if surface_model == "hamster":
        earth_map, specmap, scalarmap, wav, star_spec, ocean_mask = (
            build_hamster_specmap_and_stellar_spectrum(map_cache=hamster_cache)
        )
    elif surface_model == "kofman":
        earth_map, specmap, scalarmap, wav, star_spec, ocean_mask = (
            build_kofman_specmap_and_stellar_spectrum(
                ydeg=kofman_ydeg, smoothing=kofman_smoothing, include_snow=kofman_include_snow,
                map_cache=hamster_cache,  # only used to default the wav grid, see docstring
                kofman_map_path=kofman_map_path,
            )
        )
    else:
        raise ValueError(f"Unknown surface_model={surface_model!r}, expected one of {list(SURFACE_MODEL_BUILDERS)}")
    print(f"Surface model: {surface_model}", flush=True)
    print(f"Wavelength grid: {len(wav)} channels, {wav[0]:.3f}-{wav[-1]:.3f} um", flush=True)
    print(f"Surface map ydeg={earth_map.ydeg}; ringing check: {earth_map.ringing_check}", flush=True)
    print(f"Ocean mask / glint: {'enabled' if ocean_mask is not None else 'DISABLED (no mask)'}", flush=True)

    quad_phase_init = {}
    quad_diag = {}
    for inc in inclinations:
        phi, diag = find_quadrature_phase_init(specmap, scalarmap, star_spec, inc)
        quad_phase_init[inc] = phi
        quad_diag[inc] = diag
        print(f"  quadrature: i={inc:.3f} deg -> phase_init={phi:.3f} deg "
              f"(max|alpha-90|={diag['max_abs_dev_deg']:.3f} deg"
              f"{', DEGENERATE (near face-on)' if diag['degenerate'] else ''})", flush=True)

    log_path = os.path.join(DATA_DIR, f"run_log_{file_tag}.txt")
    all_results = {}
    with open(log_path, "a") as log_fh:
        log_fh.write(f"\n=== Run started {CODE_VERSION_DATE} rotation_mode={rotation_mode} "
                       f"surface_model={surface_model} test_mode={test_mode} ===\n")

        for obl in obliquities:
            n_inc = len(inclinations)
            h5f = open_output_file(
                rotation_mode, prot_days, obl, n_inc, len(theta_rot0_arr), n_exp,
                anchors, bounds, wav, inclinations, quad_phase_init, quad_diag,
                sweep_deg, actual_step_deg, actual_overlap_frac, theta_rot0_arr,
                t_exp_centers_min, surface_model=surface_model, file_tag=file_tag,
            )
            h5f.attrs["ydeg"] = earth_map.ydeg
            all_results[obl] = {}

            for i_inc, inc in enumerate(inclinations):
                print(f"\n=== [{file_tag}] obliquity={obl} deg, inclination={inc:.3f} deg "
                      f"({i_inc + 1}/{n_inc}), {len(theta_rot0_arr)} starting phases ===", flush=True)
                res = process_rotation_combination(
                    h5f, i_inc, inc, obl, specmap, scalarmap, star_spec, wav,
                    theta_rot0_arr, t_exp_centers_min, prot_days,
                    quad_phase_init[inc], sweep_deg, log_fh, rotation_mode, ocean_mask=ocean_mask,
                    include_orbital_doppler=include_orbital_doppler, file_tag=file_tag,
                )
                all_results[obl][inc] = res

            h5f.close()
            print(f"Wrote {os.path.join(DATA_DIR, f'proxima_rot_grid_{file_tag}_obl{obl:g}.h5')}",
                   flush=True)

    if not test_mode:
        make_summary_plots(all_results, theta_rot0_arr, wav, rotation_mode, sweep_deg, file_tag=file_tag)
    write_run_manifest(rotation_mode, prot_days, anchors, bounds, sweep_deg, actual_step_deg,
                         actual_overlap_frac, n_phases_full, quad_phase_init, quad_diag, wav,
                         include_orbital_doppler=include_orbital_doppler, surface_model=surface_model,
                         file_tag=file_tag)
    print("\nRUN COMPLETE.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="Reduced-grid smoke test.")
    parser.add_argument(
        "--rotation-mode", choices=list(ROTATION_MODES.keys()), default="tidally_locked",
        help="Rotation-period assumption: 'tidally_locked' (prot=porb=11.18465 d), "
             "'resonant_3_2' (prot=(2/3)*porb=7.4564 d, a Mercury-like 3:2 spin-orbit "
             "resonance -- faster than the orbit but not synchronous), or "
             "'sidereal_24h' (prot=1 d), 'sidereal_8h' (prot=8 h) or 'sidereal_72h' "
             "(prot=3 d), all independent of the orbital period.",
    )
    parser.add_argument(
        "--hamster-cache", type=str, default=None,
        help="Override path to the pre-fitted HAMSTER surface-map .npz cache. Defaults to "
             "the same HAMSTER_MAP_CACHE used by proxima_phase_grid.py "
             "(doy081_surface_map_ydeg30.npz: ydeg=30, smoothing=0.065, 211 channels). Also "
             "used with --surface-model kofman, purely to default that run's wavelength grid "
             "to HAMSTER's own (for a same-wav-grid comparison) -- see "
             "build_kofman_specmap_and_stellar_spectrum's docstring.",
    )
    parser.add_argument(
        "--no-orbital-doppler", action="store_true",
        help="Disable the orbital-motion Doppler shift (Planet.get_radial_velocity, "
             "applied via _doppler_shift_rows) applied by default to the diffuse, "
             "glint, and perfect-reflector flux -- matches ReflectObservation's own "
             "include_orbital_doppler=True default.",
    )
    parser.add_argument(
        "--surface-model", choices=list(SURFACE_MODEL_BUILDERS.keys()), default="hamster",
        help="Surface reflectance model: 'hamster' (default -- HAMSTER DOY081 hyperspectral "
             "Earth albedo, per-pixel continuous spectra) or 'kofman' (the original Kofman "
             "et al. 2024 5-class classification -- ocean, snow, soil, forest, grass -- for "
             "comparison; see build_kofman_specmap_and_stellar_spectrum in "
             "proxima_phase_grid.py). Output files are tagged with the surface model "
             "whenever it isn't 'hamster', so a kofman run never overwrites an existing "
             "hamster run's output in the same directory.",
    )
    parser.add_argument(
        "--kofman-ydeg", type=int, default=KOFMAN_YDEG_DEFAULT,
        help="Spherical harmonic degree for --surface-model kofman (default matches Kofman "
             "et al. 2024's own recommended minimum). Ignored for --surface-model hamster.",
    )
    parser.add_argument(
        "--kofman-smoothing", type=float, default=None,
        help="Map-fit smoothing for --surface-model kofman (reduces coastline Gibbs "
             "ringing; passed to starry.Map.load()). Defaults to None, meaning "
             "find_minimal_smoothing() picks the contrast-maximizing value automatically "
             "(see build_kofman_specmap_and_stellar_spectrum's docstring) -- pass a value "
             "here to use a fixed smoothing instead. Ignored for --surface-model hamster.",
    )
    parser.add_argument(
        "--no-kofman-snow", action="store_true",
        help="Disable the real MOD10CM/NSIDC snow/ice injection in --surface-model kofman. "
             "Ignored for --surface-model hamster.",
    )
    parser.add_argument(
        "--kofman-map-path", type=str, default=None,
        help="Path to the .nc surface map cache for --surface-model kofman, written by "
             "kofman2024_surface_map.py's save_map() from real MODIS MCD12C1/MOD10CM/NSIDC "
             "data (ocean fraction is one of MCD12C1's own land-cover classes, known "
             "per-pixel from the data -- no geometric approximation). Defaults to "
             "KOFMAN_SURFACE_MAP_CACHE (kofman_surface_map.nc next to this script). Ignored "
             "for --surface-model hamster.",
    )
    args = parser.parse_args()
    main(test_mode=args.test, rotation_mode=args.rotation_mode, hamster_cache=args.hamster_cache,
         include_orbital_doppler=not args.no_orbital_doppler, surface_model=args.surface_model,
         kofman_ydeg=args.kofman_ydeg, kofman_smoothing=args.kofman_smoothing,
         kofman_include_snow=not args.no_kofman_snow, kofman_map_path=args.kofman_map_path)
