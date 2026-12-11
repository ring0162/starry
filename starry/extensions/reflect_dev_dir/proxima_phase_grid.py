"""
Proxima Centauri b orbital-phase reflected-spectra grid.

Generates a regular 15-minute-cadence grid of airless reflected-light
spectra for Proxima b across 4 representative orbital inclinations and a
3-point obliquity grid, for a single fixed (fiducial synchronous, e=0)
surface realization -- with inner-working-angle (IWA) masking, boxcar/
Simpson exposure-time smearing, a Fourier harmonic-decomposition
diagnostic, ELT-noise-model SNR, incremental HDF5 output, and live
monitoring during the run.

This replaces an earlier Sobol/QMC population-sampling approach entirely:
this is a deterministic, regularly-sampled grid (12 = 4 inclinations x 3
obliquities combinations, 1074 orbital-phase points each), not a random
ensemble -- no scrambling, no sampler persistence, no quadrature
sub-integration.

Design principle: reuse starry's own orbital/rotational geometry and
exposure-time machinery wherever it exists, rather than hand-deriving
coordinate transforms.
- `Planet.get_theta`/`get_phase`/`get_system_positions` (reflect_corrections.py)
  ARE starry's native rotation-angle/orbital-phase/position-vector geometry;
  nothing here re-derives them.
- The 1-minute "oversampling" of each 15-minute grid point replicates
  `starry.System`'s own `texp`/`oversample`/`order` exposure-integration
  stencil (see `starry/_core/core.py`, ~line 2371) using plain numpy, driving
  the already-trusted `Planet.get_theta`/`get_phase`/`get_system_positions`
  and `specmap.flux()` at the oversampled sub-times, rather than modifying
  `Planet` to attach `specmap` to a `starry.Secondary` and use
  `System.flux()`'s internal oversampler directly (a larger, unverified
  change to existing code).

Sub-observer longitude is NOT separately re-derived: the grid table logs
starry's own native `theta` (rotation angle) and `phase` (orbital phase)
directly, since those are exactly what drive `specmap.flux()` internally.
"""

import argparse
import datetime
import json
import os
import subprocess
import sys
import time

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
import h5py
import numpy as np
from astropy.constants import h, c
from spectres import spectres

import starry

starry.config.lazy = False
starry.config.quiet = True

from starry.extensions.reflect_dev_dir import obs_noise as obs
from starry.extensions.reflect_dev_dir.reflect_corrections import (
    SpectralMap,
    Planet,
    ReflectObservation,
    load_surface_spectra,
    load_other_spectra,
    build_continent_spectra,
    _doppler_shift_rows,
    find_minimal_smoothing,
)

DATA_DIR = os.path.join(OUT_DIR, "proxima_phase_grid_output")
SLIT_EFF_DIR = os.path.join(OUT_DIR, "input_spectra/ANDES_slitefficiency_tables")

CODE_VERSION_DATE = datetime.datetime.now().isoformat()

# ---------------------------------------------------------------------------
# Section 1: fixed scenario parameters
# ---------------------------------------------------------------------------
P_ORB_DAYS = 11.18465
SEMI_A_AU = 0.04848
DIST_PC = 1.30
RSTAR_RSUN = 0.154
MSINI_MEARTH = 1.06
M_MAX_MEARTH = 10.0
D_TELESCOPE_M = 39.0
IWA_TEST_WAV_NM = 700.0

AU_KM = 1.495978707e8
RSUN_KM = 695508.0
RSUN_AU = RSUN_KM / AU_KM
RAD_TO_MAS = 206264806.24709636  # 206264.80625 arcsec/rad * 1000 mas/arcsec

OBLIQUITIES_DEG = [0.0, 23.5, 45.0]
MID_ANCHOR_DEG = 45.0
NEAR_TRANSIT_ANCHOR_DEG = 85.0

CADENCE_MIN = 15.0
OVERSAMPLE_N = 15  # -> ~1-minute sub-samples within each 15-min window
OVERSAMPLE_ORDER = 0  # centered Riemann sum ("boxcar"), matches starry's default

WAV_R = 50
WAV_MIN_UM = 0.41
WAV_MAX_UM = 2.4

# t_exp list: integer multiples of the 15-minute cadence.
TEXP_MULTIPLES = [1, 2, 4, 10, 20, 40, 80]
TEXP_LABELS = [
    "instantaneous (15 min)", "30 min", "1 hr", "2.5 hr", "5 hr", "10 hr", "20 hr",
]

CHUNK_SIZE = 128
CONVERGENCE_VARIANCE_THRESHOLD = 0.99
CONVERGENCE_REL_TOL = 0.01


# ---------------------------------------------------------------------------
# Section 2: inclination anchor set
# ---------------------------------------------------------------------------
def compute_iwa_mas(d_telescope_m=D_TELESCOPE_M, wav_nm=IWA_TEST_WAV_NM):
    """IWA = 2 lambda / D, converted to milliarcsec."""
    wav_m = wav_nm * 1e-9
    iwa_rad = 2.0 * wav_m / d_telescope_m
    return iwa_rad * RAD_TO_MAS


def compute_inclination_anchors(
    msini_mearth=MSINI_MEARTH,
    m_max_mearth=M_MAX_MEARTH,
    a_au=SEMI_A_AU,
    d_pc=DIST_PC,
    rstar_rsun=RSTAR_RSUN,
    iwa_mas=None,
    mid_anchor_deg=MID_ANCHOR_DEG,
    near_transit_anchor_deg=NEAR_TRANSIT_ANCHOR_DEG,
):
    """
    Compute the bounding inclinations (i_min, i*, i_max) from configurable
    physical bounds, and return the 4-point anchor list. Parametrized (not
    hardcoded) so that changing e.g. `m_max_mearth` recomputes the anchors
    without touching downstream code.
    """
    if iwa_mas is None:
        iwa_mas = compute_iwa_mas()

    i_min = np.degrees(np.arcsin(msini_mearth / m_max_mearth))

    a_mas = (a_au / d_pc) * 1000.0  # 1 AU / 1 pc = 1 arcsec, by definition
    i_star = np.degrees(np.arccos(iwa_mas / a_mas))

    rstar_au = rstar_rsun * RSUN_AU
    i_max = np.degrees(np.arccos(rstar_au / a_au))

    bounds = dict(i_min=i_min, i_star=i_star, i_max=i_max, iwa_mas=iwa_mas, a_mas=a_mas)
    anchors = [i_min, mid_anchor_deg, i_star, near_transit_anchor_deg]
    return anchors, bounds


# ---------------------------------------------------------------------------
# Section 3: cadence grid
# ---------------------------------------------------------------------------
def build_theta_orb_grid(cadence_min=CADENCE_MIN, p_orb_days=P_ORB_DAYS):
    p_orb_min = p_orb_days * 24.0 * 60.0
    n_steps = int(np.ceil(p_orb_min / cadence_min))
    theta_orb = np.linspace(0.0, 360.0, n_steps, endpoint=False)
    t_center_min = theta_orb / 360.0 * p_orb_min
    dtheta_deg = 360.0 / n_steps
    return theta_orb, t_center_min, n_steps, dtheta_deg, p_orb_min


# ---------------------------------------------------------------------------
# Section 4/5: oversample stencil + per-combination geometry & spectra
# ---------------------------------------------------------------------------
def oversample_stencil(oversample=OVERSAMPLE_N, order=OVERSAMPLE_ORDER):
    """
    Replicate starry.System's own texp/oversample/order exposure-time
    integration stencil (starry/_core/core.py, OpsSystem design_matrix,
    ~line 2371) using plain numpy. Returns (dt_fractional, weights), where
    dt_fractional is in units of the exposure time (i.e. multiply by texp
    to get actual time offsets), and weights sum to 1.
    """
    oversample = int(oversample)
    oversample += 1 - oversample % 2  # force odd, exactly as starry does
    stencil = np.ones(oversample)
    if order == 0:
        dt = np.linspace(-0.5, 0.5, 2 * oversample + 1)[1:-1:2]
    elif order == 1:
        dt = np.linspace(-0.5, 0.5, oversample)
        stencil[1:-1] = 2
    elif order == 2:
        dt = np.linspace(-0.5, 0.5, oversample)
        stencil[1:-1:2] = 4
        stencil[2:-1:2] = 2
    else:
        raise ValueError("order must be 0, 1, or 2")
    stencil /= np.sum(stencil)
    return dt, stencil


def build_planet(specmap, scalarmap, star_spec, obliquity_deg, inclination_deg, ocean_mask=None):
    """
    Build a Planet for one (obliquity, inclination) combination. Per the
    approved plan: p_inc = orb_inc (spin axis aligned with the orbit normal
    by default; `obl` is the additional tilt on top), exact synchronous
    rotation (prot=porb), e=0.

    `ocean_mask`, if given, enables specular ocean-glint flux
    (`Planet.specular_flux`) on top of the diffuse Lambertian flux -- see
    `compute_chunk()`, which computes both variants.
    """
    return Planet(
        specmap,
        scalarmap,
        Rp=1.07 * 6371.0,
        Rstar=RSTAR_RSUN * RSUN_KM,
        star_spec=star_spec,
        semi_a=SEMI_A_AU * AU_KM,
        dist=DIST_PC,
        phase_init=0.0,
        theta_init=0.0,
        prot=P_ORB_DAYS,
        porb=P_ORB_DAYS,
        obl=obliquity_deg,
        p_inc=inclination_deg,
        orb_inc=inclination_deg,
        ecc=0.0,
        ocean_mask=ocean_mask,
    )


def compute_chunk(planet, t_center_min_chunk, oversample=OVERSAMPLE_N, order=OVERSAMPLE_ORDER,
                   cadence_min=CADENCE_MIN, wav=None, include_orbital_doppler=True):
    """
    Compute the instantaneous (oversampled, exposure-time-averaged) diffuse
    spectra, the specular glint contribution, and per-center geometric
    diagnostics for one chunk of theta_orb grid centers, for the
    currently-configured Planet (obl/p_inc/orb_inc already set on `planet`
    by the caller).

    Diffuse flux is computed at the full 1-minute-oversampled resolution
    (as always). Glint is computed only at the grid-CENTER resolution (not
    oversampled): `Planet.specular_flux()` costs ~28 ms/point in steady
    state (dominated by one `render()` call per time point, essentially
    independent of the number of wavelength channels), so oversampling it
    the same 15x as the diffuse flux would cost roughly 15x more --
    observed empirically this session as the difference between ~6 minutes
    and ~1.5 hours for the full 12-combination grid. Since the planet's
    orbital/rotational geometry barely changes over one 15-minute window
    (~0.34 deg of phase for this system), evaluating glint once at each
    window's center is a well-justified approximation, not a shortcut that
    trades away real accuracy for speed.

    Returns a dict: spectra_diffuse and spectra_glint (nchunk, nwav each;
    spectra_total = spectra_diffuse + spectra_glint is the glint-on
    variant, spectra_diffuse alone is the glint-off variant), theta_deg,
    phase_deg, x, y, z, alpha_deg, rho_mas, iwa_visible (all length
    nchunk), plus nan_count and n_failed for logging.
    """
    if wav is None:
        wav = planet.specmap.wav
    dt_frac, stencil = oversample_stencil(oversample=oversample, order=order)
    dt_min = dt_frac * cadence_min

    nchunk = len(t_center_min_chunk)
    nover = len(dt_min)
    t_fine = (t_center_min_chunk[:, None] + dt_min[None, :]).reshape(-1)

    theta_fine = planet.get_theta(t_fine)
    x_fine, y_fine, z_fine, _ = planet.get_system_positions(t_fine)

    n_failed = 0
    try:
        flux_fine = (
            planet.specmap.flux(
                theta=theta_fine, xs=x_fine, ys=y_fine, zs=z_fine,
                rs=planet.Rstar / planet.Rp,
            )
            * planet.star_spec
        )
    except Exception as exc:  # log and continue -- see section 9 spec
        nwav = len(planet.star_spec)
        flux_fine = np.full((nchunk * nover, nwav), np.nan)
        n_failed = nchunk
        print(f"    [ERROR] flux() failed for this chunk: {exc}", flush=True)

    nwav = flux_fine.shape[1]
    if include_orbital_doppler:
        # Applied at the fine (oversampled) resolution, one radial velocity
        # per sub-exposure sample -- this is what actually captures
        # intra-exposure Doppler smearing (the velocity changing during a
        # single 15-min window), not just a single shift per grid point.
        # Mirrors ReflectObservation.compute_flux exactly.
        radial_velocity_fine = planet.get_radial_velocity(t_fine)
        flux_fine = _doppler_shift_rows(wav, flux_fine, radial_velocity_fine)
    flux_fine = flux_fine.reshape(nchunk, nover, nwav)
    spectra_diffuse = np.einsum("o,tow->tw", stencil, flux_fine)

    # Grid-center-only geometric diagnostics (pure orbital geometry, not
    # exposure-averaged -- these characterize the grid point itself).
    theta_c = planet.get_theta(t_center_min_chunk)
    phase_c = planet.get_phase(t_center_min_chunk)
    x_c, y_c, z_c, ang_sep_c = planet.get_system_positions(t_center_min_chunk)
    r_c = np.sqrt(x_c ** 2 + y_c ** 2 + z_c ** 2)
    alpha_deg = np.degrees(np.arccos(np.clip(z_c / r_c, -1.0, 1.0)))
    rho_mas = ang_sep_c * RAD_TO_MAS
    iwa_mas = compute_iwa_mas()
    iwa_visible = rho_mas >= iwa_mas

    if getattr(planet, "_ocean_mask_map", None) is not None:
        try:
            spectra_glint = planet.specular_flux(
                theta=theta_c, xs=x_c, ys=y_c, zs=z_c, wav=wav, star_spec=planet.star_spec,
            )
            if include_orbital_doppler:
                # Grid-center resolution (glint isn't oversampled -- see
                # this function's docstring), so one radial velocity per
                # grid point, matching theta_c/x_c/y_c/z_c.
                radial_velocity_c = planet.get_radial_velocity(t_center_min_chunk)
                spectra_glint = _doppler_shift_rows(wav, spectra_glint, radial_velocity_c)
        except Exception as exc:
            print(f"    [ERROR] specular_flux() failed for this chunk: {exc}", flush=True)
            spectra_glint = np.zeros((nchunk, nwav))
    else:
        spectra_glint = np.zeros((nchunk, nwav))

    nan_count = int(np.sum(np.isnan(spectra_diffuse)))

    return dict(
        spectra_diffuse=spectra_diffuse, spectra_glint=spectra_glint,
        theta_deg=theta_c, phase_deg=phase_c,
        x=x_c, y=y_c, z=z_c, alpha_deg=alpha_deg, rho_mas=rho_mas,
        iwa_visible=iwa_visible, nan_count=nan_count, n_failed=n_failed,
    )


def compute_perfect_reflector_chunk(planet, t_center_min_chunk, wav, oversample=OVERSAMPLE_N,
                                       order=OVERSAMPLE_ORDER, cadence_min=CADENCE_MIN,
                                       include_orbital_doppler=True):
    """
    Idealized 100%-albedo, spatially-uniform ("perfect reflector") reference
    flux, at the same oversampled exposure geometry as `compute_chunk`'s
    diffuse flux -- same construction as `ReflectObservation.compute_flux`'s
    `flux_perfect` (reflect_corrections.py): a fresh `starry.Map(...,
    reflected=True)` with `amp=1`, all higher-order Y coefficients left at
    their default zero (a unit-albedo Lambertian sphere). Reused here rather
    than re-implemented, just evaluated at this chunk's own oversampled
    times so it can be written alongside `spectra_glint_off/on` at every
    theta_orb grid point.

    Dividing spectra_glint_off/on by this cancels the stellar spectrum and
    1/d^2 geometric dilution exactly, and the phase-angle illumination
    factor to leading order, isolating the wavelength-dependent surface
    reflectance. `include_orbital_doppler` is applied identically to this
    and to `compute_chunk`'s diffuse flux (same fine times, same radial
    velocities) precisely so that ratio stays correct -- Doppler-shifting
    only one side of it would leak a spurious wavelength-dependent artifact
    into the reflectance spectrum.
    """
    dt_frac, stencil = oversample_stencil(oversample=oversample, order=order)
    dt_min = dt_frac * cadence_min
    t_fine = (t_center_min_chunk[:, None] + dt_min[None, :]).reshape(-1)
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

    nchunk = len(t_center_min_chunk)
    nover = len(dt_min)
    nwav = flux_fine.shape[1]
    if include_orbital_doppler:
        radial_velocity_fine = planet.get_radial_velocity(t_fine)
        flux_fine = _doppler_shift_rows(wav, flux_fine, radial_velocity_fine)
    flux_fine = flux_fine.reshape(nchunk, nover, nwav)
    return np.einsum("o,tow->tw", stencil, flux_fine)


def sanity_check_rho_formula(theta_orb_deg, inclination_deg, rho_mas_starry, a_au=SEMI_A_AU):
    """
    One-time cross-check of starry's own ang_sep-derived rho against the
    user-supplied closed form rho = a*sqrt(cos^2(nu) + sin^2(nu)*cos^2(i)),
    treating theta_orb (starry's native orbital phase) as the true anomaly
    nu directly (exact for e=0). Informational only -- does not replace the
    starry-derived rho used everywhere else.
    """
    nu = np.radians(theta_orb_deg)
    i = np.radians(inclination_deg)
    a_mas = (a_au / DIST_PC) * 1000.0
    rho_closed_form = a_mas * np.sqrt(np.cos(nu) ** 2 + np.sin(nu) ** 2 * np.cos(i) ** 2)
    rel_diff = np.abs(rho_closed_form - rho_mas_starry) / np.maximum(rho_closed_form, 1e-6)
    return dict(
        max_rel_diff=float(np.max(rel_diff)),
        median_rel_diff=float(np.median(rel_diff)),
        agrees=bool(np.max(rel_diff) < 0.01),
    )


# ---------------------------------------------------------------------------
# Section 6: exposure-time smearing (post-hoc, on the already-computed grid)
# ---------------------------------------------------------------------------
def simpson_window_weights(n):
    """Simpson's-rule weights for n consecutive grid points (n>=1)."""
    if n == 1:
        return np.array([1.0])
    w = np.ones(n)
    if n % 2 == 1:
        w[1:-1:2] = 4.0
        w[2:-1:2] = 2.0
    else:
        # Even number of points -> not classic Simpson; use trapezoid
        # weighting as the standard fallback for an even-length window.
        w[1:-1] = 2.0
    return w / np.sum(w)


def smear_exposure(spectra, iwa_visible, texp_multiple):
    """
    Boxcar/Simpson-weighted windowed average over the periodic theta_orb
    grid (§6). Returns (smeared_full, smeared_visible_only, visible_frac),
    one value per existing grid-point center (window centered on that
    point), with periodic wraparound at theta_orb=0/360.

    `smeared_visible_only` excludes IWA-masked points from the average
    (weights renormalized over the visible subset); it is NaN where no
    point in the window is visible.
    """
    ntheta, nwav = spectra.shape
    n_win = int(texp_multiple)
    if n_win == 1:
        vis_frac = iwa_visible.astype(float)
        return spectra.copy(), spectra.copy(), vis_frac

    weights = simpson_window_weights(n_win)
    half = n_win // 2
    offsets = np.arange(n_win) - half

    idx_all = (np.arange(ntheta)[:, None] + offsets[None, :]) % ntheta  # (ntheta, n_win)
    win_spectra = spectra[idx_all]  # (ntheta, n_win, nwav)
    win_visible = iwa_visible[idx_all]  # (ntheta, n_win)

    smeared_full = np.einsum("t w n, w -> t n", win_spectra, weights)

    visible_frac = np.einsum("t w, w -> t", win_visible.astype(float), weights)

    w_broadcast = np.broadcast_to(weights, (ntheta, n_win)).copy()
    w_masked = np.where(win_visible, w_broadcast, 0.0)
    w_masked_sum = np.sum(w_masked, axis=1, keepdims=True)
    any_visible = w_masked_sum[:, 0] > 0
    w_masked_norm = np.divide(
        w_masked, w_masked_sum, out=np.zeros_like(w_masked), where=w_masked_sum > 0
    )
    smeared_visible = np.einsum("t w n, t w -> t n", win_spectra, w_masked_norm)
    smeared_visible[~any_visible] = np.nan

    return smeared_full, smeared_visible, visible_frac


# ---------------------------------------------------------------------------
# Section 7: harmonic (Fourier) decomposition diagnostic
# ---------------------------------------------------------------------------
def harmonic_decomposition(spectra, variance_threshold=CONVERGENCE_VARIANCE_THRESHOLD):
    """
    DFT of flux vs. theta_orb over the full periodic grid, per wavelength
    channel. Returns the power spectrum (AC power only really matters, but
    full power including DC is returned) and the retained-harmonic count
    needed to capture `variance_threshold` of the AC (non-DC) power --
    a basis-agnostic dimensionality estimate.
    """
    ntheta = spectra.shape[0]
    fft_coeffs = np.fft.rfft(spectra, axis=0)  # (ntheta//2+1, nwav)
    power = np.abs(fft_coeffs) ** 2

    ac_power = power[1:]
    if ac_power.shape[0] == 0:
        # A single-point "periodic" grid (e.g. proxima_rotational_phase_grid.py's
        # sidereal_8h mode, where one run already sweeps >360 deg of rotation so only
        # one starting phase exists) has no AC component at all -- the argmax/cumsum
        # below would fail on an empty axis. Zero retained harmonics, by definition.
        return dict(power=power, retained_harmonics=np.zeros(spectra.shape[1], dtype=int),
                    ntheta=ntheta)
    total_ac = np.sum(ac_power, axis=0)
    total_ac_safe = np.where(total_ac > 0, total_ac, 1.0)
    cumulative = np.cumsum(ac_power, axis=0) / total_ac_safe[None, :]

    reached = cumulative >= variance_threshold
    retained = np.where(
        np.any(reached, axis=0),
        np.argmax(reached, axis=0) + 1,  # +1: 1-indexed harmonic number (excludes DC)
        ac_power.shape[0],  # never reached threshold -> needs (nearly) everything
    )
    retained = np.where(total_ac > 0, retained, 0)  # flat (no variation) channel -> 0

    return dict(power=power, retained_harmonics=retained, ntheta=ntheta)


def cadence_convergence_check(specmap, scalarmap, star_spec, obliquity=23.5,
                                inclination=45.0, cadences=(15.0, 7.5),
                                variance_threshold=CONVERGENCE_VARIANCE_THRESHOLD,
                                rel_tol=CONVERGENCE_REL_TOL, oversample_override=None):
    """
    §3 convergence check: compute the full periodic grid at two cadences
    for one representative (obl, inc) combination, harmonic-decompose both,
    and compare retained-harmonic counts (directly comparable as harmonic
    *number* = cycles/orbit, independent of grid resolution).

    `oversample_override`, if given, fixes the within-window oversample
    count regardless of cadence (used by the --test smoke test, where
    `cadences` are deliberately coarse and the `max(3, round(cadence_min))`
    default would otherwise demand hundreds of sub-samples per point).
    """
    results = {}
    for cadence_min in cadences:
        theta_orb_c, t_center_c, n_steps_c, _, _ = build_theta_orb_grid(cadence_min=cadence_min)
        planet = build_planet(specmap, scalarmap, star_spec, obliquity, inclination)
        oversample_c = oversample_override if oversample_override is not None else max(3, int(round(cadence_min)))
        chunk = compute_chunk(
            planet, t_center_c, oversample=oversample_c, order=OVERSAMPLE_ORDER,
            cadence_min=cadence_min,
        )
        harm = harmonic_decomposition(chunk["spectra_diffuse"], variance_threshold)
        results[cadence_min] = dict(harm=harm, n_steps=n_steps_c, theta_orb=theta_orb_c,
                                      spectra=chunk["spectra_diffuse"])

    r_coarse = results[cadences[0]]["harm"]["retained_harmonics"]
    r_fine = results[cadences[1]]["harm"]["retained_harmonics"]
    rel_change = np.abs(r_coarse.astype(float) - r_fine.astype(float)) / np.maximum(r_coarse, 1)
    converged = bool(np.median(rel_change) < rel_tol)

    return converged, results, rel_change


# ---------------------------------------------------------------------------
# Section 8: HDF5 output
# ---------------------------------------------------------------------------
def open_output_file(obliquity_deg, n_inc, n_theta, n_wav, n_texp, anchors, bounds, wav,
                      surface="hamster"):
    path = os.path.join(DATA_DIR, f"proxima_grid_obl{obliquity_deg:g}.h5")
    f = h5py.File(path, "w")

    f.attrs["semi_major_axis_au"] = SEMI_A_AU
    f.attrs["distance_pc"] = DIST_PC
    f.attrs["eccentricity"] = 0.0
    f.attrs["p_orb_days"] = P_ORB_DAYS
    f.attrs["p_rot_days"] = P_ORB_DAYS
    f.attrs["obliquity_deg"] = obliquity_deg
    f.attrs["rstar_rsun"] = RSTAR_RSUN
    if surface == "hamster":
        f.attrs["surface_map_id"] = (
            "HAMSTER DOY081.nc (Roccetti et al. 2024 hyperspectral Earth "
            "albedo, March equinox, 0% masked pixels), spatially binned to "
            "2.5 deg, smoothing=0.07"
        )
    else:
        f.attrs["surface_map_id"] = "starry/img/earth.png (5-endmember Earth map)"
    f.attrs["ydeg"] = -1  # overwritten by caller with the real SpectralMap.ydeg value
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
    f.attrs["dtheta_deg"] = 360.0 / n_theta
    f.attrs["oversample_n"] = OVERSAMPLE_N
    f.attrs["oversample_order"] = OVERSAMPLE_ORDER
    f.attrs["code_version_date"] = CODE_VERSION_DATE
    f.attrs["git_commit"] = _git_commit()

    f.create_dataset("wav_um", data=wav)
    f.create_dataset("theta_orb_deg", data=np.linspace(0, 360, n_theta, endpoint=False))
    f.create_dataset("inclination_deg", shape=(n_inc,), maxshape=(n_inc,), dtype="f8")

    grid = f.create_group("grid")
    for name in ["alpha_deg", "theta_rot_deg", "phase_deg", "rho_mas"]:
        grid.create_dataset(name, shape=(n_inc, n_theta), maxshape=(n_inc, n_theta), dtype="f8")
    grid.create_dataset("iwa_visible", shape=(n_inc, n_theta), maxshape=(n_inc, n_theta), dtype="i1")

    # Both glint variants stored throughout: "glint_off" is diffuse
    # (Lambertian) flux only; "glint_on" is diffuse + specular ocean-glint
    # (computed at grid-center resolution only -- see compute_chunk()).
    f.attrs["glint_computation_note"] = (
        "Glint (specular_flux) is evaluated once per 15-min grid-center "
        "point, NOT oversampled at 1-min resolution the way diffuse flux "
        "is -- specular_flux costs ~28ms/point (dominated by one render() "
        "call per point, independent of wavelength count), so oversampling "
        "it 15x the same way would cost ~15x more for negligible benefit "
        "given how little orbital/rotational phase changes within one "
        "15-min window."
    )
    comp_kwargs = dict(compression="gzip", compression_opts=4)
    for variant in ["glint_off", "glint_on"]:
        f.create_dataset(
            f"spectra_{variant}", shape=(n_inc, n_theta, n_wav),
            maxshape=(n_inc, n_theta, n_wav), dtype="f8", **comp_kwargs,
        )

    f.attrs["perfect_reflector_note"] = (
        "Idealized 100%-albedo, spatially-uniform Lambertian-sphere "
        "reference flux at the same oversampled exposure geometry as "
        "spectra_glint_off/on (see compute_perfect_reflector_chunk() -- "
        "same construction as ReflectObservation.compute_flux's "
        "flux_perfect). spectra_glint_off/on / perfect_reflector cancels "
        "the stellar spectrum and 1/d^2 dilution exactly, and the "
        "phase-angle illumination factor to leading order, isolating the "
        "wavelength-dependent surface reflectance."
    )
    f.create_dataset(
        "perfect_reflector", shape=(n_inc, n_theta, n_wav),
        maxshape=(n_inc, n_theta, n_wav), dtype="f8", **comp_kwargs,
    )

    smear = f.create_group("exposure_smeared")
    smear.create_dataset("t_exp_min", data=np.array(TEXP_MULTIPLES, dtype="f8") * CADENCE_MIN)
    smear.attrs["t_exp_labels"] = TEXP_LABELS
    smear.create_dataset(
        "visible_fraction", shape=(n_inc, n_theta, n_texp),
        maxshape=(n_inc, n_theta, n_texp), dtype="f8",
    )

    for variant in ["glint_off", "glint_on"]:
        vgrp = f.create_group(f"exposure_smeared_{variant}")
        for name in ["full_window", "visible_only", "snr", "noise"]:
            vgrp.create_dataset(
                name, shape=(n_inc, n_theta, n_texp, n_wav),
                maxshape=(n_inc, n_theta, n_texp, n_wav), dtype="f8", **comp_kwargs,
            )

        hgrp = f.create_group(f"harmonic_decomposition_{variant}")
        nfreq = n_theta // 2 + 1
        hgrp.create_dataset(
            "power_spectrum", shape=(n_inc, nfreq, n_wav),
            maxshape=(n_inc, nfreq, n_wav), dtype="f8", **comp_kwargs,
        )
        hgrp.create_dataset(
            "retained_harmonic_count", shape=(n_inc, n_wav), maxshape=(n_inc, n_wav), dtype="i8"
        )
        hgrp.attrs["variance_threshold"] = CONVERGENCE_VARIANCE_THRESHOLD

    return f


def _git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=_REPO_ROOT,
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return "unavailable"


# ---------------------------------------------------------------------------
# Section 9: live diagnostic plots
# ---------------------------------------------------------------------------
def refresh_live_plots(theta_orb, spectra_so_far, n_filled, wav, rho_mas, iwa_visible,
                        iwa_mas, inclination_deg, obliquity_deg):
    wav_idx = np.linspace(0, len(wav) - 1, min(4, len(wav))).astype(int)

    fig, ax = plt.subplots(figsize=(8, 5))
    for wi in wav_idx:
        ax.plot(theta_orb[:n_filled], spectra_so_far[:n_filled, wi], label=f"{wav[wi]:.2f} um")
    ax.set_xlabel("theta_orb (deg)")
    ax.set_ylabel("Flux")
    ax.set_title(f"Live flux vs theta_orb -- i={inclination_deg:.1f} deg, obl={obliquity_deg} deg "
                 f"({n_filled}/{len(theta_orb)} pts)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(DATA_DIR, "live_flux.png"), dpi=100)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    if n_filled >= 8:
        mean_flux = np.nanmean(spectra_so_far[:n_filled], axis=1)
        power = np.abs(np.fft.rfft(mean_flux)) ** 2
        ax.semilogy(power[1:] + 1e-300)
        ax.set_xlabel("Harmonic number")
        ax.set_ylabel("Power (wavelength-averaged)")
        ax.set_title(f"Running Fourier power (cumulative, {n_filled} pts so far)")
    else:
        ax.text(0.5, 0.5, "Not enough points yet", ha="center", va="center")
    fig.tight_layout()
    fig.savefig(os.path.join(DATA_DIR, "live_fourier.png"), dpi=100)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(theta_orb[:n_filled], rho_mas[:n_filled], "-", color="0.5", lw=1)
    vis = iwa_visible[:n_filled]
    ax.scatter(theta_orb[:n_filled][vis], rho_mas[:n_filled][vis], c="C0", s=10, label="visible")
    ax.scatter(theta_orb[:n_filled][~vis], rho_mas[:n_filled][~vis], c="C3", s=10, label="IWA-masked")
    ax.axhline(iwa_mas, color="k", ls="--", lw=1, label="IWA")
    ax.set_xlabel("theta_orb (deg)")
    ax.set_ylabel("rho (mas)")
    ax.set_title(f"Projected separation -- i={inclination_deg:.1f} deg")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(DATA_DIR, "live_rho.png"), dpi=100)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Setup: default Earth-like SpectralMap (matches proxima_earth_test.py)
# ---------------------------------------------------------------------------
def build_earth_specmap_and_stellar_spectrum():
    regions = load_surface_spectra()
    other_spec = load_other_spectra()

    wav_deep = obs.wav_grid_from_R(1000, 0.4, 2.5)
    regions = build_continent_spectra(regions, other_spec, wav_deep=wav_deep)

    coast = spectres(
        wav_deep, regions["coast"][:, 0], regions["coast"][:, 1],
        fill=regions["coast"][:, 1][0],
    )

    image0 = plt.imread(os.path.join(_REPO_ROOT, "starry", "img", "earth.png"))

    wav = obs.wav_grid_from_R(WAV_R, WAV_MIN_UM, WAV_MAX_UM)

    _, contspec = obs.resample_to_R(
        WAV_R, regions["cont_noveg"][:, 0], regions["cont_noveg"][:, 1],
        wav_min=WAV_MIN_UM, wav_max=WAV_MAX_UM,
    )
    _, seaspec = obs.resample_to_R(
        WAV_R, regions["sea"][:, 0], regions["sea"][:, 1],
        wav_min=WAV_MIN_UM, wav_max=WAV_MAX_UM,
    )
    _, snowspec = obs.resample_to_R(
        WAV_R, regions["snow"][:, 0], regions["snow"][:, 1],
        wav_min=WAV_MIN_UM, wav_max=WAV_MAX_UM,
    )
    _, coastspec = obs.resample_to_R(
        WAV_R, wav_deep, coast, wav_min=WAV_MIN_UM, wav_max=WAV_MAX_UM,
    )

    print("Building Earth-like SpectralMap (5 endmembers: continent, ocean, "
          "snow, coast; default ydeg)...", flush=True)
    earth_map = SpectralMap(
        image0, wav,
        1.0, contspec,
        0.0, seaspec,
        snow_id=2.0, snow_spec=snowspec, snow_dims=(15, 41, 1, 25),
        coast_id=3.0, coast_spec=coastspec, coast_size=5,
    )

    print("Fitting spherical-harmonic surface map (get_specmap)...", flush=True)
    spec_map, scalar_map = earth_map.get_specmap(plot_scalar=False, return_map_only=False)[:2]
    print("get_specmap() completed.", flush=True)

    proxb_stellar_spec = obs.resample_to_R(
        WAV_R, other_spec["prox_cen_muscles"][:, 0], other_spec["prox_cen_muscles"][:, 1],
        wav_min=WAV_MIN_UM, wav_max=WAV_MAX_UM, stack=True,
    )
    # See the matching comment in build_hamster_specmap_and_stellar_spectrum():
    # other_spec["prox_cen_muscles"] is already erg/s/cm^2/um (converted once
    # at load time in load_other_spectra()); no second *100**2 needed here.
    star_spec = (
        proxb_stellar_spec[:, 1] * 1e-7 * 1e-6
        * proxb_stellar_spec[:, 0] / (h.value * c.value)
    )

    return earth_map, spec_map, scalar_map, wav, star_spec


# ydeg=30, single fixed smoothing=0.065 across all 211 native channels --
# the current production choice. Confirmed this session: (1) numerically
# safe in double precision (cond(A1)=2.6e14, and a direct double-vs-
# quadruple-precision (multi=True) flux comparison showed 0.000000%
# difference -- see the ydeg-limit investigation), and (2) gives ~3.5x
# better disk-integrated flux fidelity than ydeg=20 relative to a ydeg=38
# reference (RMS rel. error 0.57% vs 1.99% at full phase), even though it
# does not improve the separate (and much more expensive to move)
# peak-pixel recon_max metric. See also doy081_surface_map.npz (ydeg=20,
# smoothing=0.07) and doy081_surface_map_per_wavelength_smoothing.npz
# (ydeg=20, per-channel-optimized smoothing) for the other builds compared
# against this one.
HAMSTER_MAP_CACHE = os.path.join(
    OUT_DIR, "hamster_ringing_test_output/doy081_surface_map_ydeg30.npz"
)
HAMSTER_OCEAN_MASK_CACHE = os.path.join(
    OUT_DIR, "hamster_ringing_test_output/doy081_ocean_mask.npz"
)


def build_hamster_specmap_and_stellar_spectrum(map_cache=None):
    """
    Build the multi-wavelength spec_map/scalar_map directly from HAMSTER
    DOY081 hyperspectral reflectance data (Roccetti et al. 2024), instead
    of the default 5-endmember earth.png classification.

    Loads the pre-fitted coefficients from `build_hamster_surface_map.py`'s
    cache (`map_cache`, defaulting to `HAMSTER_MAP_CACHE`) rather than
    re-fitting the 211 wavelength channels here: that fitting is
    theano-heavy enough (each channel is a fresh `starry.Map.load()` call)
    that doing all of it inside this process risks the same OOM failure
    mode observed earlier this session for a similarly-sized sequential-fit
    run on this 8 GB machine. Run `build_hamster_surface_map.py` once
    beforehand (it isolates the fits into small subprocess batches) to
    produce a cache at a given ydeg/smoothing.

    HAMSTER data has no discrete surface-type classification to build a
    `SpectralMap` from (every pixel carries its own continuous spectrum,
    not a shared per-class spectrum) -- so this bypasses `SpectralMap`
    entirely and constructs the `starry.Map` objects' coefficients
    directly, mirroring exactly how `SpectralMap.get_specmap()` itself
    assembles a multi-wavelength map from per-wavelength scalar fits
    (`fullspecmap[1:, :, wl] = y[1:]`, `fullspecmap.amp[wl] = amp`).

    Returns a `(surface_info, spec_map, scalar_map, wav, star_spec)` tuple
    -- `surface_info` is a lightweight namespace exposing `.ydeg` and
    `.ringing_check` (summarizing the pre-validated smoothing choice) so
    that `main()`'s logging/attrs code works identically regardless of
    which builder function was used.
    """
    map_cache = map_cache or HAMSTER_MAP_CACHE
    if not os.path.exists(map_cache):
        raise FileNotFoundError(
            f"{map_cache} not found -- run build_hamster_surface_map.py "
            f"first to fit the HAMSTER DOY081 map."
        )

    d = np.load(map_cache)
    wav = d["wav"]
    y_full = d["y"]  # (nwav, (ydeg+1)**2)
    amp_full = d["amp"]  # (nwav,)
    ydeg = int(d["ydeg"])
    smoothing = float(d["smoothing"])
    bin_deg = float(d["bin_deg"])

    print(f"Loading pre-fitted HAMSTER DOY081 surface map from {map_cache} "
          f"(ydeg={ydeg}, smoothing={smoothing}, {bin_deg} deg spatial bins, "
          f"{len(wav)} wavelength channels)...", flush=True)

    spec_map = starry.Map(ydeg=ydeg, reflected=True, nw=len(wav), wav=wav)
    for wl in range(len(wav)):
        spec_map[1:, :, wl] = y_full[wl][1:]
        spec_map.amp[wl] = amp_full[wl]

    mid = len(wav) // 2
    scalar_map = starry.Map(ydeg=ydeg, reflected=True)
    scalar_map[1:, :] = y_full[mid][1:]
    scalar_map.amp = amp_full[mid]

    # Resample the stellar spectrum directly onto the actual cached `wav`
    # grid (HAMSTER's native 211-channel, 10nm-linear grid -- NOT the
    # WAV_R=50 grid used by the earth_png path). Using obs.resample_to_R
    # here would silently rebuild a *different*, mismatched wav_grid_from_R
    # grid rather than matching whatever's actually in the cache.
    other_spec = load_other_spectra()
    # prox_cen_muscles's own wavelength column is already in microns
    # (matching what obs.resample_to_R's wav_min/wav_max=WAV_MIN_UM/
    # WAV_MAX_UM comparisons assumed in the earth_png path).
    native_wav_um, native_flux = other_spec["prox_cen_muscles"][:, 0], other_spec["prox_cen_muscles"][:, 1]
    star_flux_resampled = spectres(wav, native_wav_um, native_flux)
    # native_flux is already in erg/s/cm^2/um -- load_other_spectra()
    # (reflect_corrections.py) converts the raw MUSCLES FITS data (WAVELENGTH
    # in Angstrom, FLUX in erg/s/cm^2/Angstrom) to microns/erg/s/cm^2/um by
    # multiplying FLUX by 10000 (=100**2) *once*, at load time. Only the
    # erg->J (1e-7) and photon-energy (um->m via 1e-6, divide by hc, times
    # wav) conversions belong here; an earlier version of this line
    # re-applied a second, spurious *100**2 Angstrom->um factor on top of
    # that already-converted flux, inflating star_spec (and everything
    # downstream: flux_rate, nobj, SNR) by exactly 10,000x -- confirmed
    # numerically this session (see the SNR investigation).
    star_spec = star_flux_resampled * 1e-7 * 1e-6 * wav / (h.value * c.value)

    ocean_mask = None
    if os.path.exists(HAMSTER_OCEAN_MASK_CACHE):
        ocean_mask = np.load(HAMSTER_OCEAN_MASK_CACHE)["ocean_mask"]
        print(f"Loaded ocean mask from {HAMSTER_OCEAN_MASK_CACHE}, shape={ocean_mask.shape} "
              f"(reprojected from earth.png -- see this session's investigation).", flush=True)
    else:
        print(f"WARNING: {HAMSTER_OCEAN_MASK_CACHE} not found -- glint will be zero.", flush=True)

    # Summarizes the smoothing-tuning work done separately this session
    # (find_minimal_smoothing swept representative wavelengths for this
    # ydeg; the resulting single fixed smoothing value, loaded above from
    # the cache itself, was verified via measure_ringing() to give
    # contrast_retained~1.00 with <2% residual overshoot at every one of
    # them), rather than re-running an expensive live check here. Also see
    # this session's ydeg=20-vs-30 disk-integrated flux-fidelity test
    # (ydeg=30 gives ~3.5x lower RMS relative error vs a ydeg=38 reference)
    # and the numerical-stability check (cond(A1) and multi=True
    # quadruple-precision comparison both confirm ydeg=30 is safe).
    import types
    ringing_check = dict(
        passed=True,
        note=(
            f"Pre-validated offline (see build_hamster_surface_map.py docstring): "
            f"ydeg={ydeg}, smoothing={smoothing} gives contrast_retained~1.00 "
            f"with <2% residual overshoot across representative wavelengths "
            f"(400-2400nm)."
        ),
    )
    surface_info = types.SimpleNamespace(ydeg=ydeg, ringing_check=ringing_check)

    return surface_info, spec_map, scalar_map, wav, star_spec, ocean_mask


KOFMAN_YDEG_DEFAULT = 20  # Kofman et al. 2024's own recommended minimum (see
                          # earth_kofman2024_reflection.build_earth_spectralmap
                          # docstring); much coarser than HAMSTER's ydeg=30
                          # since the surface itself is only piecewise-constant
                          # per class, not continuously varying.

KOFMAN_SURFACE_MAP_CACHE = os.path.join(OUT_DIR, "kofman_surface_map.nc")  # written by
                          # kofman2024_surface_map.py's real MODIS MCD12C1 (land cover) +
                          # MOD10CM/NSIDC (snow/ice) pipeline via its save_map() -- see
                          # that script's --help / build_spectralmap_from_modis docstring.


def build_kofman_specmap_and_stellar_spectrum(wav=None, ydeg=KOFMAN_YDEG_DEFAULT,
                                                 smoothing=None, include_snow=True,
                                                 map_cache=None, kofman_map_path=None):
    """
    Build spec_map/scalar_map from the original Kofman et al. (2024) 5-class
    surface classification (ocean, snow, soil, forest, grass), using REAL
    per-pixel MODIS MCD12C1 land-cover fractions (+ MOD10CM/NSIDC snow/ice) --
    not a geometric approximation -- for a direct comparison against the
    HAMSTER hyperspectral map.

    Same `(surface_info, spec_map, scalar_map, wav, star_spec, ocean_mask)`
    return contract as `build_hamster_specmap_and_stellar_spectrum` --
    interchangeable with it everywhere that function is used.

    `wav` defaults to HAMSTER's own cached wavelength grid (loaded from
    `map_cache` or `HAMSTER_MAP_CACHE`) so the two surface models are
    compared on identical wavelength sampling by default; pass an explicit
    `wav` to override.

    Land cover comes from `kofman_map_path` (default `KOFMAN_SURFACE_MAP_CACHE`,
    i.e. `kofman_surface_map.nc`), a NetCDF4 file written by
    `kofman2024_surface_map.py`'s `save_map()` after processing the real MODIS
    MCD12C1 annual land-cover product (ocean fraction is one of that product's
    own IGBP classes, known per-pixel from the data itself -- no geometric
    approximation or cartopy dependency needed) plus MOD10CM/NSIDC for
    snow/sea-ice. Raises `FileNotFoundError` with instructions if that cache
    doesn't exist -- run `kofman2024_surface_map.py` first (it also supports
    building straight from the raw MODIS/NSIDC files; see its own --help), or
    pass `kofman_map_path=` at an existing cache. This deliberately does not
    fall back to a cruder approximation: an earlier version of this function
    used `earth_kofman2024_reflection.make_land_ocean_mask()`'s crude lon/lat
    continent bounding boxes (60% land vs. Earth's real ~29%) whenever cartopy
    wasn't installed, which produced very unrealistic-looking (if internally
    self-consistent) coastlines -- the real MODIS data removes the need for
    that fallback (and for cartopy) entirely.

    `smoothing` defaults to None, meaning: run `find_minimal_smoothing()`
    (reflect_corrections.py) on a representative land/ocean albedo image at
    the given `ydeg` and use the contrast-maximizing value it finds, instead
    of a hand-picked constant -- the same ringing-vs-contrast tradeoff
    HAMSTER's own smoothing was tuned for (see
    `build_hamster_specmap_and_stellar_spectrum`'s docstring), just run
    inline here at call time rather than cached from an offline sweep,
    since Kofman's per-call SH fit is already cheap enough (unlike HAMSTER's
    211-channel fit) that there's no need for a separate caching step. Pass
    an explicit `smoothing` to skip this and use a fixed value instead.

    No cloud region and no `SpectralMap.add_clouds`/`add_poles`/`add_coast` calls:
    those three methods exist to synthesize plausible enhancements (stochastic
    cloud patches, idealized polar ice bands, a coastline buffer) on top of a
    hand-built binary land/ocean image with no independent cloud/snow/coastline
    data of its own -- see `build_earth_specmap_and_stellar_spectrum` (this
    module) for that workflow, which loads `starry/img/earth.png` and calls all
    three. The Kofman 5-class map has no such gap to fill: MCD12C1 already
    supplies real per-pixel land cover (so no cont/ocean geometric guessing is
    needed), Kofman's own 5 categories don't include a cloud class at all (the
    paper's categories are ocean/snow/soil/forest/grass, not 6), and
    MOD10CM/NSIDC supply the real snow/sea-ice mask directly (injected below) --
    so there's nothing left for these synthetic-enhancement methods to usefully
    add here.

    (`add_clouds`/`add_poles` also turned out to be broken as ways to express
    "add nothing" -- `add_clouds`'s default patch size blankets Kofman's whole
    91x144 grid, and `add_poles(0,0,0,0)` hits Python/numpy's `-0 == 0`, so
    `map[-sea_south:]` with `sea_south=0` selects the entire map instead of an
    empty slice, wiping it to a single value either way. Not a design flaw in
    those methods for their actual intended use -- `build_earth_specmap_and_
    stellar_spectrum` always calls them with real, nonzero pixel-row/patch-size
    arguments -- just confirmation they were never meant to be called with
    "do nothing" arguments the way disabling them here would have required.)

    `include_snow`, when True, injects the REAL MOD10CM/NSIDC snow/ice mask
    directly into `earth_map.map` after construction (see below) -- not via
    `add_poles`, for the reason above.

    Deliberately does NOT call earth_kofman2024_reflection.build_earth_spectralmap()
    or kofman2024_surface_map.build_spectralmap_from_modis() directly: both build
    their map via `from starry.extensions.reflect_dev_dir import SpectralMap` /
    `from starry.extensions.reflect_dev_dir.reflect import SpectralMap`, which
    resolves (see that package's __init__.py) to the OLDER, un-corrected
    `reflect.SpectralMap` -- not `reflect_corrections.SpectralMap`, the bugfixed
    class this entire pipeline (Planet, compute_chunk, specular_flux, ...) is
    otherwise built on exclusively. That older class's `get_areas()` raises
    `KeyError: 1.0` on this exact land/ocean mask, and even where it doesn't
    outright crash, using a different, independently-bugfixed SpectralMap
    implementation for only the Kofman comparison would undermine the
    comparison itself. Instead, this reuses only `build_earth_spectra`
    (earth_kofman2024_reflection.py) and `load_map` (kofman2024_surface_map.py)
    -- plain data helpers, no SpectralMap dependency -- and constructs the
    corrected `SpectralMap` (imported at this module's top) directly.
    """
    if wav is None:
        cache = map_cache or HAMSTER_MAP_CACHE
        if not os.path.exists(cache):
            raise FileNotFoundError(
                f"No wav given and {cache} not found to default from -- either run "
                f"build_hamster_surface_map.py first or pass wav= explicitly."
            )
        wav = np.load(cache)["wav"]

    from starry.extensions.reflect_dev_dir.earth_kofman2024_reflection import build_earth_spectra
    from starry.extensions.reflect_dev_dir.kofman2024_surface_map import load_map

    kofman_map_path = kofman_map_path or KOFMAN_SURFACE_MAP_CACHE
    if not os.path.exists(kofman_map_path):
        raise FileNotFoundError(
            f"{kofman_map_path} not found. Run kofman2024_surface_map.py first to process "
            f"the real MODIS MCD12C1/MOD10CM/NSIDC data into a cached surface map (see "
            f"that script's --help; it also supports building straight from raw MODIS/"
            f"NSIDC files), or pass kofman_map_path= at an existing cache."
        )
    # load_map() returns (fracs_5d, map_image) since commit 6c0d000b; this function needs
    # the ocean fraction, the snow/ice mask and the land/ocean image separately.
    from starry.extensions.reflect_dev_dir.kofman2024_surface_map import _KOFMAN_CLASSES
    import netCDF4 as nc4
    fracs_5d, map_image = load_map(kofman_map_path)
    ocean_frac = fracs_5d[_KOFMAN_CLASSES.index("ocean")]
    with nc4.Dataset(kofman_map_path, "r") as _ds:
        if "snow_mask" in _ds.variables:
            # Files written by save_map() carry the merged MOD10CM+NSIDC snow/ice mask
            # explicitly -- use it as-is. (For the legacy per-class format, frac_snow > 0.5
            # is NOT equivalent: it selected 1308 cells vs the 2615 in snow_mask.)
            snow_mask = np.asarray(_ds["snow_mask"][:]).astype(bool)
        else:
            snow_mask = fracs_5d[_KOFMAN_CLASSES.index("snow")] > 0.5
    print(f"Building Kofman et al. (2024) 5-class surface map from real MODIS/NSIDC data "
          f"({kofman_map_path}) (ydeg={ydeg}, snow={include_snow})...", flush=True)
    kofman_spectra = build_earth_spectra(wav)

    if smoothing is None:
        # Representative land/ocean albedo image at the map's own scalar
        # reference wavelength (scalar_wav=0.7um below) -- the sharp
        # land/ocean boundary this image carries is the dominant source of
        # ringing (snow caps are smooth low-frequency polar bands by
        # comparison), so tuning against it is representative of the map as
        # a whole, the same way HAMSTER's fixed smoothing was tuned against
        # a handful of representative wavelength images rather than all 211.
        scalar_idx = int(np.argmin(np.abs(wav - 0.7)))
        test_image = map_image.copy()
        test_image[test_image == 1.0] = kofman_spectra["cont"][scalar_idx]
        test_image[test_image == 0.0] = kofman_spectra["ocean"][scalar_idx]
        print(f"  Finding minimal smoothing for ydeg={ydeg} at wav={wav[scalar_idx]:.3f} um...",
              flush=True)
        smoothing_result = find_minimal_smoothing(test_image, ydeg, verbose=False)
        smoothing = smoothing_result["smoothing"]
        print(f"  -> smoothing={smoothing:.4f} (ringing-free threshold="
              f"{smoothing_result['smoothing_ringing_free']}, converged="
              f"{smoothing_result['converged']})", flush=True)

    # No cloud_id/cloud_spec and no snow_id passed to the constructor -- add_clouds and
    # add_poles are earth.png-workflow-only methods (see docstring); real land cover and
    # snow both come from MODIS/NSIDC data instead. Snow is injected directly into
    # earth_map.map below, after construction.
    earth_map = SpectralMap(
        map_image=map_image.copy(),
        wav=wav,
        cont_id=1.0, cont_spec=kofman_spectra["cont"],
        ocean_id=0.0, ocean_spec=kofman_spectra["ocean"],
        ydeg=ydeg, scalar_wav=0.7, smoothing=smoothing, roughness=0.0,
    )
    if include_snow:
        # Set snow_id/snow_spec directly (needed by _comp_scalarmap's per-wavelength
        # `image[image == self.snow_id] = self.snow_spec[i]` substitution) and inject the
        # REAL MOD10CM/NSIDC mask straight into earth_map.map. SpectralMap.__init__
        # already flipped map_image (self.map = np.flipud(map_image)), so the real
        # snow_mask (also "row 0 = North Pole", like map_image/land_fracs) needs the same
        # flip to land on the right pixels -- matches kofman2024_surface_map.build_map_image's
        # own snow_mask_for_injection pattern.
        earth_map.snow_id = 3.0
        earth_map.snow_spec = kofman_spectra["snow"]
        snow_mask_flipped = np.flipud(snow_mask)
        earth_map.map[snow_mask_flipped] = 3.0
        print(f"  Injected {int(snow_mask_flipped.sum())} real MOD10CM/NSIDC snow/ice cells.",
              flush=True)

    spec_map, scalar_map, *_ = earth_map.get_specmap(plot_scalar=False, return_map_only=False)

    # Real per-pixel MODIS ocean fraction (continuous-valued, not thresholded to binary
    # like map_image) -- same North-South flip needed to match starry.Map.load()'s row
    # convention as map_image/snow_mask above (SpectralMap.__init__'s internal
    # np.flipud(map_image)); confirmed empirically this session: un-flipped gave a +0.64
    # row-wise correlation between albedo and ocean fraction (should be strongly
    # negative), flipped gives -0.93.
    ocean_mask = np.flipud(ocean_frac)

    other_spec = load_other_spectra()
    native_wav_um, native_flux = other_spec["prox_cen_muscles"][:, 0], other_spec["prox_cen_muscles"][:, 1]
    star_flux_resampled = spectres(wav, native_wav_um, native_flux)
    star_spec = star_flux_resampled * 1e-7 * 1e-6 * wav / (h.value * c.value)

    import types
    surface_info = types.SimpleNamespace(
        ydeg=ydeg,
        ringing_check=dict(
            passed=None,
            note="Not validated (no check_ringing()/measure_ringing() run for the Kofman "
                 "5-class map -- see build_hamster_specmap_and_stellar_spectrum's ydeg=30 "
                 "validation for comparison; this map uses ydeg=20 per Kofman et al. 2024's "
                 "own recommendation, not independently re-verified here).",
        ),
    )

    return surface_info, spec_map, scalar_map, wav, star_spec, ocean_mask


# ---------------------------------------------------------------------------
# Noise/SNR via the ELT model (ReflectObservation's existing formulas)
# ---------------------------------------------------------------------------
def resolution_element_rpow(wav):
    """
    Effective per-wavelength resolving power R_eff(wav) = wav/delta_lambda,
    with delta_lambda taken directly from the actual local spacing of `wav`
    (via np.gradient) rather than assumed as one fixed number -- so this is
    automatically correct for a wavelength grid of any construction:
    ~constant (matching WAV_R) for the earth_png path's
    `obs.wav_grid_from_R()` grid (which *is* built at fixed R, so R_eff
    recovers that same value self-consistently), and correctly *varying*
    (R~40 at 0.4um to R~250 at 2.5um) for the hamster path's fixed-10nm-
    spacing native grid, which is not a constant-R grid at all.

    Physically, `rpow` represents spectral binning from the real
    spectrograph's native resolution (R~100,000, matching
    ReflectObservation's own default and the loaded ANDES slit-efficiency
    tables) down onto whichever `wav` grid the signal actually lives on. A
    single fixed R=50 (this pipeline's earlier choice) only matched the
    HAMSTER grid's actual ~10nm bin width by coincidence near 0.5um
    (0.5/50=10nm) and was off by up to ~5x elsewhere across the band --
    found while investigating unrealistically high SNR this session.
    """
    delta_lambda = np.gradient(wav)
    return wav / delta_lambda


def build_noise_context(planet, wav):
    # obs.Telescope()'s bare defaults are 2-element arrays (split by
    # wavelength regime, obs < 0.95um vs >= 0.95um); scalar-ize them here,
    # matching proxima_earth_test.py's construction exactly, to avoid
    # array-broadcasting surprises through the noise formulas.
    telescope = obs.Telescope(
        d_spec_aper=0.87, det_pix_size=10, read_noise=1, dar_curr=1, AO="No AO",
    )
    obs_ctx = ReflectObservation(
        telescope, planet, wav, rpow=resolution_element_rpow(wav),
        obs_per_night=1, num_nights=1, texp=CADENCE_MIN, ndit=1, cadence=CADENCE_MIN,
        to_plot=False,
    )
    return obs_ctx


def compute_snr(obs_ctx, flux_rate, texp_min):
    """
    flux_rate: (..., nwav) array of flux in the same rate units as
    Planet.specmap.flux()*star_spec (photons/s/cm^2/um-like). Converts to
    the integrated-count units ReflectObservation.nobj()/noise_*() expect
    (matching the convention in integrate_over_texp's Simpson integration),
    computes noise and SNR via the *existing* noise-model methods.
    """
    obs_ctx.texp = texp_min
    # ReflectObservation.__init__'s own ndit-auto-scaling ("a single
    # exposure can't exceed ~30 min without splitting into dithered
    # sub-reads") only runs at construction time, against
    # build_noise_context()'s ndit=1 baseline. Mutating `.texp` here (often
    # to a much longer effective integration, e.g. 600 min for a co-added
    # 10-hr run) would otherwise silently leave `.ndit` stuck at 1,
    # undercounting the read-noise term for what would actually require
    # ~ceil(texp_min/30) dithered reads -- found while investigating
    # unrealistically high SNR this session.
    obs_ctx.ndit = int(np.floor(texp_min / 30.0) + 1) if texp_min > 30.0 else 1
    integrated_flux = flux_rate * texp_min * 60.0
    noise = obs_ctx.noise_per_res_elem_from_nobj(flux=integrated_flux)
    nobj = obs_ctx.nobj(flux=integrated_flux)
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = np.where(noise > 0, nobj / noise, 0.0)
    return snr, noise


# ---------------------------------------------------------------------------
# Main per-(obliquity, inclination) processing
# ---------------------------------------------------------------------------
def process_combination(h5f, i_inc, inclination_deg, obliquity_deg, specmap, scalarmap,
                          star_spec, wav, theta_orb, t_center_min, n_steps, chunk_size,
                          log_fh, ocean_mask=None, include_orbital_doppler=True):
    """
    Process one (obliquity, inclination) combination, computing and saving
    BOTH glint-off (diffuse only) and glint-on (diffuse + specular) results
    at every downstream stage (raw spectra, exposure smearing, SNR,
    harmonic decomposition) -- see `compute_chunk()` for how glint itself
    is computed (grid-center resolution only, not oversampled).
    """
    planet = build_planet(specmap, scalarmap, star_spec, obliquity_deg, inclination_deg,
                           ocean_mask=ocean_mask)

    diffuse_full = np.full((n_steps, len(wav)), np.nan)
    glint_full = np.zeros((n_steps, len(wav)))
    theta_rot = np.zeros(n_steps)
    phase_deg = np.zeros(n_steps)
    alpha_deg = np.zeros(n_steps)
    rho_mas = np.zeros(n_steps)
    iwa_visible = np.zeros(n_steps, dtype=bool)

    total_nan = 0
    total_failed = 0
    t0 = time.time()

    for start in range(0, n_steps, chunk_size):
        end = min(start + chunk_size, n_steps)
        chunk_t0 = time.time()
        result = compute_chunk(planet, t_center_min[start:end], wav=wav,
                                 include_orbital_doppler=include_orbital_doppler)
        perfect_chunk = compute_perfect_reflector_chunk(
            planet, t_center_min[start:end], wav, include_orbital_doppler=include_orbital_doppler,
        )
        chunk_dt = time.time() - chunk_t0

        diffuse_full[start:end] = result["spectra_diffuse"]
        glint_full[start:end] = result["spectra_glint"]
        theta_rot[start:end] = result["theta_deg"]
        phase_deg[start:end] = result["phase_deg"]
        alpha_deg[start:end] = result["alpha_deg"]
        rho_mas[start:end] = result["rho_mas"]
        iwa_visible[start:end] = result["iwa_visible"]
        total_nan += result["nan_count"]
        total_failed += result["n_failed"]

        total_this = result["spectra_diffuse"] + result["spectra_glint"]
        finite = total_this[np.isfinite(total_this)]
        fmin = float(np.min(finite)) if finite.size else float("nan")
        fmax = float(np.max(finite)) if finite.size else float("nan")
        msg = (
            f"  [i={inclination_deg:.2f} obl={obliquity_deg}] chunk {start}-{end}/{n_steps}: "
            f"flux(glint-on) [{fmin:.4g}, {fmax:.4g}], nan={result['nan_count']}, "
            f"failed={result['n_failed']}, {chunk_dt:.2f}s"
        )
        print(msg, flush=True)
        log_fh.write(msg + "\n")
        log_fh.flush()

        refresh_live_plots(
            theta_orb, diffuse_full + glint_full, end, wav, rho_mas, iwa_visible,
            compute_iwa_mas(), inclination_deg, obliquity_deg,
        )

        # Write this chunk's raw spectra/grid columns to disk immediately.
        h5f["spectra_glint_off"][i_inc, start:end, :] = result["spectra_diffuse"]
        h5f["spectra_glint_on"][i_inc, start:end, :] = total_this
        h5f["perfect_reflector"][i_inc, start:end, :] = perfect_chunk
        h5f["grid/theta_rot_deg"][i_inc, start:end] = result["theta_deg"]
        h5f["grid/phase_deg"][i_inc, start:end] = result["phase_deg"]
        h5f["grid/alpha_deg"][i_inc, start:end] = result["alpha_deg"]
        h5f["grid/rho_mas"][i_inc, start:end] = result["rho_mas"]
        h5f["grid/iwa_visible"][i_inc, start:end] = result["iwa_visible"].astype("i1")
        h5f.flush()

    h5f["inclination_deg"][i_inc] = inclination_deg
    total_dt = time.time() - t0
    print(f"  Combination complete in {total_dt:.1f}s "
          f"(total nan={total_nan}, failed={total_failed}).", flush=True)

    # --- Exposure-time smearing (§6) + noise/SNR + harmonic decomposition
    #     (§7), on the full periodic grid, for BOTH glint variants ---
    obs_ctx = build_noise_context(planet, wav)
    os.chdir(SLIT_EFF_DIR)  # slit_eff_interp() loads tables via a bare filename

    variants = {"glint_off": diffuse_full, "glint_on": diffuse_full + glint_full}
    harmonics = {}
    for variant_name, spectra_variant in variants.items():
        for it, mult in enumerate(TEXP_MULTIPLES):
            texp_min = mult * CADENCE_MIN
            full, visible_only, vis_frac = smear_exposure(spectra_variant, iwa_visible, mult)
            snr_full, noise_full = compute_snr(obs_ctx, full, texp_min)

            grp = f"exposure_smeared_{variant_name}"
            h5f[f"{grp}/full_window"][i_inc, :, it, :] = full
            h5f[f"{grp}/visible_only"][i_inc, :, it, :] = visible_only
            h5f[f"{grp}/snr"][i_inc, :, it, :] = snr_full
            h5f[f"{grp}/noise"][i_inc, :, it, :] = noise_full
            if variant_name == "glint_off":
                # Visibility (IWA masking) doesn't depend on glint -- shared.
                h5f["exposure_smeared/visible_fraction"][i_inc, :, it] = vis_frac

        harm = harmonic_decomposition(spectra_variant)
        h5f[f"harmonic_decomposition_{variant_name}/power_spectrum"][i_inc] = harm["power"]
        h5f[f"harmonic_decomposition_{variant_name}/retained_harmonic_count"][i_inc] = harm["retained_harmonics"]
        harmonics[variant_name] = harm

    h5f.flush()

    return dict(
        spectra=variants["glint_on"], spectra_glint_off=variants["glint_off"],
        theta_rot=theta_rot, phase_deg=phase_deg,
        alpha_deg=alpha_deg, rho_mas=rho_mas, iwa_visible=iwa_visible,
        harmonic=harmonics["glint_on"], harmonic_glint_off=harmonics["glint_off"],
        planet=planet,
    )


# ---------------------------------------------------------------------------
# End-of-run summary plots (§10) + run manifest (§11)
# ---------------------------------------------------------------------------
def make_summary_plots(all_results, theta_orb, wav, anchors, bounds):
    for obl, inc_results in all_results.items():
        fig, ax = plt.subplots(figsize=(10, 6))
        mid_wav = len(wav) // 2
        for inc_deg, res in sorted(inc_results.items()):
            ax.plot(theta_orb, res["spectra"][:, mid_wav], label=f"i={inc_deg:.1f} deg")
        ax.set_xlabel("theta_orb (deg)")
        ax.set_ylabel(f"Flux @ {wav[mid_wav]:.2f} um")
        ax.set_title(f"Light curves, obliquity={obl} deg")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(DATA_DIR, f"summary_lightcurves_obl{obl:g}.png"), dpi=120)
        plt.close(fig)

    obliquities = sorted(all_results.keys())
    inclinations = sorted(next(iter(all_results.values())).keys())

    # Harmonic/Fourier decomposition diagnostics (spec section 7) -- shared
    # with proxima_rotational_phase_grid.py via harmonic_diagnostics.py, so
    # there's one implementation of these plots regardless of which grid
    # script produced the data.
    from starry.extensions.reflect_dev_dir.harmonic_diagnostics import (
        harmonic_data_from_live_results, plot_harmonic_diagnostics,
    )
    for variant in ["glint_on", "glint_off"]:
        harm_data = harmonic_data_from_live_results(
            all_results, wav, source="orbital", variant=variant,
        )
        plot_harmonic_diagnostics(harm_data, out_dir=DATA_DIR)

    obl0 = obliquities[0]
    fig, axs = plt.subplots(len(inclinations), 1, figsize=(9, 3 * len(inclinations)), sharex=True)
    if len(inclinations) == 1:
        axs = [axs]
    mid_wav = len(wav) // 2
    for ax, inc in zip(axs, inclinations):
        spectra = all_results[obl0][inc]["spectra"]
        iwa_vis = all_results[obl0][inc]["iwa_visible"]
        ax.plot(theta_orb, spectra[:, mid_wav], color="0.5", lw=1, label="instantaneous")
        for mult, label in zip(TEXP_MULTIPLES, TEXP_LABELS):
            full, _, _ = smear_exposure(spectra, iwa_vis, mult)
            ax.plot(theta_orb, full[:, mid_wav], lw=1, label=label)
        ax.set_ylabel(f"i={inc:.1f} deg")
        ax.legend(fontsize=6, ncol=4)
    axs[-1].set_xlabel("theta_orb (deg)")
    fig.suptitle(f"Exposure-smearing effect, obliquity={obl0} deg")
    fig.tight_layout()
    fig.savefig(os.path.join(DATA_DIR, "summary_exposure_smearing.png"), dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    frac_lost = [
        1.0 - np.mean(all_results[obl0][inc]["iwa_visible"]) for inc in inclinations
    ]
    ax.bar([f"{i:.1f}" for i in inclinations], frac_lost)
    ax.set_xlabel("Inclination (deg)")
    ax.set_ylabel("Fraction of orbit IWA-masked")
    ax.set_title(f"IWA-masked fraction vs inclination (obliquity={obl0} deg)")
    fig.tight_layout()
    fig.savefig(os.path.join(DATA_DIR, "summary_iwa_masked_fraction.png"), dpi=120)
    plt.close(fig)


def write_run_manifest(anchors, bounds, n_steps, dtheta_deg, convergence_result, wav,
                         surface="hamster", include_orbital_doppler=True):
    manifest = dict(
        timestamp=CODE_VERSION_DATE,
        git_commit=_git_commit(),
        include_orbital_doppler=include_orbital_doppler,
        surface_source=surface,
        surface_note=(
            "HAMSTER DOY081.nc (Roccetti et al. 2024), March equinox, 0% "
            "masked pixels at every wavelength; spatially binned to 2.5 deg; "
            "ydeg=20, smoothing=0.07 fixed across all wavelength channels "
            "(see build_hamster_surface_map.py)."
            if surface == "hamster" else
            "starry/img/earth.png, 5-endmember (continent/ocean/snow/coast) "
            "classification; default ydeg/smoothing."
        ),
        p_orb_days=P_ORB_DAYS, semi_a_au=SEMI_A_AU, dist_pc=DIST_PC,
        rstar_rsun=RSTAR_RSUN, eccentricity=0.0,
        obliquities_deg=OBLIQUITIES_DEG,
        msini_mearth=MSINI_MEARTH, m_max_mearth=M_MAX_MEARTH,
        inclination_anchors_deg=anchors, inclination_bounds=bounds,
        cadence_min=CADENCE_MIN, n_theta_steps=n_steps, dtheta_deg=dtheta_deg,
        dtheta_correction_note=(
            "Spec's stated Delta-theta ~= 0.1396 deg/step is inconsistent "
            "with its own confirmed N_steps=1074 (360/1074 = 0.3353 "
            "deg/step, which also falls out of the given formula "
            "360*(15/60)/(11.18465*24) when evaluated correctly). Used "
            "0.3353 deg/step; N_steps=1074 was already correct."
        ),
        oversample_n=OVERSAMPLE_N, oversample_order=OVERSAMPLE_ORDER,
        texp_multiples=TEXP_MULTIPLES, texp_labels=TEXP_LABELS,
        wav_R=WAV_R, wav_min_um=WAV_MIN_UM, wav_max_um=WAV_MAX_UM,
        snr_rpow_note=(
            "rpow (spectral resolving power used in the noise model) is a "
            "per-wavelength array R_eff(wav)=wav/delta_lambda, with "
            "delta_lambda taken from the actual local spacing of the wav "
            "grid (np.gradient) -- see resolution_element_rpow(). NOT a "
            "single fixed value; full array reconstructable from wav_um "
            "in the HDF5 output."
        ),
        snr_rpow_min=float(np.min(resolution_element_rpow(wav))),
        snr_rpow_max=float(np.max(resolution_element_rpow(wav))),
        cadence_convergence_check=convergence_result,
        numpy_version=np.__version__, starry_version=getattr(starry, "__version__", "unknown"),
        h5py_version=h5py.__version__,
    )
    with open(os.path.join(DATA_DIR, "run_manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2, default=str)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(test_mode=False, surface="hamster", hamster_cache=None, include_orbital_doppler=True):
    os.makedirs(DATA_DIR, exist_ok=True)

    anchors, bounds = compute_inclination_anchors()
    print(f"Inclination anchors (deg): {anchors}", flush=True)
    print(f"  i_min={bounds['i_min']:.3f}  i*={bounds['i_star']:.3f}  "
          f"i_max={bounds['i_max']:.3f}  IWA={bounds['iwa_mas']:.3f} mas", flush=True)

    theta_orb, t_center_min, n_steps, dtheta_deg, p_orb_min = build_theta_orb_grid()
    print(f"Cadence grid: N_steps={n_steps}, dtheta={dtheta_deg:.4f} deg/step "
          f"(spec's stated 0.1396 deg/step does not match its own N_steps=1074; "
          f"using 360/1074 instead -- see run manifest).", flush=True)

    if test_mode:
        chunk_size = 16
        n_steps = 32
        theta_orb = theta_orb[:n_steps]
        t_center_min = t_center_min[:n_steps]
        inclinations = [anchors[1]]
        obliquities = [OBLIQUITIES_DEG[1]]
        print("*** TEST MODE: reduced grid (1 inc x 1 obl x 32 theta points) ***", flush=True)
    else:
        chunk_size = CHUNK_SIZE
        inclinations = anchors
        obliquities = OBLIQUITIES_DEG

    ocean_mask = None
    if surface == "hamster":
        earth_map, specmap, scalarmap, wav, star_spec, ocean_mask = (
            build_hamster_specmap_and_stellar_spectrum(map_cache=hamster_cache)
        )
    elif surface == "earth_png":
        earth_map, specmap, scalarmap, wav, star_spec = build_earth_specmap_and_stellar_spectrum()
    else:
        raise ValueError(f"Unknown surface source: {surface!r} (expected 'hamster' or 'earth_png')")
    wav_desc = (
        "HAMSTER native resolution, 10nm linear spacing" if surface == "hamster"
        else f"R={WAV_R}, VRE band setup"
    )
    print(f"Wavelength grid: {len(wav)} channels, {wav[0]:.3f}-{wav[-1]:.3f} um ({wav_desc}).", flush=True)
    print(f"Surface map ydeg={earth_map.ydeg}; ringing check: {earth_map.ringing_check}", flush=True)
    print(f"Ocean mask / glint: {'enabled' if ocean_mask is not None else 'DISABLED (no mask)'}", flush=True)

    # In --test mode, run the convergence check on a small, cheap cadence
    # pair instead of the full 15min/7.5min (1074/2148-point) grids, purely
    # to exercise the code path quickly.
    conv_cadences = (P_ORB_DAYS * 24 * 60 / 32, P_ORB_DAYS * 24 * 60 / 64) if test_mode else (15.0, 7.5)
    converged, conv_results, rel_change = cadence_convergence_check(
        specmap, scalarmap, star_spec, cadences=conv_cadences,
        oversample_override=3 if test_mode else None,
    )
    convergence_summary = dict(
        converged=converged,
        median_rel_change=float(np.median(rel_change)),
        max_rel_change=float(np.max(rel_change)),
    )
    status = "OK" if converged else "WARNING"
    print(f"[{status}] Cadence convergence check (15min vs 7.5min, i=45, obl=23.5): "
          f"median rel. change in retained-harmonic count = "
          f"{convergence_summary['median_rel_change']:.4f} (tol={CONVERGENCE_REL_TOL})", flush=True)
    if not converged:
        print("  WARNING: retained-harmonic count has not converged at 15-min cadence -- "
              "flagging for cadence re-evaluation, proceeding anyway.", flush=True)

    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for cad, res in conv_results.items():
        axs[0].semilogy(np.mean(res["harm"]["power"][1:], axis=1), label=f"{cad} min")
    axs[0].set_xlabel("Harmonic number")
    axs[0].set_ylabel("Wavelength-mean power")
    axs[0].legend()
    axs[0].set_title("Cadence-convergence power spectra")
    axs[1].plot(rel_change)
    axs[1].axhline(CONVERGENCE_REL_TOL, color="k", ls="--")
    axs[1].set_xlabel("Wavelength channel")
    axs[1].set_ylabel("Rel. change in retained-harmonic count")
    axs[1].set_title(f"converged={converged}")
    fig.tight_layout()
    fig.savefig(os.path.join(DATA_DIR, "summary_cadence_convergence.png"), dpi=120)
    plt.close(fig)

    log_path = os.path.join(DATA_DIR, "run_log.txt")
    all_results = {}
    with open(log_path, "a") as log_fh:
        log_fh.write(f"\n=== Run started {CODE_VERSION_DATE} (test_mode={test_mode}) ===\n")

        for obl in obliquities:
            n_inc = len(inclinations)
            h5f = open_output_file(
                obl, n_inc, n_steps, len(wav), len(TEXP_MULTIPLES), anchors, bounds, wav,
                surface=surface,
            )
            h5f.attrs["ydeg"] = earth_map.ydeg
            all_results[obl] = {}

            for i_inc, inc in enumerate(inclinations):
                print(f"\n=== Processing obliquity={obl} deg, inclination={inc:.3f} deg "
                      f"({i_inc + 1}/{n_inc}) ===", flush=True)
                res = process_combination(
                    h5f, i_inc, inc, obl, specmap, scalarmap, star_spec, wav,
                    theta_orb, t_center_min, n_steps, chunk_size, log_fh,
                    ocean_mask=ocean_mask, include_orbital_doppler=include_orbital_doppler,
                )
                all_results[obl][inc] = res

            h5f.close()
            print(f"Wrote {os.path.join(DATA_DIR, f'proxima_grid_obl{obl:g}.h5')}", flush=True)

    if not test_mode:
        make_summary_plots(all_results, theta_orb, wav, anchors, bounds)
    write_run_manifest(anchors, bounds, n_steps, dtheta_deg, convergence_summary, wav,
                         surface=surface, include_orbital_doppler=include_orbital_doppler)
    print("\nRUN COMPLETE.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="Reduced-grid smoke test.")
    parser.add_argument(
        "--surface", choices=["hamster", "earth_png"], default="hamster",
        help="Surface map source: 'hamster' (default, HAMSTER DOY081 real "
             "hyperspectral data, requires build_hamster_surface_map.py to "
             "have been run first) or 'earth_png' (the original 5-endmember "
             "earth.png classification).",
    )
    parser.add_argument(
        "--hamster-cache", type=str, default=None,
        help="Override path to the pre-fitted HAMSTER surface-map .npz cache "
             "(only used when --surface=hamster). Defaults to HAMSTER_MAP_CACHE "
             "(currently doy081_surface_map_ydeg30.npz: ydeg=30, single fixed "
             "smoothing=0.065, 211 native wavelength channels).",
    )
    parser.add_argument(
        "--no-orbital-doppler", action="store_true",
        help="Disable the orbital-motion Doppler shift (Planet.get_radial_velocity, "
             "applied via _doppler_shift_rows) applied by default to the diffuse, "
             "glint, and perfect-reflector flux -- matches ReflectObservation's own "
             "include_orbital_doppler=True default.",
    )
    args = parser.parse_args()
    main(test_mode=args.test, surface=args.surface, hamster_cache=args.hamster_cache,
         include_orbital_doppler=not args.no_orbital_doppler)
