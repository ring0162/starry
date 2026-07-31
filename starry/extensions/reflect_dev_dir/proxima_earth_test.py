"""
Earth-like surface on Proxima Centauri b, using reflect_corrections.py.

Replicates cells 14-17 of reflect.ipynb (the "No PSB" / plain Earth-like
surface case), but using the corrected SpectralMap/Planet/ReflectObservation
classes and spectral loader utilities in reflect_corrections.py rather than
the notebook's own copy-pasted class definitions and hardcoded personal
paths. In particular this exercises the two albedo-normalization fixes made
in reflect_corrections.py (see its module history): removing the ad hoc
pixel stretch/shift in SpectralMap._comp_scalarmap, and adding the missing
factor of pi when converting flux/flux_perfect into physical albedo units
in ReflectObservation.generate_obs().

The notebook's cell 17 also plots an "alb_with" (PSB-mixed coastline) curve
that is never actually computed by cells 15-16 as given -- only the "No PSB"
curve is. This script reproduces the "No PSB" case only.

Data dependency note: the Earth surface image is read from
`earth.png` (bundled with starry, `starry/img/earth.png`) rather than the
notebook's personal `starry_stable` conda env copy, for portability. The
Proxima Centauri MUSCLES stellar spectrum FITS file was missing from the
bundled `input_spectra/proximab/` directory and has been copied in from
`~/Desktop/input_spectra_backup/proximab/` so that `load_other_spectra()`
works as designed.
"""

import os
import sys

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
# Ensure this checkout's copy of starry (with this session's changes) is
# imported, not whatever editable-installed copy sys.path would otherwise
# resolve first. reflect_dev_dir is starry/extensions/reflect_dev_dir --
# three levels below the repo root. Computed from __file__ (not hardcoded)
# so this works from any checkout/worktree, not just the one this was
# written in.
_REPO_ROOT = os.path.abspath(os.path.join(OUT_DIR, "..", "..", ".."))
sys.path.insert(0, _REPO_ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
)

# ---------------------------------------------------------------------------
# Cells 2/4/5: load surface + stellar spectra, build the "no vegetation"
# continent composite and coastal spectrum (matches reflect.ipynb exactly;
# cont_noveg does not depend on trees_continuum, so a missing trees_cont.txt
# is harmless here).
# ---------------------------------------------------------------------------
regions = load_surface_spectra()
other_spec = load_other_spectra()

wav_deep = obs.wav_grid_from_R(1000, 0.4, 2.5)
regions = build_continent_spectra(regions, other_spec, wav_deep=wav_deep)

coast = spectres(
    wav_deep, regions["coast"][:, 0], regions["coast"][:, 1],
    fill=regions["coast"][:, 1][0],
)

# ---------------------------------------------------------------------------
# Cell 14: build the Earth-like SpectralMap.
# ---------------------------------------------------------------------------
image0 = plt.imread(os.path.join(_REPO_ROOT, "starry", "img", "earth.png"))

R = 50
wav_min = 0.41
wav_max = 2.4
wav = obs.wav_grid_from_R(R, wav_min, wav_max)

_, contspec = obs.resample_to_R(
    R, regions["cont_noveg"][:, 0], regions["cont_noveg"][:, 1],
    wav_min=wav_min, wav_max=wav_max,
)
_, seaspec = obs.resample_to_R(
    R, regions["sea"][:, 0], regions["sea"][:, 1],
    wav_min=wav_min, wav_max=wav_max,
)
_, snowspec = obs.resample_to_R(
    R, regions["snow"][:, 0], regions["snow"][:, 1],
    wav_min=wav_min, wav_max=wav_max,
)
_, coastspec = obs.resample_to_R(
    R, wav_deep, coast, wav_min=wav_min, wav_max=wav_max,
)

print("Building Earth-like SpectralMap...", flush=True)
earth_map = SpectralMap(
    image0,
    wav,
    1.0, contspec,
    0.0, seaspec,
    snow_id=2.0, snow_spec=snowspec, snow_dims=(15, 41, 1, 25),
    coast_id=3.0, coast_spec=coastspec, coast_size=5,
)

# ---------------------------------------------------------------------------
# Cell 15: fit the spherical-harmonic map, build the Proxima Centauri
# stellar spectrum, and construct the planet.
# ---------------------------------------------------------------------------
print("Fitting spherical-harmonic surface map (get_specmap)...", flush=True)
spec_map, scalar_map, _, _, _, _, _, _, _ = earth_map.get_specmap(
    plot_scalar=False, return_map_only=False
)
print("get_specmap() completed", flush=True)

proxb_stellar_spec = obs.resample_to_R(
    R,
    other_spec["prox_cen_muscles"][:, 0],
    other_spec["prox_cen_muscles"][:, 1],
    wav_min=wav_min, wav_max=wav_max, stack=True,
)

prox_Earth = Planet(
    spec_map,
    scalar_map,
    # other_spec["prox_cen_muscles"] is already erg/s/cm^2/um (converted once
    # at load time in load_other_spectra(), reflect_corrections.py); no
    # second *100**2 Angstrom->um factor needed here (that duplication was
    # inflating star_spec, and hence SNR, by 10,000x -- see this session's
    # SNR investigation in proxima_phase_grid.py).
    star_spec=proxb_stellar_spec[:, 1] * 1e-7 * 1e-6
    * proxb_stellar_spec[:, 0] / (h.value * c.value),
    phase_init=0.0,
    theta_init=90.0,
    obl=23.5,
)
print("Planet constructed", flush=True)

# ---------------------------------------------------------------------------
# Cell 16: simulate the observation and compute apparent albedo.
# include_glint=False to match the notebook's original test exactly (it
# predates the specular-glint model, which is additive and not part of
# this comparison).
# ---------------------------------------------------------------------------
prox_Earth.obl = 23.5
prox_Earth.theta_init = 30.0
prox_Earth.phase_init = 0.0

obs_test = ReflectObservation(
    obs.Telescope(
        d_spec_aper=0.87, det_pix_size=10, read_noise=1, dar_curr=1, AO="No AO"
    ),
    prox_Earth,
    wav,
    rpow=50.0,
    obs_per_night=1,
    num_nights=1,
    texp=8 * 60,
    ndit=1,
    cadence=8 * 60,
)

# Telescope.slit_eff_interp() (called internally by generate_obs()'s noise
# model) loads its ESO slit-efficiency table via a bare relative filename
# (e.g. 'slit_eff_noAO.txt'), not a path relative to obs_noise.py -- a
# pre-existing fragility in obs_noise.py, not something introduced here.
# Change into the directory containing those tables so the load succeeds
# regardless of where this script was invoked from.
os.chdir(f"{OUT_DIR}/input_spectra/ANDES_slitefficiency_tables")

print("Running generate_obs()...", flush=True)
(
    flux,
    flux_diffuse,
    flux_glint,
    obs_data,
    noise,
    albedo,
    albedo_noise,
    albedo_err,
    contrast,
    contrast_noise,
    contrast_err,
    obs_params,
) = obs_test.generate_obs(if_plot=False, include_glint=False)
print("generate_obs() completed", flush=True)

print(f"albedo shape: {albedo.shape}", flush=True)
print(f"albedo[0][0] range: {albedo[0][0].min():.4f} to {albedo[0][0].max():.4f}", flush=True)
print(f"any nan: {np.any(np.isnan(albedo))}", flush=True)
print(f"any negative: {np.any(albedo < 0)}", flush=True)

# ---------------------------------------------------------------------------
# Cell 17 (adapted): plot the apparent albedo spectrum. Only the "No PSB"
# curve is available from cells 15-16 as given -- see module docstring.
# ---------------------------------------------------------------------------
plt.figure(figsize=(10, 6))
plt.plot(obs_test.wav, albedo[0][0], label="No PSB")
plt.xlabel(r"Wavelength ($\mu$m)")
plt.ylabel("Apparent Albedo")
plt.legend()
plt.savefig(f"{OUT_DIR}/proxima_earth_albedo.png", dpi=120)
print(f"Saved plot to {OUT_DIR}/proxima_earth_albedo.png", flush=True)

print("\nTEST COMPLETE", flush=True)
