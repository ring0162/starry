"""
Double-step (3-level, 2-break) reflectance model fits, via nested sampling,
to the full grid of simulated spectra from either proxima_phase_grid.py
(orbital grid) or proxima_rotational_phase_grid.py (rotational grid).

Model (5 free parameters)
--------------------------
    reflectance(wav) = R1   for wav <  lam1
                      = R2   for lam1 <= wav < lam1 + dlam
                      = R3   for wav >= lam1 + dlam

`R1`, `R2`, `R3` are three independent reflectance levels. `lam1` is the
wavelength of the first transition (R1 -> R2) -- e.g. the vegetation red
edge (VRE) wavelength, if the surface has one. `dlam` is a wavelength SPAN
added to `lam1` to give the second transition's wavelength, `lam2 = lam1 +
dlam` (R2 -> R3). This is a hard (discontinuous) step function, not a
smooth sigmoid -- fit via nested sampling specifically because a
discontinuous model is awkward for gradient-based least-squares but not a
problem at all for a sampler that only needs likelihood evaluations.

Custom priors for step-location parameters
---------------------------------------------------------------
double_step's `lam1` (the left step), poly_step's `step_loc`, and
poly_heaviside's `edge_loc` all default to Uniform over the fit's
wavelength range -- same parameter role across all three (`model.
vre_wavelength_param_index` points at it). `--step-loc-prior-mean`/
`--step-loc-prior-std` (optional NORMAL prior) and `--step-loc-min`/
`--step-loc-max` (optional HARD LIMITS) apply identically to whichever of
these the selected `--model` has, and can each be used independently or
together -- see `_step_loc_prior_ppf`'s docstring for the exact
combination logic (neither: unchanged Uniform default; only limits: a
narrower Uniform box; only the normal prior: truncated to the fit's
actual wavelength range since the sampler needs bounded support; both: a
normal prior truncated to the explicit limits). Hard limits are always
additionally clamped to the fit's actual wavelength range (--wav-min/
--wav-max), so the step location can never escape the grid regardless of
what was requested. Validated at model-construction time (e.g.
--step-loc-prior-mean without --step-loc-prior-std raises immediately),
before any data loading or fitting begins. Has no effect on `poly` (no
step-location parameter at all) -- printed as a note if set anyway.

Uncertainties, and why `spectra / noise` isn't used directly
----------------------------------------------------------------
`noise_{variant}` genuinely *is* the noise `snr_{variant}` was computed
from (`snr = nobj / noise`, in `compute_snr()`, proxima_phase_grid.py) --
but `nobj` and `noise` are both in PHOTON-COUNT/ELECTRON units, not the
flux-density units `spectra_{variant}` (and `perfect_reflector`) are
stored in. `ReflectObservation.nobj()` (reflect_corrections.py) converts a
flux density to a photon count via `slit_eff * total_eff * telescope_area *
wav / rpow * flux` -- a wavelength- and exposure-time-dependent factor, not
a fixed unit conversion. So `spectra_{variant} / noise_{variant}` mixes two
different unit systems and is meaningless (confirmed empirically: it does
not reproduce the stored `snr_{variant}`, off by ~7-8 orders of magnitude).

`spectra / snr`, by contrast, is *exactly* the noise expressed back in flux-
density units, not an approximation: since `snr = nobj/noise =
(flux*conversion)/noise`, rearranging gives `noise/conversion =
flux/snr` -- i.e. `flux/snr` **is** `noise` converted back to flux units,
algebraically, regardless of what `conversion` actually equals. That's the
`sigma_real` computed by the loaders below. Reflectance-quantity sigma is
that flux-unit sigma divided by `perfect_reflector` (mirroring how
`reflectance_{variant}` itself is `spectra_{variant} / perfect_reflector`).

Sigma modes (what actually goes into the likelihood)
--------------------------------------------------------------
`sigma_real` (above) is the pipeline's actual predicted noise for a single
10-hour observation -- but a fit driven by it can end up dominated by
"how much noise is there" rather than "what does the spectral shape look
like", and the real per-wavelength noise scaling (much higher in the blue,
where stellar throughput is low) can end up so large in places that
essentially no spectral feature is ever significant enough to move the fit.
`--sigma-mode` selects what sigma the likelihood actually uses:

  unweighted      sigma = std(data) everywhere, a SINGLE constant (not 1 --
                  see below). No noise model at all -- an ordinary equal-
                  weighted chi^2 minimization of raw residuals, driven
                  purely by spectral shape. This is the canonical FLAT-sigma
                  baseline -- see "Why constant-error was removed" below for
                  why there is only one such mode.
  constant-snr    sigma(wav) = |data(wav)| / --target-snr. A single, FIXED
                  RELATIVE uncertainty (sigma scales with the local data
                  value) at every wavelength.
  noise-model     sigma(wav) = sigma_real(wav) / sqrt(N). Keeps the real,
                  physically-motivated wavelength-dependent noise SHAPE
                  (e.g. thermal-background-dominated toward the red end, see
                  build_noise_context/compute_snr in proxima_phase_grid.py
                  -- ReflectObservation.bg_noise()'s `sigma_therm` term
                  grows like exp(-14388/(wav*T_bg)), a Planck-law thermal-
                  emission term, with the default T_bg=283 K representing
                  an uncooled/ambient-temperature telescope+instrument) but
                  scales the overall AMPLITUDE down as if N independent
                  10-hour observations were coadded -- the knob for "how
                  much integration time before this parameterization is
                  actually constrained by the data's real features". N
                  comes from one of two places (see `resolve_n_repeat`):
                    - `--n-repeat`: a FIXED N, used as-is.
                    - `--min-snr`/`--min-snr-wav` (defaults 5 and 0.7um,
                      used whenever --n-repeat is NOT given): auto-solves
                      for the SMALLEST integer N such that the native
                      (N=1) SNR AT --min-snr-wav (snapped to the nearest
                      grid pixel) reaches at least --min-snr. Anchored to
                      ONE representative wavelength, not the worst pixel
                      across the whole fit range -- an earlier version
                      used the range-wide worst pixel, but on the full
                      simulated band that pixel is the near-unobservable
                      deep-blue edge (native SNR~0.02, confirmed
                      directly), forcing N~40000 and over-constraining
                      every other wavelength; combine with --wav-min/
                      --wav-max if a hard SNR floor across a specific
                      sub-range (not a single point) is what's actually
                      wanted. N is resolved PER SPECTRUM (a noisier
                      geometry/phase needs more repeats for the same
                      floor), reported as `n_repeat_used`/
                      `native_snr_at_ref`/`achieved_snr_at_ref`/
                      `ref_wav_used` in the results table and plotted in
                      the (c) diagnostics panel. The real single-10hr-
                      observation noise (N=1, unscaled) is
                      `--n-repeat 1`, not the default.

Whichever mode picks a single constant (unweighted, and implicitly the
reference point of constant-snr) needs that constant scaled to the data's
own magnitude, not an arbitrary fixed number like 1 -- this was a real bug
in an earlier version of `unweighted` here: with a literal sigma=1 against
reflectance data of order 0.01-0.1, the log-likelihood gap between a
genuinely good fit and a deliberately bad, feature-blind one was only ~0.1
(confirmed directly), well BELOW dynesty's dlogz=0.5 stopping tolerance --
the sampler terminated (in ~0.1s) before it could ever tell a good fit
from a bad one, and the reported "best fit" was essentially a random draw
from the prior, not a real least-squares solution. Using sigma=std(data)
instead gives the IDENTICAL best-fit parameters (the argmin of chi^2
doesn't depend on the sigma scale for a spatially-constant sigma) while
giving the sampler enough dynamic range to actually find them (same check
with sigma=std(data): that gap was ~679, trivially resolvable).

There's no universally-correct value for --target-snr/--n-repeat -- see
`compare_sigma_modes()` (triggered by --compare-sigma-modes), which fits
one representative spectrum under all three modes side by side and
reports reduced-chi2/logZ for each, to see where a fit stops being
dominated by pure noise-avoidance (chi2 far below 1: the model is easily
satisfying error bars far looser than any real feature) and starts being
dominated by genuine model-vs-data mismatch (chi2 rising well above 1: a
hard 3-level step cannot reproduce whatever finer structure is actually
there) -- the useful regime is the transition between those two.

Why `constant-error` was removed
------------------------------------
An earlier version also had a `constant-error` mode (sigma = |data(ref_wav)|
/ ref_snr, a single flat value calibrated at a reference wavelength/SNR).
It used a spatially-flat sigma, exactly like `unweighted` -- and for a
Gaussian likelihood, dividing every residual by the SAME constant doesn't
change WHERE the sum of squared residuals is minimized, only how steeply
the likelihood falls off around that minimum. So its best-fit CURVE was
mathematically guaranteed to be identical to `unweighted`'s (confirmed
directly: max abs curve difference ~3e-4, i.e. sampler noise, on a
reflectance signal of order 0.01-0.1) -- only the posterior WIDTH (and
hence logZ, credible intervals, reduced_chi2) differed, driven entirely by
the arbitrary --ref-wav/--ref-snr choice. Keeping both added no real
information and, worse, meant model-comparison metrics (AIC/BIC/logZ, see
below) computed under `constant-error` were only ever a proxy for how
--ref-wav/--ref-snr happened to be chosen, not a property of the model --
a bad basis for comparing `--model` parameterizations against each other.
`unweighted` is kept as the sole flat-sigma baseline because it has no
free reference-point hyperparameter: its sigma is pinned to the data's own
std, so it is the same for every model/run without a choice to justify.
Per the actual request behind `unweighted` ("just minimize the raw
distance between data and model, no artificial error"), every fit result
also reports `rms_residual = sqrt(mean((data - model)^2))`, the plain RMS
of the residuals with NO sigma involved at all -- the sigma-independent
"how good is this fit" number, and (see model-comparison section below)
also a fair way to compare across `--model` parameterizations regardless
of `--sigma-mode`, since reduced_chi2's scale depends on whichever sigma
produced it.

Only ONE --sigma-mode is fit per --run-full-grid run
---------------------------------------------------------
A normal (`--run-full-grid`) run fits every loaded grid point under exactly
ONE `--sigma-mode` (default noise-model) -- that's the only mode that gets
the results table + diagnostic plots for that invocation. `--compare-
sigma-modes` DOES fit all three registered modes, but only on a SINGLE
representative spectrum (not the full grid), writing its own small
comparison plot/table -- it's a tuning tool, not a substitute for a real
run. To get full-grid results under a different mode, rerun with a
different `--sigma-mode` (each run writes its own `{tag}`-named table/
plots, tag encodes the mode, so they don't collide) -- `write_model_
comparison_summary`'s upsert-by-tag means `model_comparison_summary.csv`
accumulates one row per (model, sigma_mode) combination you've actually
run, so multiple sigma-mode runs ARE directly comparable there once run.

Restricting the fit to a wavelength sub-range
--------------------------------------------------
`--wav-min`/`--wav-max` (um) restrict every stage -- model fitting, prior
bounds (r_max is computed from only the kept wavelength range's data),
and (for noise-model) --min-snr-wav's nearest-pixel snap, which can only
match a pixel still inside the restricted range -- to a sub-range of
whatever the grid actually simulated. Applied once, right after loading,
so it's identical regardless of --source/--model. The output tag reflects
the restriction (e.g. `_wav0.7-1.5`) so a restricted run's outputs never
collide with a full-range run's.

Step-wavelength console output for step-shaped models
-----------------------------------------------------------
Each "fit complete" line printed during --run-full-grid also reports the
step feature's wavelength location(s) at that fit's median parameters
(`model.vre_wavelength_param_index` -- double_step's lam1 and lam1+dlam,
poly_step's step_loc, poly_heaviside's edge_loc), via
`_step_wavelengths_str` -- empty for models with no such parameter (plain
poly). Same mechanism `--compare-sigma-modes`'s per-mode print and
plot_example_fits/plot_vre_wavelength_vs_grid already use, so a future
step-shaped model gets this automatically just by registering
`vre_wavelength_param_index`, not by name-matching double_step/poly_step/
poly_heaviside specifically.

Model comparison metrics (AIC/BIC/logZ/PSIS-LOO/WAIC)
-----------------------------------------------------------
`reduced_chi2`/`rms_residual` say how well a model fits, but not whether
that's worth its complexity (a model with more free parameters can always
fit at least as well) -- these are for comparing `double_step` against
future `--model` parameterizations on the same data:

  logZ            Already computed by dynesty for free (`logz`/`logzerr`).
                  The natural nested-sampling model-comparison tool: the
                  Bayes factor exp(logZ_A - logZ_B) penalizes extra
                  complexity via the prior-volume integral (Occam's razor
                  built in) and, unlike AIC/BIC, doesn't rely on a Gaussian
                  approximation around a single best-fit point -- matters
                  here since this model has a genuine near-degenerate
                  posterior (dlam pushing lam2 near the wavelength grid
                  edge). Only a fair comparison between models using
                  comparable prior volumes (true today: shared r_min/r_max
                  and wavelength range).
  aic, bic        Always computed (essentially free): AIC = 2k - 2*logL_max,
                  BIC = k*ln(n) - 2*logL_max, using `results.logl.max()`
                  (dynesty's best-explored log-likelihood), k=model.ndim,
                  n=len(wav). Standard/familiar, and don't require a proper
                  evidence integral, so they're the metric that still works
                  if a future model isn't fit via nested sampling at all.
  --compute-loo   Off by default (costs one extra model evaluation per
                  posterior sample). Computes PSIS-LOO (`elpd_loo`, `se_loo`,
                  `p_loo`, via arviz -- current best-practice estimate of
                  out-of-sample predictive accuracy) and WAIC (`elpd_waic`,
                  `se_waic`, `p_waic`, a free by-product of the same
                  pointwise log-likelihood matrix, reported as a secondary
                  cross-check -- LOO is more robust than WAIC's Taylor-
                  series approximation on non-smooth posteriors like this
                  one). Also reports `max_pareto_k`/`n_bad_pareto_k`: a
                  per-wavelength-point diagnostic (Pareto k > 0.7 flags an
                  unreliable point) expected to cluster right at this
                  model's two step discontinuities / near-degenerate dlam
                  region -- i.e. it shows WHERE a parameterization breaks
                  down, not just whether it does overall.

Per-point metrics (`double_step_vre_fit_{tag}.csv`) aren't directly
comparable across a whole grid -- `write_model_comparison_summary`
aggregates a full-grid run into one row (logZ/elpd_loo summed across
points, since they're log-probabilities of independent observations;
AIC/BIC/rms_residual/reduced_chi2 reported as mean/median instead) and
upserts it (keyed by `tag`) into a single persistent
`model_comparison_summary.csv` in `out_dir`, shared across every
run/model/sigma-mode -- run this script once per `--model` choice and
compare rows in that one file directly.

ENVIRONMENT -- this script does NOT run in starry_dev25
---------------------------------------------------------
Neither dynesty nor pymultinest is installed in starry_dev25 (this repo's
usual environment) -- confirmed directly. Of the other conda environments
on this machine, only `pysme39` has both. Run this script with:

    /Users/andrew/opt/anaconda3/envs/pysme39/bin/python double_step_vre_fit.py [args]

This script also has NO dependency on the `starry` package itself -- it
only reads already-computed HDF5 grid output via h5py, so it deliberately
duplicates the small amount of HDF5-parsing logic already in
pca_reflectance_analysis.py/nmf_reflectance_analysis.py (`load_orbital_grid`
-style functions) rather than importing those modules: doing so would
trigger `import starry` via the `starry.extensions.reflect_dev_dir` package
path, which fails outside starry_dev25 (confirmed: `ModuleNotFoundError: No
module named 'starry.starry_version'` under pysme39, since that generated
submodule is only produced by starry_dev25's own build/install).

Sampler choice: dynesty, not pymultinest
-------------------------------------------
Both were benchmarked directly on a real simulated spectrum from this
pipeline (500 live points, dlogZ=0.5, the exact settings used here).
pymultinest failed reproducibly -- even run in complete isolation, nothing
else in the process -- with a Fortran-level runtime error (`File already
opened in another unit`, MultiNest v3.10's `nested.F90`) on this actual
5-parameter problem, despite working fine on a trivial 2D Gaussian toy
problem first. dynesty completed the same fit cleanily in 13.7s. Given that
unresolved reliability issue plus dynesty's practical advantages for a
loop over many hundreds of independent grid points -- pure Python/numpy,
no per-fit disk I/O (pymultinest writes files to disk under
`outputfiles_basename` for every single run), no compiled-library
environment fragility -- dynesty is used exclusively here.

dynesty configuration note: the default `bound="multi", sample="auto"`
setting was very slow and threw repeated "enlargement factor... very
large" warnings on this problem (the double-step model has a real
near-degenerate region -- when `dlam` pushes `lam2` close to the
wavelength grid's upper edge, `R3` becomes only weakly constrained by the
few, or zero, data points beyond it). Using `sample="rslice", bootstrap=0`
resolved this cleanly (same 13.7s benchmark) -- used throughout below.

Usage
-----
    # Safe default: fit ONE example spectrum, report timing, predict the
    # full-grid runtime -- does not commit to a long run.
    python double_step_vre_fit.py --source rotational --rotation-mode tidally_locked

    # Actually run the fit across every loaded grid point (can take a
    # while -- see the printed time estimate first).
    python double_step_vre_fit.py --source rotational --rotation-mode tidally_locked --run-full-grid

    # Parallelize across grid points (each fit is fully independent).
    python double_step_vre_fit.py --source rotational --run-full-grid --n-workers 6

    # Fit the kofman-surface spectra instead of the (default) hamster ones --
    # --data-dir alone does NOT select this; see load_rotational_grid's docstring.
    python double_step_vre_fit.py --source rotational --rotation-mode tidally_locked --surface-model kofman
"""

import argparse
import csv
import glob
import multiprocessing
import os
import sys
import time

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import truncnorm

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
ORBITAL_DATA_DIR = os.path.join(OUT_DIR, "proxima_phase_grid_output")
ROTATIONAL_DATA_DIR = os.path.join(OUT_DIR, "proxima_rotational_phase_grid_output")
VRE_FIT_OUT_DIR = os.path.join(OUT_DIR, "double_step_vre_fit_output")

N_LIVE_DEFAULT = 500
DLOGZ_DEFAULT = 0.5
SIGMA_FLOOR_REL = 1e-4  # sigma is clipped to at least this fraction of the data's own
                          # max magnitude, guarding against SNR~0 channels (or, in
                          # constant-snr/unweighted modes, an exact-zero data value)
                          # producing an (unphysically) infinitely-confident likelihood term
SNR_FLOOR = 1e-6  # guards spectra/snr against division by an exact-zero SNR channel
N_EXAMPLES_DEFAULT = 9

# proxima_rotational_phase_grid.py writes a separate file per surface model (see
# load_rotational_grid's docstring) -- --surface-model selects which one gets fit.
SURFACE_MODELS = ["hamster", "kofman"]
SURFACE_MODEL_DEFAULT = "hamster"

SIGMA_MODES = ["unweighted", "constant-snr", "noise-model"]
SIGMA_MODE_DEFAULT = "noise-model"
TARGET_SNR_DEFAULT = 30.0  # constant-snr mode: see module docstring -- no universally
                            # correct value, use --compare-sigma-modes to tune per grid
N_REPEAT_DEFAULT = None  # noise-model mode: None (the default) auto-solves for the
                           # smallest N via --min-snr (see resolve_n_repeat) -- pass an
                           # explicit --n-repeat to use a fixed N instead, which disables
                           # the auto min-SNR solve entirely.
MIN_SNR_DEFAULT = 5.0  # noise-model mode: only used when --n-repeat is not given -- the
                         # SNR required, after N-fold coaddition, AT --min-snr-wav (not
                         # across the whole range) -- see resolve_n_repeat.
MIN_SNR_WAV_DEFAULT = 0.7  # noise-model mode: the reference wavelength (um) --min-snr
                             # is enforced at -- matches this pipeline's scalar_wav
                             # convention elsewhere (e.g. the removed constant-error
                             # sigma-mode's own default reference wavelength).


# ---------------------------------------------------------------------------
# Model registry -- every fit/plot/table function below takes a `Model` rather than
# assuming double_step specifically, so additional parameterizations ("other
# parameterizations, to be defined" per this session's original design discussion) can
# be registered here without touching anything else. Six are registered:
#
#   double_step     The original hard 3-level, 2-break step (see module docstring).
#   poly            An Nth-order polynomial in normalized wavelength -- no feature at
#                    all, a pure smooth-continuum baseline for comparison.
#   poly_step       poly + a 2-parameter (location, size) hard step discontinuity on
#                    top of it -- a single feature, but still perfectly sharp.
#   poly_heaviside  poly + a 3-parameter (location, steepness, size) SMOOTH logistic
#                    step (Brandt 2014's form: b / (1 + exp(smooth*(edge_loc-wav)))) --
#                    the only one of the four whose feature isn't a hard discontinuity,
#                    letting the sampler itself infer how sharp/gradual the transition
#                    actually is via the `smooth` parameter instead of assuming either
#                    extreme.
#   poly_step_w_gaussians       poly_step + two Gaussian absorption dips at FIXED
#                    centers DIP_CENTERS (1.45um, 1.94um, water-band-like locations) --
#                    only each dip's depth (non-negative -- always subtracted, never a
#                    bump) and width are free parameters. See _gaussian_dips/_dip_prior.
#   poly_heaviside_w_gaussians  poly_heaviside + the same two fixed-center Gaussian dips.
#
# poly/poly_step/poly_heaviside (and their _w_gaussians variants) all share an
# Nth-order polynomial baseline (`--poly-order`, default POLY_ORDER_DEFAULT) fit in
# NORMALIZED wavelength x = (wav - wav.min()) / (wav.max() - wav.min()) in [0, 1] --
# not raw wav in um -- so coefficients stay
# well-scaled regardless of order (raw wav**order would blow up/underflow for high
# order against a sub-3-um-scale wavelength grid) and are directly comparable to
# double_step's R-level scale via the shared r_min/r_max prior bounds. Coefficient c0
# is literally the model's value at wav=wav.min() (x=0), so it plays the same role/
# scale as double_step's R1 and gets the same Uniform(r_min, r_max) prior; higher-order
# coefficients (and the step-size/`b` terms below) are signed slope/curvature/step
# contributions on top of that baseline, so they get Uniform(-span, span), span =
# r_max - r_min -- see `_poly_coeff_prior` (shared by all five, not reimplemented per
# model). Comparing these against double_step (or each other) via AIC/BIC/logZ/
# --compute-loo's LOO/WAIC (see "Model comparison metrics" above) is the actual point
# of registering them -- run this script once per --model choice against the same
# --sigma-mode/grid and read model_comparison_summary.csv.
# ---------------------------------------------------------------------------
class Model:
    def __init__(self, name, param_names, model_fn, prior_transform_fn,
                   vre_wavelength_param_index=None):
        self.name = name
        self.param_names = param_names
        self.model_fn = model_fn  # (theta, wav) -> model spectrum
        self.prior_transform_fn = prior_transform_fn  # (wav_min, wav_max, r_min, r_max) -> u -> theta
        self.ndim = len(param_names)
        # Index into param_names of this model's "feature wavelength" (double_step's
        # lam1, poly_step's step_loc, poly_heaviside's edge_loc) -- None for models with
        # no such parameter (plain poly). Plotted by plot_vre_wavelength_vs_grid and
        # plot_example_fits; an instance attribute (not a separate name-keyed dict)
        # specifically so order-parametrized models (whose `name` varies, e.g.
        # "poly3_step" vs "poly5_step") don't need one dict entry per order.
        self.vre_wavelength_param_index = vre_wavelength_param_index


def _double_step_model_fn(theta, wav):
    R1, R2, R3, lam1, dlam = theta
    lam2 = lam1 + dlam
    return np.where(wav < lam1, R1, np.where(wav < lam2, R2, R3))


def _validate_step_loc_prior(step_loc_prior_mean, step_loc_prior_std, step_loc_min,
                                step_loc_max):
    """Shared validation for --step-loc-prior-mean/--step-loc-prior-std/--step-loc-min/
    --step-loc-max, called at model-construction time (before any data loading or
    fitting) by every model with a step-location parameter (double_step, poly_step,
    poly_heaviside), so a bad combination fails immediately rather than partway
    through a long grid run."""
    if (step_loc_prior_mean is None) != (step_loc_prior_std is None):
        raise ValueError(
            "--step-loc-prior-mean and --step-loc-prior-std must both be given "
            "together, or neither (got only one)."
        )
    if step_loc_min is not None and step_loc_max is not None and step_loc_min >= step_loc_max:
        raise ValueError(
            f"--step-loc-min ({step_loc_min}) must be less than --step-loc-max "
            f"({step_loc_max})."
        )


def _step_loc_prior_ppf(wav_min, wav_max, step_loc_prior_mean, step_loc_prior_std,
                           step_loc_min, step_loc_max):
    """
    Returns u -> step_loc for a model's step/feature-location parameter (double_step's
    lam1, poly_step's step_loc, poly_heaviside's edge_loc -- whichever `model.
    vre_wavelength_param_index` points at), implementing whichever combination of an
    optional NORMAL prior (--step-loc-prior-mean/--step-loc-prior-std) and optional
    HARD LIMITS (--step-loc-min/--step-loc-max) was requested -- both are optional and
    independent of each other:

      neither given     step_loc ~ Uniform(wav_min, wav_max) -- unchanged default.
      only hard limits  step_loc ~ Uniform(step_loc_min, step_loc_max) -- a box
                        narrower than the full fit range, still flat within it.
      only normal prior step_loc ~ Normal(mean, std), truncated to [wav_min, wav_max]
                        -- the sampler needs bounded support and step_loc must
                        physically stay on the actual wavelength grid, so it's
                        truncated there even with no explicit hard limits requested.
      both given        step_loc ~ Normal(mean, std), truncated to [step_loc_min,
                        step_loc_max].

    Hard limits (explicit or the implicit [wav_min, wav_max] fallback) are always
    additionally clamped to the fit's ACTUAL [wav_min, wav_max] (which can be narrower
    than the simulated grid via --wav-min/--wav-max), so step_loc can never escape the
    wavelength grid regardless of what --step-loc-min/--step-loc-max requested.
    """
    lo = max(step_loc_min, wav_min) if step_loc_min is not None else wav_min
    hi = min(step_loc_max, wav_max) if step_loc_max is not None else wav_max
    if lo >= hi:
        raise ValueError(
            f"step_loc's effective bounds [{lo:g}, {hi:g}] (--step-loc-min/--step-loc-max "
            f"clamped to the fit's actual wavelength range [{wav_min:g}, {wav_max:g}]) "
            f"are invalid or empty."
        )
    if step_loc_prior_mean is not None:
        a = (lo - step_loc_prior_mean) / step_loc_prior_std
        b = (hi - step_loc_prior_mean) / step_loc_prior_std
        def ppf(u):
            return float(
                truncnorm.ppf(u, a, b, loc=step_loc_prior_mean, scale=step_loc_prior_std)
            )
        return ppf

    def ppf(u):
        return lo + u * (hi - lo)
    return ppf


def _make_double_step_prior_transform_fn(step_loc_prior_mean=None, step_loc_prior_std=None,
                                            step_loc_min=None, step_loc_max=None):
    """
    R1, R2, R3 ~ Uniform(r_min, r_max) independently (per the user's
    "three reflectance values, all independent variables in the fit").
    lam1's prior is built by `_step_loc_prior_ppf` (see its docstring for the
    --step-loc-prior-mean/--step-loc-prior-std/--step-loc-min/--step-loc-max
    combinations). dlam ~ Uniform(0, wav_max - lam1) -- a prior transform
    conditional on the already-drawn lam1, guaranteeing lam2 = lam1 + dlam
    never exceeds the wavelength grid (still holds under every lam1 prior
    above, since lam1's support is always clamped to <= wav_max).
    """
    def prior_transform_fn(wav_min, wav_max, r_min, r_max):
        lam1_ppf = _step_loc_prior_ppf(wav_min, wav_max, step_loc_prior_mean,
                                          step_loc_prior_std, step_loc_min, step_loc_max)

        def prior_transform(u):
            R1 = r_min + u[0] * (r_max - r_min)
            R2 = r_min + u[1] * (r_max - r_min)
            R3 = r_min + u[2] * (r_max - r_min)
            lam1 = lam1_ppf(u[3])
            dlam = u[4] * (wav_max - lam1)
            return np.array([R1, R2, R3, lam1, dlam])
        return prior_transform
    return prior_transform_fn


POLY_ORDER_DEFAULT = 3  # --poly-order: only used by poly/poly_step/poly_heaviside
SMOOTH_MIN_DEFAULT = 1.0  # poly_heaviside `smooth` prior lower bound (1/um) -- a very
                            # gradual logistic, e-folding width ~1um, spanning most of
                            # a typical ~0.4-2.5um grid
SMOOTH_MAX_DEFAULT = 500.0  # poly_heaviside `smooth` prior upper bound (1/um) -- a very
                              # sharp logistic, e-folding width ~2nm, effectively a hard
                              # step at this pipeline's wavelength resolution. Fixed
                              # constants, not CLI flags, like double_step's r_min/r_max
                              # -- edit here to widen/narrow if a fit runs into either
                              # edge of this range.


def _poly_baseline(coeffs, wav):
    """sum_i coeffs[i] * x**i, x = (wav - wav.min())/(wav.max() - wav.min()) in [0, 1]
    -- shared by all three poly-based models' model_fn (see registry comment above)."""
    x = (wav - wav.min()) / (wav.max() - wav.min())
    return np.polyval(np.asarray(coeffs)[::-1], x)


def _poly_coeff_prior(u_poly, r_min, r_max):
    """c0 ~ Uniform(r_min, r_max) (the model's value at wav.min(), same role as
    double_step's R1); c1..cN ~ Uniform(-span, span), span = r_max - r_min (signed
    slope/curvature terms) -- shared by all three poly-based models' prior_transform_fn."""
    span = r_max - r_min
    theta = np.empty(len(u_poly))
    theta[0] = r_min + u_poly[0] * span
    theta[1:] = -span + u_poly[1:] * (2.0 * span)
    return theta


# Fixed (not free-parameter) centers for the two Gaussian absorption dips added by
# poly_step_w_gaussians/poly_heaviside_w_gaussians -- 1.45um and 1.94um, water-band-like
# absorption feature locations. Only each dip's depth and width are fit; edit here (not
# via CLI) to change a center, matching SMOOTH_MIN_DEFAULT/SMOOTH_MAX_DEFAULT's pattern
# of fixed, in-code model-shape constants.
DIP_CENTERS = (1.45, 1.94)
DIP_WIDTH_MIN_DEFAULT = 0.01  # um -- dip width prior lower bound, a narrow absorption line
DIP_WIDTH_MAX_DEFAULT = 0.15  # um -- dip width prior upper bound, a broad absorption band


def _gaussian_dips(wav, dip_params):
    """
    sum over DIP_CENTERS of -depth * exp(-0.5*((wav-center)/width)**2), given
    `dip_params` = [depth1, width1, depth2, width2] (in DIP_CENTERS order). Depth is
    ALWAYS SUBTRACTED (not signed) -- see `_dip_prior`'s non-negative depth prior -- so
    this is always a genuine dip (reflectance decrement), never a bump, matching the
    request for absorption-like features layered on top of a poly_step/poly_heaviside
    baseline. Shared by poly_step_w_gaussians/poly_heaviside_w_gaussians's model_fn."""
    total = np.zeros_like(wav, dtype=float)
    for i, center in enumerate(DIP_CENTERS):
        depth, width = dip_params[2 * i], dip_params[2 * i + 1]
        total = total - depth * np.exp(-0.5 * ((wav - center) / width) ** 2)
    return total


def _dip_prior(u_dip, r_min, r_max):
    """For each of the two fixed-center dips (DIP_CENTERS order): depth ~ Uniform(0,
    span), span = r_max - r_min -- NON-NEGATIVE (see _gaussian_dips: always subtracted,
    so this alone makes it a dip, not a signed bump/dip choice); width ~
    Uniform(DIP_WIDTH_MIN_DEFAULT, DIP_WIDTH_MAX_DEFAULT) um. Shared by poly_step_w_
    gaussians/poly_heaviside_w_gaussians's prior_transform_fn."""
    span = r_max - r_min
    theta = np.empty(4)
    theta[0] = u_dip[0] * span  # dip1 depth
    theta[1] = DIP_WIDTH_MIN_DEFAULT + u_dip[1] * (DIP_WIDTH_MAX_DEFAULT - DIP_WIDTH_MIN_DEFAULT)
    theta[2] = u_dip[2] * span  # dip2 depth
    theta[3] = DIP_WIDTH_MIN_DEFAULT + u_dip[3] * (DIP_WIDTH_MAX_DEFAULT - DIP_WIDTH_MIN_DEFAULT)
    return theta


def _make_poly_model(poly_order=POLY_ORDER_DEFAULT, step_loc_prior_mean=None,
                        step_loc_prior_std=None, step_loc_min=None, step_loc_max=None):
    """Nth-order polynomial, no feature -- a pure smooth-continuum baseline to compare
    double_step/poly_step/poly_heaviside against (does the data actually need a
    feature at all, beyond whatever curvature a plain polynomial already captures?).
    step_loc_prior_*/step_loc_min/step_loc_max have no step-location parameter to apply
    to and are accepted-but-ignored here purely for MODEL_REGISTRY's uniform factory
    calling convention."""
    order = poly_order
    param_names = [f"c{i}" for i in range(order + 1)]

    def model_fn(theta, wav):
        return _poly_baseline(theta, wav)

    def prior_transform_fn(wav_min, wav_max, r_min, r_max):
        def prior_transform(u):
            return _poly_coeff_prior(u, r_min, r_max)
        return prior_transform

    return Model(f"poly{order}", param_names, model_fn, prior_transform_fn)


def _make_poly_step_model(poly_order=POLY_ORDER_DEFAULT, step_loc_prior_mean=None,
                             step_loc_prior_std=None, step_loc_min=None, step_loc_max=None):
    """poly + a 2-parameter (step_loc, step_size) hard step: reflectance = poly(x) +
    step_size * (wav >= step_loc) -- a single sharp feature on a smooth continuum,
    simpler than double_step's full 3-level/2-break shape. step_loc_prior_mean/
    step_loc_prior_std/step_loc_min/step_loc_max customize step_loc's prior -- see
    _step_loc_prior_ppf's docstring for the four mean/std/limits combinations."""
    _validate_step_loc_prior(step_loc_prior_mean, step_loc_prior_std, step_loc_min, step_loc_max)
    order = poly_order
    param_names = [f"c{i}" for i in range(order + 1)] + ["step_loc", "step_size"]

    def model_fn(theta, wav):
        coeffs, step_loc, step_size = theta[:order + 1], theta[order + 1], theta[order + 2]
        return _poly_baseline(coeffs, wav) + step_size * (wav >= step_loc)

    def prior_transform_fn(wav_min, wav_max, r_min, r_max):
        span = r_max - r_min
        step_loc_ppf = _step_loc_prior_ppf(wav_min, wav_max, step_loc_prior_mean,
                                              step_loc_prior_std, step_loc_min, step_loc_max)
        def prior_transform(u):
            theta = np.empty(order + 3)
            theta[:order + 1] = _poly_coeff_prior(u[:order + 1], r_min, r_max)
            theta[order + 1] = step_loc_ppf(u[order + 1])  # step_loc
            theta[order + 2] = -span + u[order + 2] * (2.0 * span)  # step_size, signed
            return theta
        return prior_transform

    return Model(f"poly{order}_step", param_names, model_fn, prior_transform_fn,
                   vre_wavelength_param_index=order + 1)


def _make_poly_step_w_gaussians_model(poly_order=POLY_ORDER_DEFAULT, step_loc_prior_mean=None,
                                         step_loc_prior_std=None, step_loc_min=None,
                                         step_loc_max=None):
    """poly_step (see its docstring) + two fixed-center Gaussian absorption dips at
    DIP_CENTERS (1.45um, 1.94um -- not free parameters; only each dip's depth and
    width are fit) -- see _gaussian_dips/_dip_prior's docstrings. step_loc_prior_*/
    step_loc_min/step_loc_max still customize step_loc's prior exactly as in poly_step."""
    _validate_step_loc_prior(step_loc_prior_mean, step_loc_prior_std, step_loc_min, step_loc_max)
    order = poly_order
    param_names = ([f"c{i}" for i in range(order + 1)] + ["step_loc", "step_size"]
                     + ["dip1_depth", "dip1_width", "dip2_depth", "dip2_width"])

    def model_fn(theta, wav):
        coeffs, step_loc, step_size = theta[:order + 1], theta[order + 1], theta[order + 2]
        baseline = _poly_baseline(coeffs, wav) + step_size * (wav >= step_loc)
        return baseline + _gaussian_dips(wav, theta[order + 3:order + 7])

    def prior_transform_fn(wav_min, wav_max, r_min, r_max):
        span = r_max - r_min
        step_loc_ppf = _step_loc_prior_ppf(wav_min, wav_max, step_loc_prior_mean,
                                              step_loc_prior_std, step_loc_min, step_loc_max)
        def prior_transform(u):
            theta = np.empty(order + 7)
            theta[:order + 1] = _poly_coeff_prior(u[:order + 1], r_min, r_max)
            theta[order + 1] = step_loc_ppf(u[order + 1])  # step_loc
            theta[order + 2] = -span + u[order + 2] * (2.0 * span)  # step_size, signed
            theta[order + 3:order + 7] = _dip_prior(u[order + 3:order + 7], r_min, r_max)
            return theta
        return prior_transform

    return Model(f"poly{order}_step_w_gaussians", param_names, model_fn, prior_transform_fn,
                   vre_wavelength_param_index=order + 1)


def _make_poly_heaviside_model(poly_order=POLY_ORDER_DEFAULT, step_loc_prior_mean=None,
                                  step_loc_prior_std=None, step_loc_min=None, step_loc_max=None):
    """poly + a 3-parameter SMOOTH logistic step (Brandt 2014): reflectance = poly(x) +
    b / (1 + exp(smooth * (edge_loc - wav))) -- the only registered model whose feature
    isn't a hard discontinuity; `smooth` lets the sampler infer the transition's actual
    sharpness (bounded [SMOOTH_MIN_DEFAULT, SMOOTH_MAX_DEFAULT]) instead of assuming a
    perfectly sharp (poly_step, double_step) or perfectly absent (poly) edge.
    step_loc_prior_mean/step_loc_prior_std/step_loc_min/step_loc_max customize
    edge_loc's prior -- see _step_loc_prior_ppf's docstring for the four mean/std/
    limits combinations."""
    _validate_step_loc_prior(step_loc_prior_mean, step_loc_prior_std, step_loc_min, step_loc_max)
    order = poly_order
    param_names = [f"c{i}" for i in range(order + 1)] + ["edge_loc", "smooth", "b"]

    def model_fn(theta, wav):
        coeffs = theta[:order + 1]
        edge_loc, smooth, b = theta[order + 1], theta[order + 2], theta[order + 3]
        # exp's argument legitimately reaches ~1000 at SMOOTH_MAX_DEFAULT*wav_span --
        # np.exp correctly returns inf there (b/(1+inf) -> 0, the correct far-side
        # limit), but raises a RuntimeWarning every call. The clip below covers the
        # clean prior-transform path; np.errstate is the unconditional backstop for
        # dynesty's own internal (batched/vectorized) evaluation paths, where the
        # argument's exact provenance isn't in this function's control -- either way
        # the numerical result at the clipped/overflowed limit is already exact.
        with np.errstate(over="ignore"):
            exponent = np.clip(smooth * (edge_loc - wav), -700.0, 700.0)
            heaviside = b / (1.0 + np.exp(exponent))
        return _poly_baseline(coeffs, wav) + heaviside

    def prior_transform_fn(wav_min, wav_max, r_min, r_max):
        span = r_max - r_min
        edge_loc_ppf = _step_loc_prior_ppf(wav_min, wav_max, step_loc_prior_mean,
                                              step_loc_prior_std, step_loc_min, step_loc_max)
        def prior_transform(u):
            theta = np.empty(order + 4)
            theta[:order + 1] = _poly_coeff_prior(u[:order + 1], r_min, r_max)
            theta[order + 1] = edge_loc_ppf(u[order + 1])  # edge_loc
            theta[order + 2] = SMOOTH_MIN_DEFAULT + u[order + 2] * (
                SMOOTH_MAX_DEFAULT - SMOOTH_MIN_DEFAULT
            )  # smooth
            theta[order + 3] = -span + u[order + 3] * (2.0 * span)  # b, signed
            return theta
        return prior_transform

    return Model(f"poly{order}_heaviside", param_names, model_fn, prior_transform_fn,
                   vre_wavelength_param_index=order + 1)


def _make_poly_heaviside_w_gaussians_model(poly_order=POLY_ORDER_DEFAULT,
                                              step_loc_prior_mean=None, step_loc_prior_std=None,
                                              step_loc_min=None, step_loc_max=None):
    """poly_heaviside (see its docstring) + two fixed-center Gaussian absorption dips
    at DIP_CENTERS (1.45um, 1.94um -- not free parameters; only each dip's depth and
    width are fit) -- see _gaussian_dips/_dip_prior's docstrings. step_loc_prior_*/
    step_loc_min/step_loc_max still customize edge_loc's prior exactly as in
    poly_heaviside."""
    _validate_step_loc_prior(step_loc_prior_mean, step_loc_prior_std, step_loc_min, step_loc_max)
    order = poly_order
    param_names = ([f"c{i}" for i in range(order + 1)] + ["edge_loc", "smooth", "b"]
                     + ["dip1_depth", "dip1_width", "dip2_depth", "dip2_width"])

    def model_fn(theta, wav):
        coeffs = theta[:order + 1]
        edge_loc, smooth, b = theta[order + 1], theta[order + 2], theta[order + 3]
        with np.errstate(over="ignore"):
            exponent = np.clip(smooth * (edge_loc - wav), -700.0, 700.0)
            heaviside = b / (1.0 + np.exp(exponent))
        baseline = _poly_baseline(coeffs, wav) + heaviside
        return baseline + _gaussian_dips(wav, theta[order + 4:order + 8])

    def prior_transform_fn(wav_min, wav_max, r_min, r_max):
        span = r_max - r_min
        edge_loc_ppf = _step_loc_prior_ppf(wav_min, wav_max, step_loc_prior_mean,
                                              step_loc_prior_std, step_loc_min, step_loc_max)
        def prior_transform(u):
            theta = np.empty(order + 8)
            theta[:order + 1] = _poly_coeff_prior(u[:order + 1], r_min, r_max)
            theta[order + 1] = edge_loc_ppf(u[order + 1])  # edge_loc
            theta[order + 2] = SMOOTH_MIN_DEFAULT + u[order + 2] * (
                SMOOTH_MAX_DEFAULT - SMOOTH_MIN_DEFAULT
            )  # smooth
            theta[order + 3] = -span + u[order + 3] * (2.0 * span)  # b, signed
            theta[order + 4:order + 8] = _dip_prior(u[order + 4:order + 8], r_min, r_max)
            return theta
        return prior_transform

    return Model(f"poly{order}_heaviside_w_gaussians", param_names, model_fn, prior_transform_fn,
                   vre_wavelength_param_index=order + 1)


def _make_double_step_model(poly_order=POLY_ORDER_DEFAULT, step_loc_prior_mean=None,
                               step_loc_prior_std=None, step_loc_min=None, step_loc_max=None):
    """double_step ignores poly_order (its shape is fixed at 5 parameters) -- accepted
    only for MODEL_REGISTRY's uniform factory calling convention across all models.
    step_loc_prior_mean/step_loc_prior_std/step_loc_min/step_loc_max customize the left
    step's (lam1) prior -- see _step_loc_prior_ppf's docstring for the four mean/std/
    limits combinations."""
    _validate_step_loc_prior(step_loc_prior_mean, step_loc_prior_std, step_loc_min, step_loc_max)
    prior_transform_fn = _make_double_step_prior_transform_fn(
        step_loc_prior_mean=step_loc_prior_mean, step_loc_prior_std=step_loc_prior_std,
        step_loc_min=step_loc_min, step_loc_max=step_loc_max,
    )
    return Model(
        "double_step", ["R1", "R2", "R3", "lam1", "dlam"],
        _double_step_model_fn, prior_transform_fn, vre_wavelength_param_index=3,
    )


MODEL_REGISTRY = {
    # Every entry is a factory with the SAME keyword signature (poly_order,
    # step_loc_prior_mean, step_loc_prior_std, step_loc_min, step_loc_max), each
    # accepting-but-ignoring whichever of those don't apply to it (poly_order for
    # double_step; the step_loc_* knobs for poly, which has no step-location parameter
    # at all), so main() has one uniform call path regardless of which model-specific
    # knobs actually affect a given model's shape.
    "double_step": _make_double_step_model,
    "poly": _make_poly_model,
    "poly_step": _make_poly_step_model,
    "poly_heaviside": _make_poly_heaviside_model,
    "poly_step_w_gaussians": _make_poly_step_w_gaussians_model,
    "poly_heaviside_w_gaussians": _make_poly_heaviside_w_gaussians_model,
}
MODEL_DEFAULT = "double_step"


# ---------------------------------------------------------------------------
# Self-contained data loading (no `starry` import -- see module docstring)
# ---------------------------------------------------------------------------
def load_rotational_grid(rotation_mode, variant="glint_on", quantity="reflectance",
                            data_dir=ROTATIONAL_DATA_DIR, surface_model=SURFACE_MODEL_DEFAULT):
    """
    Load every proxima_rot_grid_{file_tag}_obl*.h5 file in `data_dir` for the
    requested `surface_model`, pooling all (obliquity, inclination,
    theta_rot0) grid points into parallel (n_points, nwav) `data`/
    `sigma_real` arrays plus per-point metadata.

    `file_tag` mirrors proxima_rotational_phase_grid.py's own naming exactly
    (`file_tag = rotation_mode if surface_model == "hamster" else
    f"{rotation_mode}_{surface_model}"`) -- e.g. a kofman run of
    tidally_locked writes proxima_rot_grid_tidally_locked_kofman_obl*.h5,
    NOT proxima_rot_grid_tidally_locked_obl*_kofman.h5, so the naive glob
    `proxima_rot_grid_{rotation_mode}_obl*.h5` used before this fix would
    have silently matched ONLY the hamster files and never even seen the
    kofman ones sitting right next to them in the same directory (confirmed
    directly: both a hamster and a kofman tidally_locked run for the same
    obliquities exist in this pipeline's real output, and only 3 of the 9
    tidally_locked files matched the old pattern) -- with no error and no
    indication anything was excluded, exactly the "unclear which spectra
    get used" ambiguity this fixes. Each loaded file's own `surface_model`
    HDF5 attribute (written by proxima_rotational_phase_grid.py, ground
    truth independent of the filename) is also checked against the
    requested `surface_model`, so a manually-renamed or mistagged file
    raises instead of silently mixing surface models into one fit.

    `sigma_real` is the pipeline's actual predicted noise for a single
    10-hour observation, derived from `snr_{variant}` (see module docstring
    for why not `noise_{variant}` directly), converted to the same
    quantity (reflectance or flux) as `data`. Only the `noise-model`
    `--sigma-mode` actually uses it (see `compute_effective_sigma`) -- the
    other modes ignore it entirely.
    """
    file_tag = rotation_mode if surface_model == "hamster" else f"{rotation_mode}_{surface_model}"
    paths = sorted(glob.glob(os.path.join(data_dir, f"proxima_rot_grid_{file_tag}_obl*.h5")))
    if not paths:
        raise FileNotFoundError(
            f"No proxima_rot_grid_{file_tag}_obl*.h5 files found in {data_dir} "
            f"(rotation_mode={rotation_mode!r}, surface_model={surface_model!r})"
        )

    all_data, all_sigma, all_inc, all_obl, all_theta = [], [], [], [], []
    wav = None
    for path in paths:
        with h5py.File(path, "r") as f:
            file_surface_model = f.attrs.get("surface_model")
            if file_surface_model is not None and file_surface_model != surface_model:
                raise ValueError(
                    f"{path} is tagged surface_model={file_surface_model!r} in its own HDF5 "
                    f"attrs, but surface_model={surface_model!r} was requested -- filename "
                    f"and file contents disagree, refusing to pool it in."
                )
            if wav is None:
                wav = f["wav_um"][:]
            elif not np.allclose(wav, f["wav_um"][:]):
                raise ValueError(f"{path} has a different wavelength grid -- can't pool.")
            obl = float(f.attrs["obliquity_deg"])
            inclination_deg = f["inclination_deg"][:]
            theta_rot0_deg = f["theta_rot0_deg"][:]

            spectra = f[f"spectra_{variant}/full"][:]  # (n_inc, n_phases, nwav)
            snr = f[f"snr_{variant}"][:]  # (n_inc, n_phases, nwav)
            perfect = f["perfect_reflector_full"][:]  # (n_inc, nwav)
            sigma_flux = np.abs(spectra) / np.clip(snr, SNR_FLOOR, None)

            if quantity == "reflectance":
                data = spectra / perfect[:, None, :]
                sigma_real = sigma_flux / perfect[:, None, :]
            else:
                data = spectra
                sigma_real = sigma_flux

            n_inc, n_phases, nwav = data.shape
            all_data.append(data.reshape(n_inc * n_phases, nwav))
            all_sigma.append(sigma_real.reshape(n_inc * n_phases, nwav))
            all_inc.append(np.repeat(inclination_deg, n_phases))
            all_obl.append(np.full(n_inc * n_phases, obl))
            all_theta.append(np.tile(theta_rot0_deg, n_inc))
        print(f"  loaded {path} (obliquity={obl} deg, surface_model={surface_model})", flush=True)

    return dict(
        wav=wav,
        data=np.concatenate(all_data, axis=0),
        sigma_real=np.concatenate(all_sigma, axis=0),
        inclination_deg=np.concatenate(all_inc),
        obliquity_deg=np.concatenate(all_obl),
        phase_label=np.concatenate(all_theta),
        phase_axis_name="theta_rot0_deg",
    )


def load_orbital_grid(variant="glint_on", quantity="reflectance", data_dir=ORBITAL_DATA_DIR,
                        texp_hr=10.0):
    """
    Load every proxima_grid_obl*.h5 file in `data_dir`, pooling all
    (obliquity, inclination, theta_orb) grid points.

    Unlike the raw `spectra_{variant}`/`perfect_reflector` pair (what
    pca_reflectance_analysis.py's loader uses), noise/SNR are only computed
    for the *exposure-time-smeared* quantities in this grid
    (`exposure_smeared_{variant}/...`, at a handful of fixed `TEXP_MULTIPLES`
    -- see proxima_phase_grid.py), not at the raw native theta_orb cadence.
    Mixing raw (finer-cadence, noisier) spectra with coadded-quality sigma
    would understate the true uncertainty substantially, so this loader
    fits the exposure-smeared `full_window` spectra themselves (at the
    `TEXP_MULTIPLES` entry closest to `texp_hr`, default 10 hr -- matching
    the rotational grid's fixed 10-hour co-add exactly, since 40*15min=600min
    is one of the available multiples) together with the *matching* smeared
    SNR, rather than the raw grid. The reflectance-quantity denominator
    still uses the raw (un-smeared) `perfect_reflector`: there's no smeared
    version of that dataset, but the idealized reference signal varies
    smoothly across nearby theta_orb points, so this is a reasonable
    approximation at realistic exposure-window widths.
    """
    paths = sorted(glob.glob(os.path.join(data_dir, "proxima_grid_obl*.h5")))
    if not paths:
        raise FileNotFoundError(f"No proxima_grid_obl*.h5 files found in {data_dir}")

    all_data, all_sigma, all_inc, all_obl, all_theta = [], [], [], [], []
    wav = None
    it = None
    for path in paths:
        with h5py.File(path, "r") as f:
            if wav is None:
                wav = f["wav_um"][:]
                t_exp_min = f["exposure_smeared/t_exp_min"][:]
                it = int(np.argmin(np.abs(t_exp_min - texp_hr * 60.0)))
                actual_texp_hr = float(t_exp_min[it] / 60.0)
                print(f"  using exposure_smeared texp={actual_texp_hr:.2f} hr "
                      f"(closest available to requested {texp_hr:.2f} hr)", flush=True)
            elif not np.allclose(wav, f["wav_um"][:]):
                raise ValueError(f"{path} has a different wavelength grid -- can't pool.")
            obl = float(f.attrs["obliquity_deg"])
            inclination_deg = f["inclination_deg"][:]
            theta_orb_deg = f["theta_orb_deg"][:]

            grp = f"exposure_smeared_{variant}"
            spectra = f[f"{grp}/full_window"][:, :, it, :]  # (n_inc, n_theta, nwav)
            snr = f[f"{grp}/snr"][:, :, it, :]
            perfect = f["perfect_reflector"][:]  # (n_inc, n_theta, nwav)
            sigma_flux = np.abs(spectra) / np.clip(snr, SNR_FLOOR, None)

            if quantity == "reflectance":
                data = spectra / perfect
                sigma_real = sigma_flux / perfect
            else:
                data = spectra
                sigma_real = sigma_flux

            n_inc, n_theta, nwav = data.shape
            all_data.append(data.reshape(n_inc * n_theta, nwav))
            all_sigma.append(sigma_real.reshape(n_inc * n_theta, nwav))
            all_inc.append(np.repeat(inclination_deg, n_theta))
            all_obl.append(np.full(n_inc * n_theta, obl))
            all_theta.append(np.tile(theta_orb_deg, n_inc))
        print(f"  loaded {path} (obliquity={obl} deg)", flush=True)

    return dict(
        wav=wav,
        data=np.concatenate(all_data, axis=0),
        sigma_real=np.concatenate(all_sigma, axis=0),
        inclination_deg=np.concatenate(all_inc),
        obliquity_deg=np.concatenate(all_obl),
        phase_label=np.concatenate(all_theta),
        phase_axis_name="theta_orb_deg",
    )


# ---------------------------------------------------------------------------
# Likelihood, and the three --sigma-mode choices
# ---------------------------------------------------------------------------
def resolve_n_repeat(wav, data_row, sigma_real_row, n_repeat, min_snr, min_snr_wav):
    """
    Resolves `noise-model`'s N (sigma = sigma_real/sqrt(N), as if N independent 10-hour
    observations were coadded). If `n_repeat` is given explicitly (not None), it's used
    as-is -- this function still computes the native/achieved SNR at `min_snr_wav` for
    reporting. If `n_repeat` is None, auto-solves for the SMALLEST integer N such that
    the native (N=1, real single-observation) SNR AT THE SINGLE WAVELENGTH `min_snr_wav`
    (um; snapped to the nearest actual grid pixel in `wav`) reaches at least `min_snr`:

        native_snr_at_ref = |data(ref)| / sigma_real(ref)     (N=1 SNR at min_snr_wav)
        want: native_snr_at_ref * sqrt(N) >= min_snr
        =>    N = ceil((min_snr / native_snr_at_ref) ** 2)

    This anchors N to ONE representative wavelength rather than the worst pixel in the
    whole fit range -- an earlier version used the range-wide worst pixel, but on the
    full simulated band that pixel is the near-unobservable deep-blue edge (native
    SNR~0.02, confirmed directly against real data), forcing N~40000 and over-
    constraining every other wavelength. Anchoring at a sensible reference wavelength
    (default 0.7um) avoids that failure mode entirely, at the cost of no longer
    guaranteeing every pixel individually clears `min_snr` -- combine with --wav-min/
    --wav-max if a hard floor across a sub-range is what's actually wanted. Returns
    (n_repeat_used, achieved_snr_at_ref, native_snr_at_ref, ref_wav_used) -- ref_wav_used
    is the actual grid wavelength `min_snr_wav` snapped to (may differ slightly from the
    requested value); achieved_snr_at_ref can exceed `min_snr` slightly since N is
    rounded up to an integer.
    """
    i_ref = int(np.argmin(np.abs(wav - min_snr_wav)))
    ref_wav_used = float(wav[i_ref])
    native_snr_at_ref = float(np.abs(data_row[i_ref]) / max(float(sigma_real_row[i_ref]), 1e-30))
    if n_repeat is None:
        if native_snr_at_ref <= 0:
            raise ValueError(
                f"native SNR at min_snr_wav={ref_wav_used:g}um is zero -- can't solve for "
                f"N via --min-snr; pick a different --min-snr-wav or pass --n-repeat "
                f"explicitly instead."
            )
        n_repeat = max(1, int(np.ceil((min_snr / native_snr_at_ref) ** 2)))
    achieved_snr_at_ref = native_snr_at_ref * np.sqrt(n_repeat)
    return n_repeat, achieved_snr_at_ref, native_snr_at_ref, ref_wav_used



def compute_effective_sigma(wav, data_row, sigma_real_row, sigma_mode, target_snr=None,
                               n_repeat=None):
    """
    The sigma actually used in the likelihood -- see the module docstring's
    "Sigma modes" section for the physical motivation for each.
    """
    if sigma_mode == "unweighted":
        # NOT sigma=1: a literal 1 makes the likelihood surface flat relative to
        # dynesty's dlogz stopping tolerance whenever the data itself is <<1 (confirmed
        # empirically: with sigma=1, the log-likelihood gap between a genuinely good fit
        # and a deliberately bad, feature-blind one was only 0.11 -- BELOW dlogz=0.5, so
        # the sampler terminates before it can discriminate between them at all and
        # effectively just returns the prior instead of a real least-squares fit -- see
        # module docstring). The ARGMIN of chi^2 doesn't depend on the sigma scale
        # (dividing the whole objective by a constant doesn't move the minimum), so using
        # the data's own std instead gives the identical best-fit parameters while
        # actually letting the sampler resolve them (same check with sigma=std(data):
        # that gap was 679, trivially resolvable).
        return np.full_like(data_row, np.std(data_row))
    elif sigma_mode == "constant-snr":
        if target_snr is None:
            raise ValueError("sigma_mode='constant-snr' requires target_snr")
        return np.abs(data_row) / target_snr
    elif sigma_mode == "noise-model":
        if n_repeat is None:
            raise ValueError("sigma_mode='noise-model' requires n_repeat")
        return sigma_real_row / np.sqrt(n_repeat)
    else:
        raise ValueError(f"Unknown sigma_mode: {sigma_mode!r}, expected one of {SIGMA_MODES}")


def make_loglike(model_fn, wav, data_row, sigma_row):
    def loglike(theta):
        model = model_fn(theta, wav)
        resid = (data_row - model) / sigma_row
        return -0.5 * np.sum(resid ** 2 + np.log(2.0 * np.pi * sigma_row ** 2))
    return loglike


def _compute_loo_waic(model, wav, data_row, sigma_row, posterior):
    """
    PSIS-LOO and WAIC (--compute-loo) from the pointwise log-likelihood over
    the equal-weighted posterior -- see module docstring's "Model comparison
    metrics" section. Requires `arviz` (confirmed installed in pysme39).
    `az.loo`/`az.waic` need an InferenceData with both a `posterior` and a
    `log_likelihood` group -- the posterior group content is irrelevant to
    the LOO/WAIC computation itself (only `log_likelihood` is used), so a
    placeholder is enough.
    """
    import arviz as az

    model_matrix = np.array([model.model_fn(theta, wav) for theta in posterior])  # (n_samp, nwav)
    resid = (data_row[None, :] - model_matrix) / sigma_row[None, :]
    pointwise_loglik = -0.5 * (resid ** 2 + np.log(2.0 * np.pi * sigma_row ** 2)[None, :])

    idata = az.from_dict(
        posterior={"theta": posterior[None, :, :]},  # (chain=1, draw, ndim) -- placeholder only
        log_likelihood={"obs": pointwise_loglik[None, :, :]},
    )
    loo = az.loo(idata, pointwise=True)
    waic = az.waic(idata, pointwise=True)
    pareto_k = np.asarray(loo.pareto_k)

    return dict(
        elpd_loo=float(loo.elpd_loo), se_loo=float(loo.se), p_loo=float(loo.p_loo),
        max_pareto_k=float(pareto_k.max()), n_bad_pareto_k=int(np.sum(pareto_k > 0.7)),
        elpd_waic=float(waic.elpd_waic), se_waic=float(waic.se), p_waic=float(waic.p_waic),
    )


# ---------------------------------------------------------------------------
# Single-spectrum fit
# ---------------------------------------------------------------------------
def fit_one_spectrum(model, wav, data_row, sigma_row, r_min, r_max, n_live=N_LIVE_DEFAULT,
                        dlogz=DLOGZ_DEFAULT, seed=0, return_model=False, compute_loo=False):
    """
    Fit one spectrum with dynesty, using `sigma_row` exactly as given (the
    caller has already resolved whichever `--sigma-mode` is in effect via
    `compute_effective_sigma`). Returns a dict with the median/16th/84th
    percentile of each of `model.param_names`, fit-quality/convergence
    diagnostics, model-comparison metrics (AIC/BIC always, PSIS-LOO/WAIC if
    `compute_loo`), and wall-clock time -- the full posterior is used only
    to compute those percentiles/metrics and is then discarded (per the
    request not to keep it), except that an equal-weighted posterior is
    briefly held in memory during this call.
    """
    import dynesty
    from dynesty.utils import resample_equal

    sigma_row = np.clip(sigma_row, SIGMA_FLOOR_REL * np.max(np.abs(data_row)), None)
    loglike = make_loglike(model.model_fn, wav, data_row, sigma_row)
    prior_transform = model.prior_transform_fn(wav.min(), wav.max(), r_min, r_max)

    rstate = np.random.default_rng(seed)
    t0 = time.time()
    sampler = dynesty.NestedSampler(
        loglike, prior_transform, model.ndim, nlive=n_live,
        bound="multi", sample="rslice", bootstrap=0, rstate=rstate,
    )
    sampler.run_nested(dlogz=dlogz, print_progress=False)
    wall_time = time.time() - t0

    results = sampler.results
    weights = np.exp(results.logwt - results.logz[-1])
    posterior = resample_equal(results.samples, weights)  # equal-weight posterior

    median = np.median(posterior, axis=0)
    p16 = np.percentile(posterior, 16, axis=0)
    p84 = np.percentile(posterior, 84, axis=0)

    model_at_median = model.model_fn(median, wav)
    chi2 = np.sum(((data_row - model_at_median) / sigma_row) ** 2)
    dof = max(1, len(wav) - model.ndim)
    reduced_chi2 = chi2 / dof
    # No sigma involved at all -- the "raw distance between data and model" metric,
    # meaningful regardless of --sigma-mode (unlike reduced_chi2, whose scale depends on
    # whichever sigma produced it) -- see module docstring's "Why constant-error was
    # removed" section.
    rms_residual = float(np.sqrt(np.mean((data_row - model_at_median) ** 2)))

    # AIC/BIC -- essentially free, from dynesty's own best-explored log-likelihood
    # (results.logl.max()); see module docstring's "Model comparison metrics" section.
    logl_max = float(results.logl.max())
    aic = 2 * model.ndim - 2 * logl_max
    bic = model.ndim * np.log(len(wav)) - 2 * logl_max

    out = dict(
        median=median, p16=p16, p84=p84,
        logz=float(results.logz[-1]), logzerr=float(results.logzerr[-1]),
        ncall=int(results.ncall.sum()), niter=int(results.niter),
        wall_time=wall_time, reduced_chi2=float(reduced_chi2), rms_residual=rms_residual,
        aic=aic, bic=bic,
        sigma_used=sigma_row,  # the effective sigma the likelihood actually used (post
                                 # sigma-mode resolution and the SIGMA_FLOOR_REL clip) --
                                 # small enough (nwav floats) to keep around, unlike the
                                 # posterior itself.
    )
    if compute_loo:
        out.update(_compute_loo_waic(model, wav, data_row, sigma_row, posterior))
    if return_model:
        out["model_at_median"] = model_at_median
        out["posterior"] = posterior  # only kept when explicitly requested (diagnostic plots)
    del posterior  # explicit: the full posterior is not part of the returned summary otherwise
    return out


def _fit_one_index(args):
    """multiprocessing.Pool-friendly wrapper: unpack args, fit, return (index, result-without-model).

    Reconstructs `model` from its (fully picklable) recipe -- model_name + poly_order +
    the step-location prior knobs -- INSIDE the worker process, rather than receiving
    the already-built Model object directly. Every MODEL_REGISTRY factory returns
    closures for model_fn/prior_transform_fn (needed for --poly-order, and for
    --step-loc-prior-mean/--step-loc-prior-std/--step-loc-min/--step-loc-max), and
    closures aren't picklable via the stdlib pickle multiprocessing.Pool uses to ship
    task arguments to worker processes -- confirmed directly: `AttributeError: Can't
    pickle local object '_make_double_step_prior_transform_fn.<locals>.
    prior_transform_fn'` with --n-workers > 1. Rebuilding the Model from primitives
    (strings/floats/None) sidesteps this entirely; MODEL_REGISTRY itself is a plain
    module-level dict, available identically in every worker process without needing
    to be pickled at all.
    """
    (idx, model_name, poly_order, step_loc_prior_mean, step_loc_prior_std, step_loc_min,
      step_loc_max, wav, data_row, sigma_row, r_min, r_max, n_live, dlogz, seed, compute_loo,
      n_repeat_used, achieved_snr_at_ref, native_snr_at_ref, ref_wav_used) = args
    model = MODEL_REGISTRY[model_name](
        poly_order=poly_order, step_loc_prior_mean=step_loc_prior_mean,
        step_loc_prior_std=step_loc_prior_std, step_loc_min=step_loc_min,
        step_loc_max=step_loc_max,
    )
    result = fit_one_spectrum(model, wav, data_row, sigma_row, r_min, r_max,
                                 n_live=n_live, dlogz=dlogz, seed=seed, return_model=False,
                                 compute_loo=compute_loo)
    if n_repeat_used is not None:
        result["n_repeat_used"] = n_repeat_used
        result["achieved_snr_at_ref"] = achieved_snr_at_ref
        result["native_snr_at_ref"] = native_snr_at_ref
        result["ref_wav_used"] = ref_wav_used
    return idx, result


# ---------------------------------------------------------------------------
# Table output
# ---------------------------------------------------------------------------
LOO_WAIC_FIELDS = ["elpd_loo", "se_loo", "p_loo", "max_pareto_k", "n_bad_pareto_k",
                    "elpd_waic", "se_waic", "p_waic"]


N_REPEAT_FIELDS = ["n_repeat_used", "achieved_snr_at_ref", "native_snr_at_ref", "ref_wav_used"]


def write_results_table(path, model, data_dict, indices, results):
    """
    CSV with one row per fitted grid point: grid metadata + median/p16/p84
    for each of `model.param_names` + fit/model-comparison diagnostics
    (reduced_chi2, rms_residual, aic, bic always; the LOO_WAIC_FIELDS only
    if --compute-loo was used for this run; N_REPEAT_FIELDS only for
    sigma_mode=noise-model -- both conditional on being present on results[0]).
    The full posterior is NOT written anywhere -- only this summary.
    """
    fieldnames = ["obliquity_deg", "inclination_deg", data_dict["phase_axis_name"]]
    for name in model.param_names:
        fieldnames += [f"{name}_median", f"{name}_p16", f"{name}_p84"]
    fieldnames += ["logz", "logzerr", "ncall", "niter", "wall_time_s", "reduced_chi2",
                    "rms_residual", "aic", "bic"]
    has_loo = bool(results) and "elpd_loo" in results[0]
    if has_loo:
        fieldnames += LOO_WAIC_FIELDS
    has_n_repeat = bool(results) and "n_repeat_used" in results[0]
    if has_n_repeat:
        fieldnames += N_REPEAT_FIELDS

    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for idx, res in zip(indices, results):
            row = {
                "obliquity_deg": data_dict["obliquity_deg"][idx],
                "inclination_deg": data_dict["inclination_deg"][idx],
                data_dict["phase_axis_name"]: data_dict["phase_label"][idx],
                "logz": res["logz"], "logzerr": res["logzerr"],
                "ncall": res["ncall"], "niter": res["niter"],
                "wall_time_s": res["wall_time"], "reduced_chi2": res["reduced_chi2"],
                "rms_residual": res["rms_residual"], "aic": res["aic"], "bic": res["bic"],
            }
            if has_loo:
                row.update({k: res[k] for k in LOO_WAIC_FIELDS})
            if has_n_repeat:
                row.update({k: res[k] for k in N_REPEAT_FIELDS})
            for i, name in enumerate(model.param_names):
                row[f"{name}_median"] = res["median"][i]
                row[f"{name}_p16"] = res["p16"][i]
                row[f"{name}_p84"] = res["p84"][i]
            writer.writerow(row)


# ---------------------------------------------------------------------------
# Grid-level model-comparison summary -- the actual cross-model comparison artifact
# (per-point metrics aren't directly comparable across a whole grid; this aggregates)
# ---------------------------------------------------------------------------
def write_model_comparison_summary(path, model, sigma_mode, tag, results):
    """
    Upsert one row (keyed by `tag`) into a persistent
    model_comparison_summary.csv shared across every run/model/sigma-mode in
    `out_dir`. logZ and elpd_loo are log-probabilities of independent
    observations (each grid point a different geometry/phase) so they sum
    validly in log-space across the grid; AIC/BIC/rms_residual/reduced_chi2
    don't aggregate the same way, so those are reported as mean/median
    instead. This is the file a future "--model A vs --model B" comparison
    reads directly.
    """
    has_loo = bool(results) and "elpd_loo" in results[0]
    has_n_repeat = bool(results) and "n_repeat_used" in results[0]
    row = {
        "tag": tag, "model_name": model.name, "sigma_mode": sigma_mode,
        "n_points": len(results),
        "sum_logz": float(np.sum([r["logz"] for r in results])),
        "mean_aic": float(np.mean([r["aic"] for r in results])),
        "mean_bic": float(np.mean([r["bic"] for r in results])),
        "median_reduced_chi2": float(np.median([r["reduced_chi2"] for r in results])),
        "mean_rms_residual": float(np.mean([r["rms_residual"] for r in results])),
        "sum_elpd_loo": float(np.sum([r["elpd_loo"] for r in results])) if has_loo else "",
        "mean_max_pareto_k": float(np.mean([r["max_pareto_k"] for r in results])) if has_loo else "",
        "frac_points_bad_pareto_k": (
            float(np.mean([r["n_bad_pareto_k"] > 0 for r in results])) if has_loo else ""
        ),
        "mean_n_repeat_used": (
            float(np.mean([r["n_repeat_used"] for r in results])) if has_n_repeat else ""
        ),
    }
    fieldnames = list(row.keys())

    existing_rows = []
    if os.path.exists(path):
        with open(path, "r", newline="") as fh:
            existing_rows = [r for r in csv.DictReader(fh) if r["tag"] != tag]

    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in existing_rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})
        writer.writerow(row)


# ---------------------------------------------------------------------------
# Diagnostic plots
# ---------------------------------------------------------------------------
def plot_example_fits(model, wav, data_dict, indices, results, save_path,
                        n_show=N_EXAMPLES_DEFAULT):
    """(a) A grid of example fits sparsely pulled from the fitted set: data (with
    error bars, using the sigma the fit actually used) + best-fit (median-parameter)
    model overlaid."""
    show_idx = np.linspace(0, len(indices) - 1, min(n_show, len(indices))).astype(int)
    n = len(show_idx)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.2 * nrows), squeeze=False)

    for panel, si in enumerate(show_idx):
        ax = axs[panel // ncols, panel % ncols]
        idx = indices[si]
        res = results[si]
        data_row = data_dict["data"][idx]
        model_at_median = model.model_fn(res["median"], wav)

        ax.errorbar(wav, data_row, yerr=res["sigma_used"], fmt=".", color="0.5", ms=3,
                     lw=0.6, alpha=0.6, label="data")
        ax.plot(wav, model_at_median, color="C3", lw=1.5, label="median fit")
        vre_idx = model.vre_wavelength_param_index
        if vre_idx is not None:
            lam1 = res["median"][vre_idx]
            ax.axvline(lam1, color="0.3", ls="--", lw=0.7)
            if "dlam" in model.param_names:  # double_step has a second break, lam1+dlam
                lam2 = lam1 + res["median"][model.param_names.index("dlam")]
                ax.axvline(lam2, color="0.3", ls="--", lw=0.7)
        obl = data_dict["obliquity_deg"][idx]
        inc = data_dict["inclination_deg"][idx]
        phase = data_dict["phase_label"][idx]
        n_str = f", N={res['n_repeat_used']:g}" if "n_repeat_used" in res else ""
        ax.set_title(f"obl={obl:g}, i={inc:.1f}, {data_dict['phase_axis_name']}={phase:.0f}\n"
                       f"red.chi2={res['reduced_chi2']:.2f}, rms={res['rms_residual']:.4g}{n_str}",
                       fontsize=8)
        # Scale to the DATA values, not the (often much larger) low-SNR-channel error
        # bar whiskers -- otherwise a handful of noisy blue-channel points blow out the
        # y-axis and the fit itself becomes invisible.
        data_span = np.ptp(data_row)
        ax.set_ylim(data_row.min() - 0.3 * data_span, data_row.max() + 0.3 * data_span)
        if panel == 0:
            ax.legend(fontsize=7)

    for panel in range(n, nrows * ncols):
        axs[panel // ncols, panel % ncols].axis("off")

    fig.tight_layout()
    fig.savefig(save_path, dpi=130)
    plt.close(fig)


def plot_vre_wavelength_vs_grid(model, data_dict, indices, results, save_path):
    """(b) The model's "feature wavelength" parameter (lam1/step_loc/edge_loc,
    model-dependent) with error bars, as a function of phase, one panel per obliquity,
    one color per inclination."""
    vre_idx = model.vre_wavelength_param_index
    if vre_idx is None:
        print(f"  (skipping VRE-wavelength plot -- model {model.name!r} has no "
              f"registered VRE-wavelength parameter)", flush=True)
        return
    lam1_med = np.array([r["median"][vre_idx] for r in results])
    lam1_lo = lam1_med - np.array([r["p16"][vre_idx] for r in results])
    lam1_hi = np.array([r["p84"][vre_idx] for r in results]) - lam1_med
    obl = data_dict["obliquity_deg"][indices]
    inc = data_dict["inclination_deg"][indices]
    phase = data_dict["phase_label"][indices]

    obl_vals = np.unique(obl)
    fig, axs = plt.subplots(1, len(obl_vals), figsize=(5.5 * len(obl_vals), 4.5), squeeze=False)
    axs = axs[0]

    for ax, ov in zip(axs, obl_vals):
        m_obl = obl == ov
        for iv in np.unique(inc[m_obl]):
            m = m_obl & (inc == iv)
            order = np.argsort(phase[m])
            ax.errorbar(phase[m][order], lam1_med[m][order],
                         yerr=[lam1_lo[m][order], lam1_hi[m][order]],
                         fmt="o-", ms=3, lw=1, capsize=2, label=f"i={iv:.1f} deg")
        ax.set_xlabel(data_dict["phase_axis_name"])
        ax.set_title(f"obliquity={ov:g} deg")
        ax.legend(fontsize=7)
    axs[0].set_ylabel("lam1 (VRE wavelength, um)")

    fig.suptitle("VRE wavelength (param 4) vs. rotational/orbital phase, by inclination",
                  fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(save_path, dpi=130)
    plt.close(fig)

    # Second view: aggregated vs inclination (median across phase per (obl, inc))
    save_path2 = save_path.replace(".png", "_vs_inclination.png")
    fig, ax = plt.subplots(figsize=(7, 5))
    for ov in obl_vals:
        m_obl = obl == ov
        incs = np.unique(inc[m_obl])
        meds, los, his = [], [], []
        for iv in incs:
            m = m_obl & (inc == iv)
            meds.append(np.median(lam1_med[m]))
            los.append(np.median(lam1_med[m]) - np.percentile(lam1_med[m], 16))
            his.append(np.percentile(lam1_med[m], 84) - np.median(lam1_med[m]))
        ax.errorbar(incs, meds, yerr=[los, his], fmt="o-", capsize=3, label=f"obl={ov:g} deg")
    ax.set_xlabel("inclination (deg)")
    ax.set_ylabel("lam1 (VRE wavelength, um) -- median +/- spread across phase")
    ax.set_title("VRE wavelength vs. inclination, by obliquity")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(save_path2, dpi=130)
    plt.close(fig)


def plot_fit_diagnostics(results, save_path):
    """(c) Fit-quality / convergence diagnostics across the fitted grid points:
    reduced chi^2, RMS residual (sigma-independent), logZ, solver iterations, and wall
    time per fit."""
    reduced_chi2 = np.array([r["reduced_chi2"] for r in results])
    rms_residual = np.array([r["rms_residual"] for r in results])
    logz = np.array([r["logz"] for r in results])
    niter = np.array([r["niter"] for r in results])
    wall_time = np.array([r["wall_time"] for r in results])

    fig, axs = plt.subplots(2, 3, figsize=(15, 8))
    axs[0, 0].hist(reduced_chi2, bins=30, color="C0")
    axs[0, 0].axvline(1.0, color="k", ls="--", lw=1)
    axs[0, 0].set_xlabel("reduced chi^2 (at median params)")
    axs[0, 0].set_ylabel("count")
    axs[0, 0].set_title("Fit quality (sigma-mode dependent)")

    axs[0, 1].hist(rms_residual, bins=30, color="C4")
    axs[0, 1].set_xlabel("RMS residual (no sigma; raw |data - model|)")
    axs[0, 1].set_title("Fit quality (sigma-independent)")

    axs[0, 2].hist(logz, bins=30, color="C1")
    axs[0, 2].set_xlabel("log Z (Bayesian evidence)")
    axs[0, 2].set_title("Evidence")

    axs[1, 0].hist(niter, bins=30, color="C2")
    axs[1, 0].set_xlabel("solver iterations")
    axs[1, 0].set_title("Convergence (nested sampling iterations)")

    axs[1, 1].hist(wall_time, bins=30, color="C3")
    axs[1, 1].set_xlabel("wall time per fit (s)")
    axs[1, 1].set_title("Timing")

    if results and "n_repeat_used" in results[0]:
        n_repeat_used = np.array([r["n_repeat_used"] for r in results])
        axs[1, 2].hist(n_repeat_used, bins=30, color="C5")
        axs[1, 2].set_xlabel("N repeated 10-hr observations (noise-model)")
        axs[1, 2].set_title("Coadd count (--min-snr solve)")
    else:
        axs[1, 2].axis("off")

    fig.suptitle(f"Fit diagnostics across {len(results)} fitted grid points")
    fig.tight_layout()
    fig.savefig(save_path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Sigma-mode comparison (goal (i)/(ii) from this session's design discussion: show
# how fit "goodness" changes with the assumed noise model, on one representative
# spectrum, without committing to a full grid run)
# ---------------------------------------------------------------------------
def compare_sigma_modes(model, wav, data_row, sigma_real_row, r_min, r_max, target_snr,
                           n_repeat, min_snr, min_snr_wav, n_live, dlogz, seed, out_dir, tag,
                           point_desc="", compute_loo=False):
    """
    Fit ONE representative spectrum under all three --sigma-mode choices,
    side by side: plots data+fit for each mode, and writes a small summary
    table of each mode's fitted parameters and goodness-of-fit/model-
    comparison metrics (reduced chi^2, rms_residual, logZ, AIC, BIC, and
    PSIS-LOO/WAIC if compute_loo) for direct comparison. noise-model's N is
    resolved once here via resolve_n_repeat (see its docstring).
    """
    n_repeat_used, achieved_snr_at_ref, native_snr_at_ref, ref_wav_used = resolve_n_repeat(
        wav, data_row, sigma_real_row, n_repeat, min_snr, min_snr_wav
    )
    mode_kwargs = [
        ("unweighted", dict()),
        ("constant-snr", dict(target_snr=target_snr)),
        ("noise-model", dict(n_repeat=n_repeat_used)),
    ]
    results = {}
    for mode, kwargs in mode_kwargs:
        sigma_row = compute_effective_sigma(wav, data_row, sigma_real_row, mode, **kwargs)
        print(f"  fitting sigma_mode={mode}...", flush=True)
        res = fit_one_spectrum(model, wav, data_row, sigma_row, r_min, r_max,
                                  n_live=n_live, dlogz=dlogz, seed=seed, compute_loo=compute_loo)
        results[mode] = res
        loo_str = f", elpd_loo={res['elpd_loo']:.2f} (max k={res['max_pareto_k']:.2f})" \
            if compute_loo else ""
        n_str = (f", N={n_repeat_used} (native SNR at {ref_wav_used:g}um="
                  f"{native_snr_at_ref:.2f}, achieved={achieved_snr_at_ref:.2f})") \
            if mode == "noise-model" else ""
        step_str = _step_wavelengths_str(model, res)
        print(f"    -> reduced_chi2={res['reduced_chi2']:.3f}, rms_residual="
              f"{res['rms_residual']:.4g}, logZ={res['logz']:.2f}, aic={res['aic']:.1f}, "
              f"bic={res['bic']:.1f}{loo_str}{n_str}{step_str}, "
              f"wall_time={res['wall_time']:.1f}s",
              flush=True)

    fig, axs = plt.subplots(1, len(mode_kwargs), figsize=(5 * len(mode_kwargs), 4.5), sharex=True)
    data_span = np.ptp(data_row)
    for ax, (mode, _) in zip(axs, mode_kwargs):
        res = results[mode]
        model_at_median = model.model_fn(res["median"], wav)
        ax.errorbar(wav, data_row, yerr=res["sigma_used"], fmt=".", color="0.5", ms=3,
                     lw=0.6, alpha=0.6, label="data")
        ax.plot(wav, model_at_median, color="C3", lw=1.5, label="median fit")
        n_title = f", N={n_repeat_used}" if mode == "noise-model" else ""
        ax.set_title(f"{mode}{n_title}\nred.chi2={res['reduced_chi2']:.2f}, "
                      f"rms={res['rms_residual']:.3g}, logZ={res['logz']:.1f}\n"
                      f"AIC={res['aic']:.1f}, BIC={res['bic']:.1f}",
                      fontsize=9)
        ax.set_xlabel("Wavelength (um)")
        ax.set_ylim(data_row.min() - 0.3 * data_span, data_row.max() + 0.3 * data_span)
        ax.legend(fontsize=7)

    fig.suptitle(f"Sigma-mode comparison{': ' + point_desc if point_desc else ''} -- {tag}",
                  fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    plot_path = os.path.join(out_dir, f"double_step_vre_fit_{tag}_sigma_mode_comparison.png")
    fig.savefig(plot_path, dpi=130)
    plt.close(fig)

    table_path = os.path.join(out_dir, f"double_step_vre_fit_{tag}_sigma_mode_comparison.csv")
    fieldnames = (["sigma_mode"] + [f"{name}_median" for name in model.param_names]
                    + ["reduced_chi2", "rms_residual", "aic", "bic", "logz", "logzerr",
                        "wall_time_s"] + N_REPEAT_FIELDS)
    if compute_loo:
        fieldnames += LOO_WAIC_FIELDS
    with open(table_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for mode, _ in mode_kwargs:
            res = results[mode]
            row = {"sigma_mode": mode, "reduced_chi2": res["reduced_chi2"],
                   "rms_residual": res["rms_residual"], "aic": res["aic"], "bic": res["bic"],
                   "logz": res["logz"], "logzerr": res["logzerr"], "wall_time_s": res["wall_time"],
                   "n_repeat_used": n_repeat_used if mode == "noise-model" else "",
                   "achieved_snr_at_ref": achieved_snr_at_ref if mode == "noise-model" else "",
                   "native_snr_at_ref": native_snr_at_ref if mode == "noise-model" else "",
                   "ref_wav_used": ref_wav_used if mode == "noise-model" else ""}
            if compute_loo:
                row.update({k: res[k] for k in LOO_WAIC_FIELDS})
            for i, name in enumerate(model.param_names):
                row[f"{name}_median"] = res["median"][i]
            writer.writerow(row)

    print(f"\nWrote sigma-mode comparison plot to {plot_path}", flush=True)
    print(f"Wrote sigma-mode comparison table to {table_path}", flush=True)
    return results


def _step_wavelengths_str(model, res):
    """
    ", steps at ..." fragment for the per-fit console output, giving the wavelength
    location(s) of a model's step feature(s) at the just-completed fit's median
    parameters. Reuses `model.vre_wavelength_param_index` (double_step's lam1,
    poly_step's step_loc, poly_heaviside's edge_loc) -- the same generic mechanism
    plot_example_fits/plot_vre_wavelength_vs_grid already use -- so this covers every
    current and future step-shaped model registered with that attribute set, not just
    double_step/poly_step/poly_heaviside by name. Empty string for models with no such
    parameter (plain poly).
    """
    vre_idx = model.vre_wavelength_param_index
    if vre_idx is None:
        return ""
    name1 = model.param_names[vre_idx]
    lam1 = res["median"][vre_idx]
    if "dlam" in model.param_names:  # double_step has a second break, lam1+dlam
        lam2 = lam1 + res["median"][model.param_names.index("dlam")]
        return f", steps at {name1}={lam1:.4g}um, lam2={lam2:.4g}um"
    return f", step at {name1}={lam1:.4g}um"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(source="rotational", rotation_mode="tidally_locked", variant="glint_on",
         quantity="reflectance", data_dir=None, out_dir=None, n_live=N_LIVE_DEFAULT,
         dlogz=DLOGZ_DEFAULT, texp_hr=10.0, run_full_grid=False, max_fits=None,
         n_examples=N_EXAMPLES_DEFAULT, n_workers=1, seed=0, model_name=MODEL_DEFAULT,
         sigma_mode=SIGMA_MODE_DEFAULT, target_snr=TARGET_SNR_DEFAULT,
         n_repeat=N_REPEAT_DEFAULT, min_snr=MIN_SNR_DEFAULT, min_snr_wav=MIN_SNR_WAV_DEFAULT,
         compare_modes=False, compute_loo=False, surface_model=SURFACE_MODEL_DEFAULT,
         poly_order=POLY_ORDER_DEFAULT, wav_min=None, wav_max=None, step_loc_prior_mean=None,
         step_loc_prior_std=None, step_loc_min=None, step_loc_max=None):
    out_dir = out_dir or VRE_FIT_OUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    model = MODEL_REGISTRY[model_name](
        poly_order=poly_order, step_loc_prior_mean=step_loc_prior_mean,
        step_loc_prior_std=step_loc_prior_std, step_loc_min=step_loc_min,
        step_loc_max=step_loc_max,
    )
    if model_name == "double_step" and poly_order != POLY_ORDER_DEFAULT:
        print(f"  (--poly-order={poly_order} has no effect on --model=double_step, "
              f"only poly/poly_step/poly_heaviside/poly_step_w_gaussians/"
              f"poly_heaviside_w_gaussians)", flush=True)
    if model.vre_wavelength_param_index is None and any(
        v is not None for v in
        (step_loc_prior_mean, step_loc_prior_std, step_loc_min, step_loc_max)
    ):
        print(f"  (--step-loc-prior-mean/--step-loc-prior-std/--step-loc-min/"
              f"--step-loc-max have no effect on --model={model_name} (no step-location "
              f"parameter), only double_step/poly_step/poly_heaviside/"
              f"poly_step_w_gaussians/poly_heaviside_w_gaussians)", flush=True)

    print(f"Loading {source} grid (variant={variant}, quantity={quantity}, "
          f"surface_model={surface_model})...", flush=True)
    if source == "orbital":
        if surface_model != "hamster":
            # proxima_phase_grid.py's orbital writer doesn't tag surface_model in either
            # the filename (always proxima_grid_obl{X}.h5, unlike the rotational writer's
            # {rotation_mode}_{surface_model} file_tag) or an HDF5 attr -- there is no
            # ground truth to select or validate against here, so a kofman orbital run
            # would silently load whatever happens to be on disk (hamster or kofman,
            # whichever was written last) rather than what was actually requested.
            # Refusing is safer than guessing.
            raise ValueError(
                f"--surface-model={surface_model!r} is not supported for --source=orbital: "
                f"proxima_phase_grid.py's orbital output doesn't distinguish surface models "
                f"in the filename or file attrs (unlike the rotational grid), so there's no "
                f"reliable way to select or validate which one is on disk. Use "
                f"--source=rotational, or extend proxima_phase_grid.py's file naming first."
            )
        data_dir = data_dir or ORBITAL_DATA_DIR
        data_dict = load_orbital_grid(variant=variant, quantity=quantity, data_dir=data_dir,
                                        texp_hr=texp_hr)
        tag_base = f"orbital_{variant}_{quantity}"
    elif source == "rotational":
        data_dir = data_dir or ROTATIONAL_DATA_DIR
        data_dict = load_rotational_grid(rotation_mode, variant=variant, quantity=quantity,
                                            data_dir=data_dir, surface_model=surface_model)
        surf_tag = "" if surface_model == "hamster" else f"_{surface_model}"
        tag_base = f"rotational_{rotation_mode}{surf_tag}_{variant}_{quantity}"
    else:
        raise ValueError(f"Unknown source: {source!r}")

    wav = data_dict["wav"]
    all_data = data_dict["data"]
    all_sigma_real = data_dict["sigma_real"]

    if wav_min is not None or wav_max is not None:
        lo = float(wav_min) if wav_min is not None else float(wav.min())
        hi = float(wav_max) if wav_max is not None else float(wav.max())
        if lo >= hi:
            raise ValueError(f"--wav-min ({lo}) must be less than --wav-max ({hi})")
        wav_mask = (wav >= lo) & (wav <= hi)
        n_kept = int(wav_mask.sum())
        if n_kept < model.ndim + 1:
            raise ValueError(
                f"--wav-min/--wav-max=[{lo:g}, {hi:g}] keeps only {n_kept} wavelength "
                f"point(s) -- too few to constrain {model.name}'s {model.ndim} parameters."
            )
        print(f"  Restricting fit to wav in [{lo:g}, {hi:g}] um: {n_kept}/{len(wav)} "
              f"wavelength points kept.", flush=True)
        wav = wav[wav_mask]
        all_data = all_data[:, wav_mask]
        all_sigma_real = all_sigma_real[:, wav_mask]
        # plot_example_fits reads data_dict["data"] directly (by grid index, not via
        # all_data) -- keep it in sync with the restricted wav/all_data/all_sigma_real,
        # not just the local variables, or its wav/data_row shapes mismatch and crash.
        data_dict["wav"] = wav
        data_dict["data"] = all_data
        data_dict["sigma_real"] = all_sigma_real
        tag_base = tag_base + f"_wav{lo:g}-{hi:g}"

    if sigma_mode == "noise-model":
        # None n_repeat means "auto-solve via --min-snr at --min-snr-wav" (see
        # resolve_n_repeat) -- the tag reflects whichever knob is actually in effect,
        # since they produce different sigma (and generally different N per grid point
        # for the auto case).
        noise_tag = (f"noiseN{n_repeat:g}" if n_repeat is not None
                       else f"noiseminSNR{min_snr:g}at{min_snr_wav:g}um")
    else:
        noise_tag = None
    sigma_mode_tag = {
        "unweighted": "unweighted",
        "constant-snr": f"snr{target_snr:g}",
        "noise-model": noise_tag,
    }[sigma_mode]
    tag = f"{tag_base}_{model.name}_{sigma_mode_tag}"

    n_total = all_data.shape[0]
    finite_rows = np.all(np.isfinite(all_data), axis=1) & np.all(np.isfinite(all_sigma_real), axis=1)
    n_dropped = int(np.sum(~finite_rows))
    if n_dropped:
        print(f"  {n_dropped}/{n_total} grid points dropped (non-finite data/sigma).", flush=True)

    # Global reflectance/flux bounds for the R1/R2/R3-like priors, computed once from
    # every (finite) grid point, so every fit uses the identical prior range.
    finite_vals = all_data[finite_rows]
    r_min = 0.0
    r_max = 1.5 * float(np.nanmax(finite_vals))
    print(f"Loaded {n_total} grid-point spectra ({n_dropped} dropped); model={model.name}, "
          f"sigma_mode={sigma_mode} ({sigma_mode_tag}); "
          f"prior range = [{r_min:.4g}, {r_max:.4g}].", flush=True)

    all_indices = np.where(finite_rows)[0]

    if compare_modes:
        idx = all_indices[len(all_indices) // 2]
        point_desc = (f"obl={data_dict['obliquity_deg'][idx]:g}, "
                       f"i={data_dict['inclination_deg'][idx]:.1f}, "
                       f"{data_dict['phase_axis_name']}={data_dict['phase_label'][idx]:.0f}")
        print(f"\nCOMPARE-SIGMA-MODES MODE (1 example spectrum: {point_desc})", flush=True)
        print(f"dynesty settings: n_live={n_live}, dlogz={dlogz}, sample=rslice, bootstrap=0",
              flush=True)
        compare_sigma_modes(
            model, wav, all_data[idx], all_sigma_real[idx], r_min, r_max, target_snr,
            n_repeat, min_snr, min_snr_wav, n_live, dlogz, seed, out_dir,
            tag_base + f"_{model.name}", point_desc=point_desc, compute_loo=compute_loo,
        )
        return

    if run_full_grid:
        fit_indices = all_indices
        if max_fits is not None:
            fit_indices = fit_indices[:max_fits]
        mode_desc = f"FULL GRID ({len(fit_indices)} points)"
    else:
        # Safe default: a single representative spectrum, timed, with a full-grid
        # runtime prediction printed -- does not commit to a long run.
        fit_indices = all_indices[[len(all_indices) // 2]]
        mode_desc = "TIME-TEST MODE (1 example spectrum -- pass --run-full-grid to fit everything)"

    print(f"\n{mode_desc}", flush=True)
    print(f"dynesty settings: n_live={n_live}, dlogz={dlogz}, sample=rslice, bootstrap=0",
          flush=True)

    # noise-model's N (and hence sigma) is resolved PER SPECTRUM -- a noisier geometry/
    # phase needs more coadded repeats to hit the same --min-snr floor than a brighter
    # one, so N generally varies across the grid when auto-solved (n_repeat=None); it's
    # identical everywhere only when --n-repeat is given explicitly.
    effective_sigma = []
    n_repeat_used_list = []
    achieved_snr_at_ref_list = []
    native_snr_at_ref_list = []
    ref_wav_used_list = []
    for idx in fit_indices:
        if sigma_mode == "noise-model":
            n_rep, achieved, native, ref_wav_used = resolve_n_repeat(
                wav, all_data[idx], all_sigma_real[idx], n_repeat, min_snr, min_snr_wav
            )
        else:
            n_rep, achieved, native, ref_wav_used = None, None, None, None
        sigma_row = compute_effective_sigma(wav, all_data[idx], all_sigma_real[idx], sigma_mode,
                                               target_snr=target_snr, n_repeat=n_rep)
        effective_sigma.append(sigma_row)
        n_repeat_used_list.append(n_rep)
        achieved_snr_at_ref_list.append(achieved)
        native_snr_at_ref_list.append(native)
        ref_wav_used_list.append(ref_wav_used)

    t_start = time.time()
    results = [None] * len(fit_indices)
    if n_workers > 1 and len(fit_indices) > 1:
        print(f"Fitting with {n_workers} parallel workers...", flush=True)
        jobs = [
            (i, model_name, poly_order, step_loc_prior_mean, step_loc_prior_std, step_loc_min,
              step_loc_max, wav, all_data[idx], effective_sigma[i], r_min, r_max, n_live, dlogz,
              seed + i, compute_loo, n_repeat_used_list[i], achieved_snr_at_ref_list[i],
              native_snr_at_ref_list[i], ref_wav_used_list[i])
            for i, idx in enumerate(fit_indices)
        ]
        with multiprocessing.Pool(n_workers) as pool:
            for i, (j, res) in enumerate(pool.imap_unordered(_fit_one_index, jobs), start=1):
                results[j] = res
                n_str = f", N={res['n_repeat_used']}" if "n_repeat_used" in res else ""
                step_str = _step_wavelengths_str(model, res)
                print(f"  [{i}/{len(fit_indices)}] fit complete "
                      f"({res['wall_time']:.1f}s, reduced_chi2={res['reduced_chi2']:.2f}"
                      f"{n_str}{step_str})", flush=True)
    else:
        for i, idx in enumerate(fit_indices):
            res = fit_one_spectrum(model, wav, all_data[idx], effective_sigma[i], r_min, r_max,
                                      n_live=n_live, dlogz=dlogz, seed=seed + i,
                                      compute_loo=compute_loo)
            if n_repeat_used_list[i] is not None:
                res["n_repeat_used"] = n_repeat_used_list[i]
                res["achieved_snr_at_ref"] = achieved_snr_at_ref_list[i]
                res["native_snr_at_ref"] = native_snr_at_ref_list[i]
                res["ref_wav_used"] = ref_wav_used_list[i]
            results[i] = res
            n_str = f", N={res['n_repeat_used']}" if "n_repeat_used" in res else ""
            step_str = _step_wavelengths_str(model, res)
            print(f"  [{i + 1}/{len(fit_indices)}] fit complete "
                  f"({res['wall_time']:.1f}s, reduced_chi2={res['reduced_chi2']:.2f}"
                  f"{n_str}{step_str})", flush=True)

    total_wall = time.time() - t_start
    per_fit_times = np.array([r["wall_time"] for r in results])
    mean_per_fit = float(np.mean(per_fit_times))
    print(f"\n{len(fit_indices)} fit(s) complete in {total_wall:.1f} s "
          f"(mean {mean_per_fit:.2f} s/fit serial).", flush=True)

    # --- Full-grid runtime prediction (always printed) ---
    eta_serial_s = mean_per_fit * n_total
    eta_serial_hr = eta_serial_s / 3600.0
    n_workers_est = max(1, n_workers)
    eta_parallel_hr = eta_serial_hr / n_workers_est
    print(f"\nFull-grid runtime estimate for this {source} grid "
          f"({n_total} total spectra loaded, tag={tag}):", flush=True)
    print(f"  serial:                {eta_serial_hr:.2f} hr ({eta_serial_s:.0f} s)", flush=True)
    if n_workers_est > 1:
        print(f"  with {n_workers_est} workers:      {eta_parallel_hr:.2f} hr", flush=True)
    print(f"  (this machine has {multiprocessing.cpu_count()} CPU cores available)", flush=True)

    if not run_full_grid:
        print("\nRun with --run-full-grid to actually fit every grid point "
              "(add --n-workers N to parallelize).", flush=True)
        return

    # --- Table (median + 16/84th percentiles only -- posterior discarded) ---
    table_path = os.path.join(out_dir, f"double_step_vre_fit_{tag}.csv")
    write_results_table(table_path, model, data_dict, fit_indices, results)
    print(f"\nWrote fit results table to {table_path}", flush=True)

    # --- Grid-level model-comparison summary (upserted, shared across runs/models) ---
    summary_path = os.path.join(out_dir, "model_comparison_summary.csv")
    write_model_comparison_summary(summary_path, model, sigma_mode, tag, results)
    print(f"Updated model-comparison summary at {summary_path}", flush=True)

    # --- Diagnostic plots ---
    plot_example_fits(
        model, wav, data_dict, fit_indices, results,
        os.path.join(out_dir, f"double_step_vre_fit_{tag}_examples.png"),
        n_show=n_examples,
    )
    plot_vre_wavelength_vs_grid(
        model, data_dict, fit_indices, results,
        os.path.join(out_dir, f"double_step_vre_fit_{tag}_lam1_vs_grid.png"),
    )
    plot_fit_diagnostics(
        results, os.path.join(out_dir, f"double_step_vre_fit_{tag}_diagnostics.png"),
    )
    print(f"Wrote diagnostic plots to {out_dir}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fit a 5-parameter double-step reflectance model to the full simulated "
                     "spectral grid via nested sampling (dynesty). Run under an environment "
                     "with dynesty installed (e.g. pysme39) -- see module docstring.",
    )
    parser.add_argument(
        "--source", choices=["orbital", "rotational"], default="rotational",
        help="Which simulation output to load. Default 'rotational'.",
    )
    parser.add_argument(
        "--rotation-mode", choices=["tidally_locked", "resonant_3_2", "sidereal_24h", "sidereal_8h", "sidereal_72h"],
        default="tidally_locked", help="Only used when --source=rotational.",
    )
    parser.add_argument(
        "--surface-model", choices=SURFACE_MODELS, default=SURFACE_MODEL_DEFAULT,
        help="Which surface map the loaded spectra were simulated with -- 'hamster' (Roccetti "
             f"et al. 2024 hyperspectral Earth albedo) or 'kofman' (Kofman et al. 2024 5-class "
             f"model), matching proxima_rotational_phase_grid.py's own --surface-model. Default "
             f"'{SURFACE_MODEL_DEFAULT}'. Only used when --source=rotational -- both surface "
             f"models' files can live in the same --data-dir (proxima_rot_grid_{{rotation_mode}}"
             f"_obl*.h5 for hamster, proxima_rot_grid_{{rotation_mode}}_kofman_obl*.h5 for "
             f"kofman), so this is what actually selects between them rather than --data-dir.",
    )
    parser.add_argument(
        "--texp-hr", type=float, default=10.0,
        help="Only used when --source=orbital: exposure-smeared texp closest to this many "
             "hours (default 10, matching the rotational grid's fixed 10-hour co-add).",
    )
    parser.add_argument("--variant", choices=["glint_on", "glint_off"], default="glint_on")
    parser.add_argument(
        "--quantity", choices=["reflectance", "flux"], default="reflectance",
        help="Fit the reflectance (signal/perfect-reflector-signal) or raw flux spectrum. "
             "Default 'reflectance'.",
    )
    parser.add_argument("--n-live", type=int, default=N_LIVE_DEFAULT, help="dynesty live points.")
    parser.add_argument("--dlogz", type=float, default=DLOGZ_DEFAULT,
                          help="dynesty evidence-tolerance stopping criterion.")
    parser.add_argument(
        "--run-full-grid", action="store_true",
        help="Actually fit every loaded grid point (writes the table + diagnostic plots). "
             "Without this flag, only a single example spectrum is fit, timed, and used to "
             "predict the full-grid runtime -- a safe default given nested sampling can take "
             "a long time over hundreds of grid points.",
    )
    parser.add_argument(
        "--max-fits", type=int, default=None,
        help="Cap the number of grid points fit when --run-full-grid is given (for a quick "
             "partial run). Default: fit everything.",
    )
    parser.add_argument(
        "--n-workers", type=int, default=1,
        help="Parallelize across grid points with a multiprocessing.Pool of this size (each "
             "point's fit is fully independent). Default 1 (serial). This machine has "
             f"{multiprocessing.cpu_count()} CPU cores.",
    )
    parser.add_argument("--n-examples", type=int, default=N_EXAMPLES_DEFAULT,
                          help="Number of example fits to show in the (a) diagnostic plot.")
    parser.add_argument("--seed", type=int, default=0, help="Base random seed (reproducibility).")
    parser.add_argument(
        "--model", choices=list(MODEL_REGISTRY.keys()), default=MODEL_DEFAULT,
        help="Which parameterization to fit: 'double_step' (hard 3-level/2-break step), "
             "'poly' (Nth-order polynomial, no feature), 'poly_step' (poly + a hard "
             "2-param step), 'poly_heaviside' (poly + a smooth 3-param logistic step, "
             "Brandt 2014's form), or 'poly_step_w_gaussians'/"
             "'poly_heaviside_w_gaussians' (poly_step/poly_heaviside + two Gaussian "
             "absorption dips at fixed centers DIP_CENTERS = 1.45um, 1.94um -- only "
             "each dip's depth/width are fit). See the module-level MODEL_REGISTRY "
             "comment for the full comparison; run once per --model against the same "
             "grid/--sigma-mode and compare model_comparison_summary.csv rows.",
    )
    parser.add_argument(
        "--poly-order", type=int, default=POLY_ORDER_DEFAULT,
        help="Polynomial order for --model=poly/poly_step/poly_heaviside/"
             "poly_step_w_gaussians/poly_heaviside_w_gaussians (ignored for "
             f"double_step). Default {POLY_ORDER_DEFAULT}.",
    )
    parser.add_argument(
        "--step-loc-prior-mean", type=float, default=None,
        help="Only used when --model=double_step/poly_step/poly_heaviside/"
             "poly_step_w_gaussians/poly_heaviside_w_gaussians: optional "
             "NORMAL prior mean (um) for the model's step-location parameter (double_"
             "step's lam1, poly_step's step_loc, poly_heaviside's edge_loc). Must be "
             "given together with --step-loc-prior-std, or neither. Combines "
             "independently with --step-loc-min/--step-loc-max (a truncated normal if "
             "both given) -- see _step_loc_prior_ppf in the module docstring for all "
             "four combinations. Default: not set, i.e. Uniform over whatever hard "
             "limits are in effect.",
    )
    parser.add_argument(
        "--step-loc-prior-std", type=float, default=None,
        help="Only used when --model=double_step/poly_step/poly_heaviside/"
             "poly_step_w_gaussians/poly_heaviside_w_gaussians: optional "
             "NORMAL prior std (um) for the step-location parameter. Must be given "
             "together with --step-loc-prior-mean, or neither.",
    )
    parser.add_argument(
        "--step-loc-min", type=float, default=None,
        help="Only used when --model=double_step/poly_step/poly_heaviside/"
             "poly_step_w_gaussians/poly_heaviside_w_gaussians: optional "
             "HARD LOWER LIMIT (um) on the step-location parameter, independent of "
             "--step-loc-prior-mean/--step-loc-prior-std -- with no normal prior this "
             "makes it ~ Uniform(step_loc_min, step_loc_max) instead of the full fit "
             "wavelength range; with a normal prior it truncates it. Always "
             "additionally clamped to the fit's actual wavelength range. Default: not "
             "set (the fit's wav_min).",
    )
    parser.add_argument(
        "--step-loc-max", type=float, default=None,
        help="Only used when --model=double_step/poly_step/poly_heaviside/"
             "poly_step_w_gaussians/poly_heaviside_w_gaussians: optional "
             "HARD UPPER LIMIT (um) on the step-location parameter -- see "
             "--step-loc-min. Default: not set (the fit's wav_max).",
    )
    parser.add_argument(
        "--sigma-mode", choices=SIGMA_MODES, default=SIGMA_MODE_DEFAULT,
        help="What sigma the likelihood uses -- see module docstring's 'Sigma modes'. "
             f"Default '{SIGMA_MODE_DEFAULT}'.",
    )
    parser.add_argument(
        "--target-snr", type=float, default=TARGET_SNR_DEFAULT,
        help="Only used when --sigma-mode=constant-snr: sigma(wav) = |data(wav)| / this "
             f"value, a fixed RELATIVE uncertainty at every wavelength (sigma scales with "
             f"the local data value). Default {TARGET_SNR_DEFAULT:g}. No universally "
             "correct value -- see --compare-sigma-modes.",
    )
    parser.add_argument(
        "--n-repeat", type=float, default=N_REPEAT_DEFAULT,
        help="Only used when --sigma-mode=noise-model: sigma(wav) = sigma_real(wav) / "
             "sqrt(this value) -- as if this many independent 10-hour observations were "
             "coadded. Default: not set, which auto-solves for the smallest N via "
             "--min-snr instead (see resolve_n_repeat in the module docstring). Pass a "
             "fixed value here to override the auto solve entirely (e.g. --n-repeat 1 "
             "for the real unscaled single-observation noise).",
    )
    parser.add_argument(
        "--min-snr", type=float, default=MIN_SNR_DEFAULT,
        help="Only used when --sigma-mode=noise-model and --n-repeat is NOT given: "
             f"auto-solves for the smallest N (reported as n_repeat_used, plotted in the "
             f"diagnostics) such that the native SNR AT --min-snr-wav reaches at least "
             f"this value after N-fold coaddition. Default {MIN_SNR_DEFAULT:g}.",
    )
    parser.add_argument(
        "--min-snr-wav", type=float, default=MIN_SNR_WAV_DEFAULT,
        help="Only used when --sigma-mode=noise-model and --n-repeat is NOT given: the "
             f"reference wavelength (um, snapped to the nearest grid pixel) --min-snr is "
             f"enforced at -- see resolve_n_repeat in the module docstring for why this "
             f"is anchored to one wavelength rather than the worst pixel across the "
             f"whole range (the deep-blue edge is near-unobservable and would force an "
             f"enormous N). Default {MIN_SNR_WAV_DEFAULT:g}.",
    )
    parser.add_argument(
        "--wav-min", type=float, default=None,
        help="Restrict the fit to wav >= this value (um). Default: use the full "
             "simulated wavelength range.",
    )
    parser.add_argument(
        "--wav-max", type=float, default=None,
        help="Restrict the fit to wav <= this value (um). Default: use the full "
             "simulated wavelength range.",
    )
    parser.add_argument(
        "--compare-sigma-modes", action="store_true",
        help="Instead of the normal single-sigma-mode fit/grid run, fit ONE representative "
             "spectrum under all three sigma modes side by side (using --target-snr/"
             "--n-repeat as relevant) and plot/tabulate the comparison. Overrides "
             "--run-full-grid.",
    )
    parser.add_argument(
        "--compute-loo", action="store_true",
        help="Also compute PSIS-LOO and WAIC (via arviz) from the pointwise log-likelihood "
             "over each fit's posterior -- see module docstring's 'Model comparison metrics'. "
             "AIC/BIC/logZ are always computed (essentially free); this is opt-in because it "
             "costs one extra model evaluation per posterior sample (a few thousand per fit) "
             "-- cheap for --compare-sigma-modes or the default single-example run, but adds "
             "real time across a --run-full-grid of hundreds of points.",
    )
    parser.add_argument("--data-dir", type=str, default=None,
                          help="Override the default output directory to load from.")
    parser.add_argument("--out-dir", type=str, default=None,
                          help=f"Override where the table/plots are written. Defaults to "
                               f"{VRE_FIT_OUT_DIR}.")
    args = parser.parse_args()
    main(source=args.source, rotation_mode=args.rotation_mode, variant=args.variant,
         quantity=args.quantity, data_dir=args.data_dir, out_dir=args.out_dir,
         n_live=args.n_live, dlogz=args.dlogz, texp_hr=args.texp_hr,
         run_full_grid=args.run_full_grid, max_fits=args.max_fits, n_examples=args.n_examples,
         n_workers=args.n_workers, seed=args.seed, model_name=args.model,
         sigma_mode=args.sigma_mode, target_snr=args.target_snr,
         n_repeat=args.n_repeat, min_snr=args.min_snr, min_snr_wav=args.min_snr_wav,
         compare_modes=args.compare_sigma_modes, compute_loo=args.compute_loo,
         surface_model=args.surface_model, poly_order=args.poly_order,
         wav_min=args.wav_min, wav_max=args.wav_max,
         step_loc_prior_mean=args.step_loc_prior_mean,
         step_loc_prior_std=args.step_loc_prior_std, step_loc_min=args.step_loc_min,
         step_loc_max=args.step_loc_max)
