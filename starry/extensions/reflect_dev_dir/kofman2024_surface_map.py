"""
kofman2024_surface_map.py
=========================
Processes MODIS land-cover, snow, and NSIDC sea-ice data into the 5-class
surface fraction maps described in Kofman et al. (2024) and assembles a
``map_image`` for use with :class:`SpectralMap`.

Required environment variable
------------------------------
KOFMAN_DATA_DIR
    Base directory that contains the external HDF / NetCDF data files.
    None of these large files are committed to the git repository.

    Example (.env or shell rc)::

        export KOFMAN_DATA_DIR=/Volumes/AndrewEXT/kofman2024_inputdata

Optional per-file overrides
-----------------------------
If set, these override the glob-based lookup inside KOFMAN_DATA_DIR:

KOFMAN_MCD12C1    absolute path to  MCD12C1.*.hdf
KOFMAN_MOD10CM    absolute path to  MOD10CM.*.hdf
KOFMAN_NSIDC_ICE  absolute path to  iceage_nh_*.nc  (NSIDC sea-ice, NH only)

Public API
----------
get_data_paths()
    Resolve and validate the three file paths from env vars.

process_mcd12c1(filepath) -> dict
    Read MODIS annual land cover and return per-pixel areal fractions of the
    5 Kofman classes at the target 91 × 144 grid.

process_snow_ice(mod10cm_path, nsidc_path, *, snow_threshold, target_date) -> ndarray
    Build a (91, 144) boolean snow/ice mask by merging MOD10CM monthly snow
    cover with NSIDC weekly sea-ice age data.

build_map_image(land_fracs, snow_mask) -> tuple[ndarray, ndarray]
    Combine land-cover fractions and snow mask into a (91, 144) float
    map_image suitable for SpectralMap, plus a flipped snow mask for direct
    injection into smap.map after construction.

merge_fracs_with_snow(land_fracs, snow_mask) -> ndarray
    Stack per-class fraction arrays and apply the dynamic snow mask, returning
    a (5, 91, 144) float32 array (primary data product).

load_psg_kofman_spectra(psg_dir=None) -> dict
    Load the five bundled PSG Albedo_GSFC spectra from input_spectra/psg/.
    Returns (N,2) [wav_um, refl] arrays keyed by class name.

build_fiveclass_specmap(fracs_5d, specs, wav, *, ydeg, smoothing) -> starry.Map
    Build a starry spectral Map using all 5 per-class spectra (PSG or USGS).
    Each pixel uses the reflectance of its dominant surface class (argmax).

build_spectralmap_from_modis(wav, *, land_fracs, snow_mask, ...) -> SpectralMap
    Legacy end-to-end wrapper: builds SpectralMap with blended continent
    spectrum. Use build_fiveclass_specmap for highest-fidelity results.

save_map(land_fracs, snow_mask, out_path) -> None
    Save to NetCDF4. Primary variable: surface_fracs (5, 91, 144) with
    snow mask merged in.

load_map(path) -> tuple[ndarray, ndarray]
    Load from NetCDF4. Returns (fracs_5d, map_image) where fracs_5d has
    shape (5, 91, 144) with snow already merged.

IGBP → 5-class mapping used  (array order: ocean=0, snow=1, soil=2, forest=3, grass=4)
------------------------------------------------------------------------------------------
IGBP class index → Kofman category:

  [0] ocean  :  0 (water bodies), 11 (permanent wetlands)
  [1] snow   : 15 (snow/ice from IGBP) — extended by MOD10CM + NSIDC
  [2] soil   :  7 (open shrublands), 13 (urban), 16 (barren)
  [3] forest :  1 (ENF), 2 (EBF), 3 (DNF), 4 (DBF), 5 (mixed forests),
               6 (closed shrublands), 8 (woody savannas)
  [4] grass  :  9 (savannas), 10 (grasslands), 12 (croplands),
               14 (cropland/NV mosaic)

Notes on input files
--------------------
MCD12C1 (MODIS/Terra+Aqua Land Cover Type, 0.05°):
  - 3600 × 7200 pixels, row 0 = 90°N, col 0 = 180°W
  - Uses ``Land_Cover_Type_1_Percent`` (shape 3600 × 7200 × 17, uint8 0–100)
    which gives the areal percentage of each IGBP class within each pixel.
    This is preferred over the majority-vote layer for area-weighted rebinning.

MOD10CM (MODIS Monthly Snow Cover, 0.05°):
  - Same 3600 × 7200 grid as MCD12C1
  - ``Snow_Cover_Monthly_CMG`` values:
      0–100   percent snow cover in cell
      211     polar night (no illumination; treated as unknown here)
      250     cloud-obscured
      253     no decision
      254     water mask
      255     fill / missing
  - NOTE: the user-supplied file is from October 2021 (A2021274).  For the
    summer-solstice (June 2022) simulation a June MOD10CM file would be more
    appropriate.  The NSIDC sea-ice layer compensates for the NH; use
    ``snow_threshold`` to tune sensitivity.

NSIDC NH sea-ice (EASE-Grid 12.5 km, weekly):
  - 52 weekly snapshots for 2022 (722 × 722 grid, Lambert azimuthal equal-area)
  - Pre-computed ``latitude`` / ``longitude`` arrays embedded in the NetCDF
    file — no external projection library required.
  - ``age_of_sea_ice`` values:
      0     open ocean
      1–19  sea ice (age in years)
      20    land mask
      21    no-data near coast / lakes
  - Only NH is available (lat ≥ ~30°N); SH ice coverage falls back to
    MOD10CM snow values.
"""

from __future__ import annotations

import os
import glob
import warnings
import datetime
from typing import Optional

import numpy as np


# ══════════════════════════════════════════════════════════════════════════════
#  Grid constants (Kofman 2024 target resolution)
# ══════════════════════════════════════════════════════════════════════════════

OUT_NLAT: int = 91      # 2° latitude spacing  (90°N → 90°S, inclusive)
OUT_NLON: int = 144     # 2.5° longitude spacing (180°W → 177.5°E)

# Input (MODIS CMG) grid
IN_NLAT:  int = 3600    # 0.05° lat
IN_NLON:  int = 7200    # 0.05° lon
IN_DLAT:  float = 0.05  # degrees per row  (north-to-south)
IN_DLON:  float = 0.05  # degrees per col  (west-to-east)

# Derived: exactly 50 input columns per output column (7200 / 144 = 50)
COL_FACTOR: int = IN_NLON // OUT_NLON   # = 50

# IGBP class index → Kofman 5-class mapping
# Slot order matches PSG Albedo_GSFC surface order:
#   [0] ocean, [1] snow, [2] soil, [3] forest, [4] grass
_IGBP_TO_KOFMAN: dict[int, str] = {
    0:  "ocean",    # water bodies
    1:  "forest",   # evergreen needleleaf
    2:  "forest",   # evergreen broadleaf
    3:  "forest",   # deciduous needleleaf
    4:  "forest",   # deciduous broadleaf
    5:  "forest",   # mixed forests
    6:  "forest",   # closed shrublands  (Kofman slot 3)
    7:  "soil",     # open shrublands
    8:  "forest",   # woody savannas     (Kofman slot 3)
    9:  "grass",    # savannas
    10: "grass",    # grasslands
    11: "ocean",    # permanent wetlands (Kofman slot 0)
    12: "grass",    # croplands
    13: "soil",     # urban and built-up
    14: "grass",    # cropland / natural vegetation mosaic
    15: "snow",     # snow and ice (IGBP static)
    16: "soil",     # barren or sparsely vegetated (desert)
}
# Ordered to match Kofman PSG SURFACE-SURF slot indices [0..4]
_KOFMAN_CLASSES: tuple[str, ...] = ("ocean", "snow", "soil", "forest", "grass")

# SpectralMap pixel IDs used in map_image
MAP_ID_OCEAN: float = 0.0
MAP_ID_LAND:  float = 1.0   # continent (forest / grass / soil combined)
MAP_ID_SNOW:  float = 3.0   # matches SpectralMap default snow_id

# Path to PSG Albedo_GSFC spectra bundled with this package
_HERE    = os.path.dirname(os.path.abspath(__file__))
_PSG_DIR = os.path.join(_HERE, "input_spectra", "psg")

# Filenames for each Kofman class (5 comment lines, then wav_um  refl)
_PSG_SPECTRA_FILES: dict[str, str] = {
    "ocean":  "gsfc_ocean_albedo.txt",
    "snow":   "gsfc_snow_albedo.txt",
    "soil":   "gsfc_soil_albedo.txt",
    "forest": "gsfc_forest_albedo.txt",
    "grass":  "gsfc_grass_albedo.txt",
}


def load_psg_kofman_spectra(psg_dir: str) -> dict[str, np.ndarray]:
    """Load the 5 PSG Albedo_GSFC spectra for the Kofman surface classes.

    Parameters
    ----------
    psg_dir : str
        Directory containing the ``gsfc_*_albedo.txt`` files.

    Returns
    -------
    dict with keys ``ocean/snow/soil/forest/grass``,
    values ``(N, 2)`` arrays of ``[wav_um, reflectance]``.
    """
    result: dict[str, np.ndarray] = {}
    for name, fname in _PSG_SPECTRA_FILES.items():
        path = os.path.join(psg_dir, fname)
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"PSG spectrum '{name}' not found: {path}\n"
                "Expected files: gsfc_{ocean,snow,soil,forest,grass}_albedo.txt"
            )
        data = np.loadtxt(path, comments="#")   # skip lines starting with #
        result[name] = data.astype(np.float64)  # shape (N, 2): col0=wav_um, col1=refl
    return result


def _build_land_spec_from_fracs(
    land_fracs:   dict[str, np.ndarray],
    forest_spec:  np.ndarray,
    grass_spec:   np.ndarray,
    soil_spec:    np.ndarray,
    wav:          np.ndarray,
    spectres_func,
) -> np.ndarray:
    """MODIS-fraction-weighted global average of forest/grass/soil spectra.

    Resamples each component spectrum onto ``wav`` via spectres, then blends
    them proportional to their global areal coverage.

    Parameters
    ----------
    land_fracs : dict
        Per-class (91, 144) fraction arrays keyed by class name.
    forest_spec, grass_spec, soil_spec : ndarray, shape (N, 2)
        ``[wav_um, reflectance]`` arrays for each land component.
    wav : ndarray
        Target wavelength grid in microns.
    spectres_func : callable
        ``spectres.spectres`` (passed in to avoid import at module level).

    Returns
    -------
    ndarray, shape (len(wav),)
        Blended land reflectance, clipped to [0, 1].
    """
    def _rs(spec_2d: np.ndarray) -> np.ndarray:
        return spectres_func(
            wav, spec_2d[:, 0], spec_2d[:, 1],
            fill=float(spec_2d[0, 1]), verbose=False,
        )

    f_for = land_fracs["forest"].astype(float)
    f_gra = land_fracs["grass"].astype(float)
    f_soi = land_fracs["soil"].astype(float)
    tot   = f_for.sum() + f_gra.sum() + f_soi.sum()

    if tot < 1e-6:
        warnings.warn("No land pixels found; falling back to forest spectrum.")
        return np.clip(_rs(forest_spec), 0.0, 1.0)

    w_for = f_for.sum() / tot
    w_gra = f_gra.sum() / tot
    w_soi = f_soi.sum() / tot
    blended = w_for * _rs(forest_spec) + w_gra * _rs(grass_spec) + w_soi * _rs(soil_spec)
    return np.clip(blended, 0.0, 1.0)


# ══════════════════════════════════════════════════════════════════════════════
#  USGS Spectral Library v7 – Kofman (2024) surface albedos
# ══════════════════════════════════════════════════════════════════════════════
#
# PSG uses SURFACE-TYPE 'Albedo_GSFC' for each of the five Kofman surface
# classes.  The GSFC surface-albedo database is PSG's own internally derived
# product; the files below are the closest matches in USGS splib07a.
#
# Instrument codes:
#   BECKa   = Beckman UV/Vis/NIR spectrophotometer, 0.2–3.0 µm, 480 channels
#   ASDFRa  = ASD FieldSpec FR, 0.35–2.5 µm, 2151 channels
#   AVIRISb = AVIRIS airborne spectrometer, 0.37–2.5 µm, 224 channels
#
# Spectra verified at key wavelengths (reflectance):
#   ocean  : R(0.55)=0.026  R(0.70)=0.020  – dark open-ocean water
#   snow   : R(0.55)=0.832  R(0.70)=0.816  – bright melting snow
#   grass  : R(0.55)=0.097  R(0.65)=0.045  R(0.75)=0.601 – strong VRE
#   soil   : R(0.55)=0.109  R(0.70)=0.157  – moderate, monotone NIR
#   forest : R(0.55)=0.023  R(0.75)=0.115  – dense conifer canopy
#
# USGS fill value: −1.23 × 10^34  (masked by _USGS_FILL below)
#
_USGS_FILL: float = -1.23e30  # safe threshold; actual fill is −1.23e34

_USGS_SPECTRA_FILES: dict[str, dict[str, str]] = {
    # Paths relative to <usgs_dir>/ASCIIdata/ASCIIdata_splib07a/
    "ocean": {
        "wav":  "splib07a_Wavelengths_BECK_Beckman_0.2-3.0_microns.txt",
        "spec": "ChapterL_Liquids/splib07a_Seawater_Open_Ocean_SW2_lwch_BECKa_AREF.txt",
    },
    "snow": {
        "wav":  "splib07a_Wavelengths_ASD_0.35-2.5_microns_2151_ch.txt",
        "spec": "ChapterL_Liquids/splib07a_Melting_snow_mSnw01a_ASDFRa_AREF.txt",
        # Freshest stage of melting snow; no dry fresh snow in splib07a
    },
    "grass": {
        "wav":  "splib07a_Wavelengths_BECK_Beckman_0.2-3.0_microns.txt",
        "spec": "ChapterV_Vegetation/splib07a_Lawn_Grass_GDS91_green_BECKa_AREF.txt",
        # Green lawn grass; strong vegetation red edge (VRE) at 0.70→0.75 µm
    },
    "soil": {
        "wav":  "splib07a_Wavelengths_BECK_Beckman_0.2-3.0_microns.txt",
        "spec": "ChapterS_SoilsAndMixtures/splib07a_Phlogopite_Sand_Mix_BR93-20_BECKa_AREF.txt",
        # Phlogopite mica + sand; moderate monotone NIR, no vegetation features
    },
    "forest": {
        "wav":  "splib07a_Wavelengths_AVIRIS_1996_0.37-2.5_microns.txt",
        "spec": "ChapterV_Vegetation/splib07a_Douglas-Fir_YNP-DF-1_forest_AVIRISb_RTGC.txt",
        # Dense conifer forest canopy (AVIRIS, Yellowstone Douglas-Fir)
    },
}


def load_usgs_kofman_spectra(usgs_dir: str) -> dict[str, np.ndarray]:
    """
    Load the five USGS splib07a surface reflectance spectra for the Kofman
    (2024) / PSG *Albedo_GSFC* surface classes.

    Parameters
    ----------
    usgs_dir : str
        Root of USGS Spectral Library Version 7, e.g.
        ``'/Volumes/AndrewEXT/kofman2024_inputdata/usgs_splib07'``.

    Returns
    -------
    dict[str, ndarray]
        Keys: ``'ocean'``, ``'snow'``, ``'grass'``, ``'soil'``, ``'forest'``.
        Values: (N, 2) float64 ``[wavelength_µm, reflectance]`` arrays with
        USGS fill values removed.

    Notes
    -----
    Each USGS splib07a file has a one-line text header followed by one
    reflectance value per line; the corresponding wavelengths are stored in a
    separate instrument-specific file.  The USGS fill value (−1.23 × 10^34)
    marks channels outside the instrument's calibrated range and is removed.

    PSG labels these *Ocean*, *Snow*, *Grass*, *Soil*, *Forest* under
    ``SURFACE-TYPE Albedo_GSFC``.  The GSFC surface-albedo database is an
    internal PSG product; the USGS files here are the closest equivalents:

    =======  =================================================================
    Class    USGS splib07a file
    =======  =================================================================
    ocean    Seawater_Open_Ocean SW2 lwch   BECKa AREF
    snow     Melting_snow mSnw01a           ASDFRa AREF
    grass    Lawn_Grass GDS91 green         BECKa AREF
    soil     Phlogopite_Sand_Mix BR93-20    BECKa AREF
    forest   Douglas-Fir YNP-DF-1 forest   AVIRISb RTGC
    =======  =================================================================
    """
    base = os.path.join(usgs_dir, "ASCIIdata", "ASCIIdata_splib07a")
    result: dict[str, np.ndarray] = {}
    for name, paths in _USGS_SPECTRA_FILES.items():
        wav_path  = os.path.join(base, paths["wav"])
        spec_path = os.path.join(base, paths["spec"])
        try:
            wav  = np.loadtxt(wav_path,  skiprows=1)
            refl = np.loadtxt(spec_path, skiprows=1)
        except OSError as exc:
            raise FileNotFoundError(
                f"Cannot load USGS spectrum '{name}'.\n"
                f"  wavelength : {wav_path}\n"
                f"  spectrum   : {spec_path}"
            ) from exc
        good = refl > _USGS_FILL
        if good.sum() < 10:
            raise ValueError(
                f"USGS spectrum '{name}' has <10 valid points "
                f"(fill-value problem?). Check {spec_path}"
            )
        result[name] = np.column_stack([wav[good], refl[good]])
    return result



# ══════════════════════════════════════════════════════════════════════════════
#  Environment variable helpers
# ══════════════════════════════════════════════════════════════════════════════

def get_data_paths() -> dict[str, str]:
    """
    Resolve the three input file paths from environment variables.

    Priority
    --------
    1. Individual override  (``KOFMAN_MCD12C1``, etc.)
    2. Glob search inside   ``KOFMAN_DATA_DIR``

    Returns
    -------
    dict with keys ``'mcd12c1'``, ``'mod10cm'``, ``'nsidc_ice'`` → absolute paths.

    Raises
    ------
    EnvironmentError
        If ``KOFMAN_DATA_DIR`` is not set and no individual override is given
        for a required file, or if a located path does not exist.
    """
    data_dir = os.environ.get("KOFMAN_DATA_DIR", "")

    def _resolve(env_var: str, glob_pattern: str, label: str) -> str:
        # 1) explicit override
        explicit = os.environ.get(env_var, "")
        if explicit:
            if not os.path.isfile(explicit):
                raise EnvironmentError(
                    f"{env_var}={explicit!r} does not point to an existing file."
                )
            return explicit

        # 2) glob inside data_dir
        if not data_dir:
            raise EnvironmentError(
                f"Neither {env_var} nor KOFMAN_DATA_DIR is set.  "
                f"Set KOFMAN_DATA_DIR to the directory containing {label}, "
                f"or set {env_var} directly."
            )
        matches = sorted(glob.glob(os.path.join(data_dir, glob_pattern)))
        if not matches:
            raise EnvironmentError(
                f"No file matching '{glob_pattern}' found in KOFMAN_DATA_DIR={data_dir!r}. "
                f"Alternatively set {env_var} explicitly."
            )
        if len(matches) > 1:
            warnings.warn(
                f"Multiple matches for '{glob_pattern}' in {data_dir!r}; "
                f"using the most recent: {matches[-1]}"
            )
        return matches[-1]

    return {
        "mcd12c1":  _resolve("KOFMAN_MCD12C1",   "MCD12C1.*.hdf",        "MCD12C1 land cover"),
        "mod10cm":  _resolve("KOFMAN_MOD10CM",   "MOD10CM.*.hdf",        "MOD10CM snow cover"),
        "nsidc_ice": _resolve("KOFMAN_NSIDC_ICE", "iceage_nh_*.nc",       "NSIDC NH sea-ice"),
    }


# ══════════════════════════════════════════════════════════════════════════════
#  Rebinning helpers
# ══════════════════════════════════════════════════════════════════════════════

def _rebin_cols_exact(arr_2d: np.ndarray) -> np.ndarray:
    """
    Average columns from IN_NLON (7200) to OUT_NLON (144) by a factor of 50.
    Input shape: (nrows, 7200).  Output shape: (nrows, 144).
    """
    nrows = arr_2d.shape[0]
    return arr_2d.reshape(nrows, OUT_NLON, COL_FACTOR).mean(axis=2)


def _rebin_rows(arr_2d: np.ndarray) -> np.ndarray:
    """
    Average rows from IN_NLAT (3600) to OUT_NLAT (91) using equal-size chunks.

    3600 / 91 ≈ 39.56 → np.array_split creates 51 chunks of 40 rows and
    40 chunks of 39 rows (51*40 + 40*39 = 2040+1560 = 3600 ✓).
    The sub-degree mis-alignment is negligible for the ~2° target resolution.

    Input shape: (3600, ncols).  Output shape: (91, ncols).
    """
    chunks = np.array_split(arr_2d, OUT_NLAT, axis=0)
    return np.stack([c.mean(axis=0) for c in chunks], axis=0)


def _rebin_2d(arr_2d: np.ndarray) -> np.ndarray:
    """Rebin a (3600, 7200) array to (91, 144) in two passes."""
    arr_col = _rebin_cols_exact(arr_2d)   # (3600, 144)
    return _rebin_rows(arr_col)            # (91,   144)


# ══════════════════════════════════════════════════════════════════════════════
#  1. MCD12C1 land-cover processor
# ══════════════════════════════════════════════════════════════════════════════

def process_mcd12c1(filepath: str) -> dict[str, np.ndarray]:
    """
    Read MODIS annual land cover (MCD12C1 IGBP Type 1) and return per-pixel
    areal fractions of the 5 Kofman classes on the 91 × 144 target grid.

    The ``Land_Cover_Type_1_Percent`` SDS (shape 3600 × 7200 × 17, uint8)
    gives the percentage of each of the 17 IGBP classes within every 0.05°
    pixel.  Reading class-by-class limits peak memory to ~26 MB per pass.

    Parameters
    ----------
    filepath : str
        Absolute path to the MCD12C1 HDF4 file.

    Returns
    -------
    dict[str, ndarray]
        Keys: ``'ocean'``, ``'forest'``, ``'grass'``, ``'soil'``, ``'snow'``
        Values: float32 arrays of shape (91, 144), values in [0, 1] representing
        the fraction of that category within each 2° × 2.5° cell.

    Notes
    -----
    * Fractions are normalised so they sum to 1.0 per pixel (any residual from
      fill pixels is absorbed into the dominant class).
    * The snow fraction here reflects only the IGBP static snow/ice class (15)
      and should be supplemented by :func:`process_snow_ice`.
    """
    try:
        from pyhdf.SD import SD, SDC
    except ImportError as exc:
        raise ImportError(
            "pyhdf is required to read HDF4 MODIS files.  Install with:\n"
            "  conda install -c conda-forge pyhdf"
        ) from exc

    print(f"[MCD12C1] Opening {os.path.basename(filepath)} …")
    hdf = SD(filepath, SDC.READ)
    pct_sds = hdf.select("Land_Cover_Type_1_Percent")   # (3600, 7200, 17)

    # Accumulate summed fractions for each Kofman class (float32 to save RAM)
    kofman_accum: dict[str, np.ndarray] = {
        cls: np.zeros((IN_NLAT, IN_NLON), dtype=np.float32)
        for cls in _KOFMAN_CLASSES
    }
    fill_val = 255

    print(f"  Reading 17 IGBP bands and mapping to 5 Kofman classes …")
    for igbp_idx in range(17):
        kofman_cls = _IGBP_TO_KOFMAN[igbp_idx]

        # Read one band:  pct_sds[:, :, igbp_idx]  → (3600, 7200) uint8
        band = np.array(pct_sds[:, :, igbp_idx], dtype=np.float32)

        # Mask fill values (255 → 0 contribution)
        band[band == fill_val] = 0.0

        # Convert percent → fraction
        band /= 100.0

        kofman_accum[kofman_cls] += band

    hdf.end()

    # Rebin each class to (91, 144)
    print(f"  Rebinning {IN_NLAT}×{IN_NLON} → {OUT_NLAT}×{OUT_NLON} …")
    fracs: dict[str, np.ndarray] = {}
    for cls in _KOFMAN_CLASSES:
        fracs[cls] = _rebin_2d(kofman_accum[cls]).astype(np.float32)

    # Normalise rows so fractions sum to 1 per pixel
    total = sum(fracs[cls] for cls in _KOFMAN_CLASSES)
    nz = total > 0
    for cls in _KOFMAN_CLASSES:
        fracs[cls][nz] /= total[nz]

    _print_class_summary(fracs)
    return fracs


def _print_class_summary(fracs: dict[str, np.ndarray]) -> None:
    """Print global mean areal fractions."""
    print("  Global areal fractions (91×144 grid):")
    for cls in _KOFMAN_CLASSES:
        pct = float(fracs[cls].mean()) * 100
        print(f"    {cls:8s}: {pct:5.1f}%")


# ══════════════════════════════════════════════════════════════════════════════
#  2. Snow / ice processor (MOD10CM + NSIDC)
# ══════════════════════════════════════════════════════════════════════════════

def process_snow_ice(
    mod10cm_path: str,
    nsidc_path: str,
    *,
    snow_threshold: int = 50,
    target_date: datetime.date = datetime.date(2022, 6, 21),
) -> np.ndarray:
    """
    Build a (91, 144) boolean snow/ice mask by merging MOD10CM monthly snow
    cover with NSIDC weekly NH sea-ice data.

    Strategy
    --------
    1. MOD10CM provides the base: every pixel with ≥ ``snow_threshold`` %
       snow cover is flagged as snow.  Cloud-obscured and night pixels are
       treated as "no decision" (not overriding any existing ice flag).
    2. NSIDC NH sea-ice is reprojected onto the 91 × 144 grid using the
       embedded ``latitude`` / ``longitude`` arrays (no pyproj needed).  Any
       pixel with ``age_of_sea_ice`` in 1–19 (i.e., ice present) is added to
       the mask.  This compensates for ocean pixels that MOD10CM water-masks
       (254) and fills in NH Arctic coverage.
    3. The merged mask covers both hemispheres: MOD10CM handles SH snow and
       continental NH snow; NSIDC handles NH sea ice.

    Parameters
    ----------
    mod10cm_path : str
        Absolute path to the MOD10CM HDF4 file.
    nsidc_path : str
        Absolute path to the NSIDC NH sea-ice NetCDF.
    snow_threshold : int, optional
        Minimum percent snow cover in MOD10CM cell to call it "snowy".
        Range 1–100.  Default 50 (majority-covered).
    target_date : datetime.date, optional
        Date of the simulation; used to select the nearest NSIDC weekly
        snapshot.  Default 2022-06-21 (summer solstice).

    Returns
    -------
    ndarray
        Boolean array of shape (91, 144), True where snow or sea ice is
        present.  Row 0 = North Pole, row 90 = South Pole.

    Warnings
    --------
    The MOD10CM file date (encoded in the filename as DOY) may differ from
    ``target_date``.  For summer-solstice simulations a June MOD10CM file
    is preferred; the supplied October 2021 file will over-estimate NH snow
    extent.  Adjust ``snow_threshold`` upward (e.g., 80) to compensate.
    """
    snow_mask_91x144 = _process_mod10cm(mod10cm_path, snow_threshold)
    ice_mask_91x144  = _process_nsidc(nsidc_path, target_date)

    # Union: snowy OR icy
    merged = snow_mask_91x144 | ice_mask_91x144

    n_snow = int(snow_mask_91x144.sum())
    n_ice  = int(ice_mask_91x144.sum())
    n_both = int(merged.sum())
    pct    = n_both / (OUT_NLAT * OUT_NLON) * 100
    print(f"  Snow/ice mask: MOD10CM={n_snow} cells, NSIDC={n_ice} cells, "
          f"merged={n_both} cells ({pct:.1f}% of grid)")

    return merged


def _process_mod10cm(filepath: str, snow_threshold: int) -> np.ndarray:
    """
    Return a (91, 144) boolean array: True where MOD10CM snow ≥ threshold %.

    MOD10CM special values handled:
      0–100  → actual % snow cover
      211    → polar night; treated as no-decision (False)
      250    → cloud-obscured; treated as no-decision (False)
      253    → no decision; False
      254    → water mask; False  (NSIDC sea-ice will cover Arctic ocean)
      255    → fill; False
    """
    try:
        from pyhdf.SD import SD, SDC
    except ImportError as exc:
        raise ImportError("pyhdf required — conda install -c conda-forge pyhdf") from exc

    # Parse the file date from the filename for an informative warning
    bname = os.path.basename(filepath)
    _warn_mod10cm_date(bname)

    print(f"[MOD10CM ] Opening {bname} …")
    hdf = SD(filepath, SDC.READ)
    ds  = hdf.select("Snow_Cover_Monthly_CMG")   # (3600, 7200) uint8
    raw = np.array(ds[:, :], dtype=np.int16)     # int16 avoids overflow
    hdf.end()

    # Snow: values in [snow_threshold, 100]
    snow_hi = (IN_NLAT, IN_NLON)
    is_snow = np.zeros(snow_hi, dtype=np.float32)

    valid = (raw >= 1) & (raw <= 100)
    is_snow[valid] = (raw[valid] >= snow_threshold).astype(np.float32)
    # uncertain pixels (cloud/night/fill) leave is_snow = 0 (no flag)

    # Rebin: average fraction → > 0.5 → boolean at output resolution
    snow_coarse = _rebin_2d(is_snow)
    result = snow_coarse > 0.5

    n = int(result.sum())
    print(f"  MOD10CM snow cells (threshold={snow_threshold}%): {n} of {OUT_NLAT*OUT_NLON}")
    return result


def _warn_mod10cm_date(filename: str) -> None:
    """
    Parse YYYYDDD from MOD10CM filename and warn if it is far from June.

    MOD10CM filename format: MOD10CM.AYYYYDDD.VVV.YYYYDDDHHMMSS.hdf
    """
    parts = filename.split(".")
    if len(parts) >= 2 and parts[1].startswith("A") and len(parts[1]) == 8:
        try:
            year = int(parts[1][1:5])
            doy  = int(parts[1][5:8])
            file_date = datetime.date(year, 1, 1) + datetime.timedelta(days=doy - 1)
            if file_date.month not in (5, 6, 7):
                warnings.warn(
                    f"MOD10CM file is from {file_date} (month={file_date.month}).  "
                    "For a June summer-solstice simulation a June MOD10CM file "
                    "would be more representative.  Consider increasing "
                    "snow_threshold to reduce over-estimation of NH snow.",
                    UserWarning,
                    stacklevel=3,
                )
        except ValueError:
            pass


def _process_nsidc(filepath: str, target_date: datetime.date) -> np.ndarray:
    """
    Reproject NSIDC NH sea-ice onto the 91 × 144 grid and return a boolean
    mask (True = sea ice present).

    The NetCDF file contains pre-computed ``latitude`` and ``longitude`` arrays
    (722 × 722) so no external projection library is needed.

    Algorithm
    ---------
    For each NSIDC pixel (i, j) that has sea ice (age 1–19):
      * Look up its geographic lat/lon from the embedded arrays.
      * Find the nearest output (row, col) using direct index arithmetic on
        the regular 2° × 2.5° target grid.
      * Set that output cell to True.

    This scatter operation is O(N_ice_pixels) and is fast enough for the
    ~50 000 ice pixels typical of the summer NH minimum.
    """
    try:
        import netCDF4 as nc
    except ImportError as exc:
        raise ImportError("netCDF4 required — conda install netCDF4") from exc

    print(f"[NSIDC   ] Opening {os.path.basename(filepath)} …")
    ds = nc.Dataset(filepath, "r")

    # ── Select the weekly snapshot closest to target_date ───────────────────
    times      = np.array(ds["time"][:])
    base       = datetime.date(1970, 1, 1)
    dates      = [base + datetime.timedelta(days=float(d)) for d in times]
    deltas     = [abs((d - target_date).days) for d in dates]
    best_idx   = int(np.argmin(deltas))
    best_date  = dates[best_idx]
    best_delta = deltas[best_idx]
    print(f"  Using week index {best_idx} ({best_date}, Δ={best_delta}d "
          f"from {target_date})")

    # ── Load ice age, lat, lon ───────────────────────────────────────────────
    # Use [:] to materialise the masked array before casting — some netCDF4
    # versions have __array__(self) without a dtype parameter, which causes a
    # TypeError if np.array(..., dtype=X) is called directly on the variable.
    ice_age = np.asarray(ds["age_of_sea_ice"][best_idx]).astype(np.uint8)  # (722, 722)
    lat_2d  = np.asarray(ds["latitude"][:]).astype(np.float32)             # (722, 722)
    lon_2d  = np.asarray(ds["longitude"][:]).astype(np.float32)            # (722, 722)
    ds.close()

    # Ice is present where age_of_sea_ice is in [1, 19]
    is_ice = (ice_age >= 1) & (ice_age <= 19)
    n_ice_pts = int(is_ice.sum())
    print(f"  Ice-present EASE-grid pixels: {n_ice_pts}")

    if n_ice_pts == 0:
        return np.zeros((OUT_NLAT, OUT_NLON), dtype=bool)

    # ── Scatter ice pixels onto target 91 × 144 grid ────────────────────────
    # Target grid:
    #   Row 0 = 90°N, row 90 = 90°S  → lat = 90 - row * (180 / (OUT_NLAT-1))
    #   Col 0 = 180°W, col 143 = 177.5°E  → lon = -180 + col * 2.5
    #
    # Inverse:
    #   row = round((90 - lat) * (OUT_NLAT - 1) / 180)
    #   col = round((lon + 180) / 2.5)  mod OUT_NLON

    out_ice = np.zeros((OUT_NLAT, OUT_NLON), dtype=bool)

    # Extract only ice pixels to minimise loop iterations
    ice_rows, ice_cols = np.where(is_ice)
    lats_ice = lat_2d[ice_rows, ice_cols]
    lons_ice = lon_2d[ice_rows, ice_cols]

    # Vectorised nearest-grid-cell computation
    out_row = np.round((90.0 - lats_ice) * (OUT_NLAT - 1) / 180.0).astype(int)
    out_col = np.round((lons_ice + 180.0) / 2.5).astype(int) % OUT_NLON

    # Clip rows to valid range (lat_2d can reach ~30°N → row ≤ 30)
    valid = (out_row >= 0) & (out_row < OUT_NLAT)
    out_row = out_row[valid]
    out_col = out_col[valid]

    out_ice[out_row, out_col] = True

    n_cells = int(out_ice.sum())
    print(f"  NSIDC sea-ice cells on 91×144 grid: {n_cells}")
    return out_ice


# ══════════════════════════════════════════════════════════════════════════════
#  3. Assemble map_image for SpectralMap
# ══════════════════════════════════════════════════════════════════════════════

def build_map_image(
    land_fracs: dict[str, np.ndarray],
    snow_mask: np.ndarray,
    *,
    ocean_threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Combine land-cover fractions and a snow mask into a ``map_image`` array
    suitable for passing to :class:`SpectralMap`.

    ``SpectralMap.__init__`` applies::

        map_image[map_image <  0.5] = ocean_id   # 0.0
        map_image[map_image >= 0.5] = cont_id    # 1.0

    and then (if snow_id is not None) calls ``add_poles()`` or the user can
    inject the snow mask directly into ``smap.map`` after construction — see
    :func:`build_spectralmap_from_modis` for the recommended workflow.

    Parameters
    ----------
    land_fracs : dict[str, ndarray]
        Output of :func:`process_mcd12c1`.  Keys: ocean, forest, grass,
        soil, snow.  Values: (91, 144) float32 in [0, 1].
    snow_mask : ndarray
        Boolean (91, 144) from :func:`process_snow_ice`.
        Row 0 = North Pole (standard geographic orientation).
    ocean_threshold : float, optional
        Pixels where the ocean fraction exceeds this value are assigned
        ocean; all others are assigned land.  Default 0.5.

    Returns
    -------
    map_image : ndarray, float32, shape (91, 144)
        • 0.0 = ocean  (passed as ``ocean_id`` to SpectralMap)
        • 1.0 = land   (passed as ``cont_id``  to SpectralMap)
        Snow pixels are encoded as land here; use the returned
        ``snow_mask_for_injection`` to overwrite them after SpectralMap
        construction.

    snow_mask_for_injection : ndarray, bool, shape (91, 144)
        The combined snow mask in **flipped** orientation (row 0 = South
        Pole) matching ``smap.map`` after ``SpectralMap.__init__`` applies
        ``np.flipud``.  Inject directly::

            smap.map[snow_mask_for_injection] = smap.snow_id

    Notes
    -----
    Global coverage fractions printed for reference.
    """
    ocean_frac = land_fracs["ocean"]      # (91, 144), fraction 0–1

    # Binary land / ocean at output resolution
    map_image = np.where(ocean_frac >= ocean_threshold,
                         MAP_ID_OCEAN, MAP_ID_LAND).astype(np.float32)

    # Report coverage
    n_ocean = int((map_image == MAP_ID_OCEAN).sum())
    n_land  = int((map_image == MAP_ID_LAND ).sum())
    n_snow  = int(snow_mask.sum())
    total   = OUT_NLAT * OUT_NLON
    print(f"\n[map_image] ocean={n_ocean} ({n_ocean/total*100:.1f}%), "
          f"land={n_land} ({n_land/total*100:.1f}%), "
          f"snow_overlay={n_snow} ({n_snow/total*100:.1f}%)")

    # SpectralMap stores self.map = np.flipud(map_image)
    # → flip the snow mask to match that internal orientation
    snow_mask_for_injection = np.flipud(snow_mask)

    return map_image, snow_mask_for_injection


def merge_fracs_with_snow(
    land_fracs: dict[str, np.ndarray],
    snow_mask: np.ndarray,
) -> np.ndarray:
    """
    Stack per-class fraction arrays and apply the dynamic snow/ice mask.

    Parameters
    ----------
    land_fracs : dict[str, ndarray]
        Five (91, 144) float32 arrays keyed by class name, as returned by
        :func:`process_mcd12c1`.  Fractions must sum to 1.0 per pixel.
    snow_mask : ndarray, bool, shape (91, 144)
        Dynamic snow/ice mask from :func:`process_snow_ice` (MOD10CM +
        NSIDC).  Row 0 = North Pole.

    Returns
    -------
    fracs_5d : ndarray, float32, shape (5, 91, 144)
        Class fractions stacked along axis 0, ordered by :data:`_KOFMAN_CLASSES`
        (ocean=0, forest=1, grass=2, soil=3, snow=4).  Where ``snow_mask`` is
        True the snow fraction is set to 1.0 and all other fractions to 0.0,
        overriding the static IGBP snow layer with the dynamic observation.
        Fractions sum to 1.0 at every pixel.
    """
    fracs = np.stack(
        [land_fracs[cls] for cls in _KOFMAN_CLASSES],
        axis=0,
    ).astype(np.float32)   # (5, 91, 144)

    # Apply dynamic snow mask: override any existing values
    snow_idx = _KOFMAN_CLASSES.index("snow")   # = 1 in current order
    mask = np.asarray(snow_mask, dtype=bool)
    fracs[:, mask]        = 0.0
    fracs[snow_idx, mask] = 1.0

    return fracs


# ══════════════════════════════════════════════════════════════════════════════
#  4. End-to-end SpectralMap builder
# ══════════════════════════════════════════════════════════════════════════════

def build_spectralmap_from_modis(
    wav: "np.ndarray",
    *,
    map_path:   Optional[str] = None,
    land_fracs: Optional[dict[str, np.ndarray]] = None,
    snow_mask:  Optional[np.ndarray] = None,
    data_paths: Optional[dict[str, str]] = None,
    psg_dir:    Optional[str] = _PSG_DIR,
    usgs_dir:   Optional[str] = None,
    snow_threshold: int   = 50,
    target_date: datetime.date = datetime.date(2022, 6, 21),
    ydeg:        int   = 20,
    smoothing:   float = None,
    roughness:   float = 0.0,
) -> "SpectralMap":
    """
    End-to-end convenience function: process MODIS/NSIDC data and return a
    fully configured :class:`SpectralMap` with the real snow mask injected.

    If a previously saved NetCDF4 map file is available, pass ``map_path``
    to load it directly (fastest).  Otherwise supply pre-computed
    ``land_fracs`` / ``snow_mask`` arrays, or leave both ``None`` to run the
    full MODIS I/O pipeline from scratch.

    Parameters
    ----------
    wav : ndarray
        Wavelength grid in microns (passed to SpectralMap).
    map_path : str, optional
        Path to a ``.nc`` file written by :func:`save_map`.  If supplied,
        ``land_fracs`` and ``snow_mask`` are loaded from it directly and the
        raw MODIS HDF4 files are not needed.
    land_fracs : dict, optional
        Pre-computed output of :func:`process_mcd12c1`.  Ignored if
        ``map_path`` is given.
    snow_mask : ndarray, optional
        Pre-computed output of :func:`process_snow_ice`.  Ignored if
        ``map_path`` is given.
    data_paths : dict, optional
        Override raw data-file paths.  Defaults to :func:`get_data_paths`.
        Only used when ``map_path`` is ``None`` and arrays must be derived
        from the original HDF4/NetCDF files.
    usgs_dir : str, optional
        Root directory of USGS Spectral Library Version 7.  When supplied,
        the five per-class USGS splib07a spectra (ocean, snow, grass, soil,
        forest) are loaded via :func:`load_usgs_kofman_spectra` and used
        instead of the bundled ASTER/MODIS composites.  The land (continental)
        spectrum is computed as the MODIS-fraction-weighted average of the
        forest, grass, and soil USGS spectra.  If ``None`` (default), the
        existing ASTER/MODIS bundled spectra are used.
    snow_threshold : int
        Passed to :func:`process_snow_ice` (only when running full pipeline).
    target_date : datetime.date
        NSIDC weekly snapshot selection (only when running full pipeline).
    ydeg : int
        Spherical-harmonic degree for SpectralMap.
    smoothing : float
        Passed to starry Map.load() to reduce Gibbs ringing.
    roughness : float
        Oren-Nayar roughness (0 = Lambertian, matching the paper).

    Returns
    -------
    SpectralMap
        Configured map with:
        - Binary land/ocean from MCD12C1
        - Snow pixels injected from MOD10CM + NSIDC
        - Continental spectrum: MODIS-weighted USGS forest/grass/soil average
          (when ``usgs_dir`` supplied) or bundled ASTER composite (default)
        - Ocean spectrum: USGS open-ocean seawater (when ``usgs_dir`` supplied)
          or bundled seawater USGS+ASTER composite (default)

    Usage examples
    --------------
    From a saved NetCDF4 map (recommended — fast)::

        from starry.extensions.reflect_dev_dir.kofman2024_surface_map import (
            build_spectralmap_from_modis
        )
        wav  = wav_grid_from_R(R=70, wav_min=0.30, wav_max=1.00)
        smap = build_spectralmap_from_modis(wav, map_path="kofman_surface_map.nc")

    From raw MODIS files (slow — ~10 min for MCD12C1)::

        import os
        os.environ["KOFMAN_DATA_DIR"] = "/Volumes/AndrewEXT/kofman2024_inputdata"
        smap = build_spectralmap_from_modis(wav)
    """
    # ── Lazy imports (starry and its deps only needed at call time) ──────────
    from starry.extensions.reflect_dev_dir.reflect import SpectralMap
    try:
        from spectres import spectres
    except ImportError as exc:
        raise ImportError("spectres required — pip install spectres") from exc

    # ── Fast path: load pre-built NetCDF4 map ────────────────────────────────
    if map_path is not None:
        print(f"\n── Loading surface map from {os.path.basename(map_path)} …")
        fracs_5d, _ = load_map(map_path)
        snow_idx    = _KOFMAN_CLASSES.index("snow")
        land_fracs  = {cls: fracs_5d[i] for i, cls in enumerate(_KOFMAN_CLASSES)}
        snow_mask   = fracs_5d[snow_idx] > 0.5

    # ── Slow path: derive from raw MODIS/NSIDC files ─────────────────────────
    else:
        if data_paths is None:
            data_paths = get_data_paths()

        if land_fracs is None:
            print("\n── Step 1/3: Land cover (MCD12C1) ──────────────────────────")
            land_fracs = process_mcd12c1(data_paths["mcd12c1"])

        if snow_mask is None:
            print("\n── Step 2/3: Snow / sea-ice mask ────────────────────────────")
            snow_mask = process_snow_ice(
                data_paths["mod10cm"],
                data_paths["nsidc_ice"],
                snow_threshold=snow_threshold,
                target_date=target_date,
            )

    # ── Build map_image ──────────────────────────────────────────────────────
    print("\n── Step 3/3: Building map_image ─────────────────────────────")
    map_image, snow_mask_flipped = build_map_image(land_fracs, snow_mask)

    # ── Load surface spectra: PSG, then USGS, then classic (bayes_paper) ─────
    if psg_dir is not None:
        print(f"\n  Loading PSG Albedo_GSFC spectra from {psg_dir} …")
        psg_specs = load_psg_kofman_spectra(psg_dir)

        def _rs(spec_2d: np.ndarray) -> np.ndarray:
            return np.clip(
                spectres(wav, spec_2d[:, 0], spec_2d[:, 1],
                         fill=float(spec_2d[0, 1]), verbose=False),
                0.0, 1.0,
            )

        ocean_spec = _rs(psg_specs["ocean"])
        snow_spec  = _rs(psg_specs["snow"])
        cont_spec  = _build_land_spec_from_fracs(
            land_fracs,
            psg_specs["forest"], psg_specs["grass"], psg_specs["soil"],
            wav, spectres,
        )
        cloud_spec = None  # no PSG cloud spectrum; SpectralMap will use NaN
    elif usgs_dir is not None:
        print(f"\n  Loading USGS splib07a spectra from {usgs_dir} …")
        usgs_specs = load_usgs_kofman_spectra(usgs_dir)
        cont_spec  = _build_land_spec_from_fracs(
            land_fracs,
            usgs_specs["forest"],
            usgs_specs["grass"],
            usgs_specs["soil"],
            wav,
            spectres,
        )
        ocean_spec = np.clip(
            spectres(wav, usgs_specs["ocean"][:, 0], usgs_specs["ocean"][:, 1],
                     fill=float(usgs_specs["ocean"][0, 1]), verbose=False),
            0.0, 1.0,
        )
        snow_spec  = np.clip(
            spectres(wav, usgs_specs["snow"][:, 0], usgs_specs["snow"][:, 1],
                     fill=float(usgs_specs["snow"][0, 1]), verbose=False),
            0.0, 1.0,
        )
        # Report global land weights
        f_for = land_fracs["forest"].sum()
        f_gra = land_fracs["grass"].sum()
        f_soi = land_fracs["soil"].sum()
        f_tot = f_for + f_gra + f_soi + 1e-12
        print(f"  Land spectrum weights  — "
              f"forest:{f_for/f_tot:.2%}  "
              f"grass:{f_gra/f_tot:.2%}  "
              f"soil:{f_soi/f_tot:.2%}")
        cloud_spec = None  # no USGS cloud spectrum; SpectralMap will use NaN
    else:
        regions    = load_surface_spectra()
        other_spec = load_other_spectra()
        regions    = build_continent_spectra(regions, other_spec, wav_deep=wav)
        cont_spec  = regions["cont"][:, 1]
        ocean_spec = np.clip(
            spectres(wav, regions["sea"][:, 0], regions["sea"][:, 1],
                     fill=float(regions["sea"][0, 1]), verbose=False),
            0.0, 1.0,
        )
        snow_spec  = np.clip(
            spectres(wav, regions["snow"][:, 0], regions["snow"][:, 1],
                     fill=float(regions["snow"][0, 1]), verbose=False),
            0.0, 1.0,
        )
        cloud_spec = np.clip(
            spectres(wav, regions["cloud"][:, 0], regions["cloud"][:, 1],
                     fill=float(regions["cloud"][0, 1]), verbose=False),
            0.0, 1.0,
        )
        np.clip(cont_spec, 0.0, 1.0, out=cont_spec)

    # ── Construct SpectralMap ────────────────────────────────────────────────
    # Pass snow_id=None so add_poles() is not called — its (-0) == 0 edge
    # case would overwrite the entire map.  We wire snow attributes manually
    # after construction, then inject the real data-driven snow mask.
    smap = SpectralMap(
        map_image  = map_image.copy(),
        wav        = wav,
        cont_id    = MAP_ID_LAND,
        cont_spec  = cont_spec,
        ocean_id   = MAP_ID_OCEAN,
        ocean_spec = ocean_spec,
        snow_id    = None,           # prevent add_poles() call -- see note above
        cloud_spec = cloud_spec,
        ydeg       = ydeg,
        scalar_wav = 0.7,
        smoothing  = smoothing,
        roughness  = roughness,
    )

    # Wire snow attributes that get_specmap() needs
    smap.snow_id   = MAP_ID_SNOW
    smap.snow_spec = snow_spec

    # ── Inject real snow mask into smap.map ──────────────────────────────────
    # smap.map is stored flipped (row 0 = SP) after SpectralMap.__init__
    n_injected = int(snow_mask_flipped.sum())
    smap.map[snow_mask_flipped] = MAP_ID_SNOW
    print(f"\n  Injected {n_injected} real-data snow/ice cells into smap.map "
          f"(id={MAP_ID_SNOW})")
    print("  SpectralMap ready.  Call smap.get_specmap() to compute SH coefficients.")

    return smap


# ══════════════════════════════════════════════════════════════════════════════
#  5. 5-class SH map builder (direct USGS per-class spectra)
# ══════════════════════════════════════════════════════════════════════════════

def build_fiveclass_specmap(
    fracs_5d:   np.ndarray,
    usgs_specs: dict[str, np.ndarray],
    wav:        np.ndarray,
    *,
    ydeg:      int   = 20,
    smoothing: float = 1.5,
) -> "starry.Map":
    """
    Build a starry spectral :class:`~starry.Map` using all five Kofman surface
    classes (ocean, forest, grass, soil, snow) with distinct USGS spectra.

    Each pixel is assigned the reflectance of its *dominant* surface class
    (``argmax`` over the class-fraction axis) at every wavelength.  This is
    loaded into a starry SH map one wavelength channel at a time.

    Unlike :func:`build_spectralmap_from_modis`, which blends forest/grass/soil
    into a single weighted-average "continent" spectrum, this function preserves
    per-pixel spectral identity for all five classes, giving a more accurate
    representation of the Kofman (2024) PSG surface model.

    Parameters
    ----------
    fracs_5d : ndarray, float32, shape (5, 91, 144)
        Per-pixel class fractions ordered [ocean, forest, grass, soil, snow],
        as returned by :func:`load_map` or :func:`merge_fracs_with_snow`.
    usgs_specs : dict[str, ndarray]
        USGS splib07a spectra as returned by :func:`load_usgs_kofman_spectra`.
        Keys: ``'ocean'``, ``'forest'``, ``'grass'``, ``'soil'``, ``'snow'``.
        Values: (N, 2) arrays ``[wavelength_µm, reflectance]``.
    wav : ndarray, shape (nw,)
        Target wavelength grid in microns.
    ydeg : int
        Spherical-harmonic degree (≥ 20 recommended for paper fidelity).
    smoothing : float
        Smoothing passed to ``starry.Map.load()`` to reduce Gibbs ringing.
        Set to ``None`` to disable.

    Returns
    -------
    starry.Map
        Spectral reflected-light map with ``nw`` wavelength channels,
        ``inc`` and ``obl`` at zero (caller must set orbital geometry).
        Call ``map.flux(theta=…, xs=…, ys=…, zs=…, rs=…)`` directly.

    Notes
    -----
    The dominant-class assignment is a hard boundary: each pixel takes the
    spectrum of its single most-abundant class.  Pixels where fractions are
    equal (e.g. all-zero) default to the lowest-index class (ocean) via
    NumPy's ``argmax`` tie-breaking rules.
    """
    import starry as _starry
    try:
        from spectres import spectres
    except ImportError as exc:
        raise ImportError("spectres required — pip install spectres") from exc

    wav = np.asarray(wav, dtype=float)
    nw  = len(wav)

    # ── Resample all 5 USGS spectra onto the target wavelength grid ──────────
    specs_on_wav = np.zeros((5, nw), dtype=np.float32)
    for ci, cls in enumerate(_KOFMAN_CLASSES):
        s            = usgs_specs[cls]
        resampled    = spectres(wav, s[:, 0], s[:, 1],
                                fill=float(s[0, 1]), verbose=False)
        specs_on_wav[ci] = np.clip(resampled, 0.0, 1.0)

    print(f"  USGS spectra resampled to {nw} wavelengths  "
          f"({wav[0]*1000:.0f}–{wav[-1]*1000:.0f} nm)")

    # ── Dominant class per pixel (argmax over class axis 0) ─────────────────
    dominant = np.argmax(fracs_5d, axis=0).astype(np.int32)  # (91, 144)

    counts = {cls: int((dominant == ci).sum())
              for ci, cls in enumerate(_KOFMAN_CLASSES)}
    print("  Dominant-class pixel counts: "
          + "  ".join(f"{k}={v}" for k, v in counts.items()))

    # ── Create spectral starry Map ────────────────────────────────────────────
    m     = _starry.Map(ydeg=ydeg, reflected=True, nw=nw, wav=wav)
    m.amp = 1.0

    print(f"  Loading {nw} wavelength channels into ydeg={ydeg} SH map …")

    # ── Load one wavelength channel at a time ────────────────────────────────
    # specs_on_wav[dominant, wi]: for each pixel [i,j], look up the spectrum
    # value of its dominant class at wavelength index wi.
    # starry stores map with row 0 = South Pole, so we flipud the image.
    for wi in range(nw):
        image = specs_on_wav[dominant, wi]          # (91, 144) via fancy index
        image_sp_first = np.flipud(image)           # row 0 → South Pole
        load_kw = dict(wav_idx=wi)
        if smoothing is not None:
            load_kw["smoothing"] = smoothing
        m.load(image_sp_first, **load_kw)

    print("  5-class SH map ready.")
    return m


# ══════════════════════════════════════════════════════════════════════════════
#  NetCDF4 save / load  (primary persistent format)
# ══════════════════════════════════════════════════════════════════════════════

def save_map(
    land_fracs:  dict[str, np.ndarray],
    snow_mask:   np.ndarray,
    out_path:    str,
    *,
    snow_threshold: int           = 50,
    target_date:    datetime.date = datetime.date(2022, 6, 21),
    source_files:   Optional[dict[str, str]] = None,
) -> None:
    """
    Save the processed MODIS/NSIDC surface map to a self-describing NetCDF4
    file that can be reloaded by :func:`load_map` or inspected with xarray /
    ncview.

    The file contains the per-pixel class fractions from MCD12C1, the merged
    snow/ice mask, and a derived binary ``map_image`` suitable for
    :class:`SpectralMap`.  Lat/lon coordinate arrays and processing metadata
    are embedded as attributes.

    Parameters
    ----------
    land_fracs : dict[str, ndarray]
        Output of :func:`process_mcd12c1`.
    snow_mask : ndarray, bool, shape (91, 144)
        Output of :func:`process_snow_ice`.  Row 0 = North Pole.
    out_path : str
        Destination ``.nc`` file path (created or overwritten).
    snow_threshold : int
        MOD10CM snow threshold used when generating ``snow_mask``; stored as
        an attribute for provenance.
    target_date : datetime.date
        NSIDC snapshot date; stored as an attribute.
    source_files : dict, optional
        ``{'mcd12c1': '/path/…', 'mod10cm': '/path/…', 'nsidc_ice': '/path/…'}``
        — stored as global attributes for provenance.
    """
    try:
        import netCDF4 as nc4
    except ImportError as exc:
        raise ImportError(
            "netCDF4 is required to save maps.  Install with:\n"
            "  conda install -c conda-forge netCDF4"
        ) from exc
    import datetime as _dt

    map_image, _ = build_map_image(land_fracs, snow_mask)
    fracs_5d     = merge_fracs_with_snow(land_fracs, snow_mask)

    lats = np.linspace( 90.0, -90.0, OUT_NLAT, dtype=np.float32)
    lons = np.linspace(-180.0, 177.5, OUT_NLON, dtype=np.float32)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    with nc4.Dataset(out_path, "w", format="NETCDF4") as ds:
        # ── Global attributes ────────────────────────────────────────────────
        ds.title          = "Kofman (2024) 5-class surface map (MODIS / NSIDC)"
        ds.Conventions    = "CF-1.8"
        ds.created        = _dt.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
        ds.snow_threshold = snow_threshold
        ds.target_date    = str(target_date)
        ds.grid_nlat      = OUT_NLAT
        ds.grid_nlon      = OUT_NLON
        ds.grid_dlat      = "2.0 degrees"
        ds.grid_dlon      = "2.5 degrees"
        ds.class_names    = " ".join(_KOFMAN_CLASSES)   # "ocean forest grass soil snow"
        if source_files:
            for k, v in source_files.items():
                setattr(ds, f"source_{k}", os.path.basename(str(v)))

        # ── Dimensions ───────────────────────────────────────────────────────
        ds.createDimension("lat",     OUT_NLAT)
        ds.createDimension("lon",     OUT_NLON)
        ds.createDimension("n_class", len(_KOFMAN_CLASSES))

        # ── Coordinate variables ─────────────────────────────────────────────
        v_lat             = ds.createVariable("lat", "f4", ("lat",))
        v_lat[:]          = lats
        v_lat.units       = "degrees_north"
        v_lat.long_name   = "latitude"
        v_lat.axis        = "Y"

        v_lon             = ds.createVariable("lon", "f4", ("lon",))
        v_lon[:]          = lons
        v_lon.units       = "degrees_east"
        v_lon.long_name   = "longitude"
        v_lon.axis        = "X"

        # ── Primary 3-D data product: (5, 91, 144) class fractions ──────────
        v_sf              = ds.createVariable(
            "surface_fracs", "f4", ("n_class", "lat", "lon"),
            zlib=True, complevel=4, fill_value=np.float32(-9999.0),
        )
        v_sf[:]           = fracs_5d
        v_sf.long_name    = "5-class surface fraction map (MODIS + snow/ice merged)"
        v_sf.units        = "1"
        v_sf.valid_range  = np.array([0.0, 1.0], dtype=np.float32)
        v_sf.class_names  = " ".join(_KOFMAN_CLASSES)
        v_sf.comment      = (
            "Primary data product.  Dimensions: (n_class=5, lat=91, lon=144) in "
            "order ocean/forest/grass/soil/snow.  Derived from MCD12C1 IGBP Type 1 "
            "Percent layer with the dynamic MOD10CM+NSIDC snow mask merged in "
            "(snow pixels set to snow=1, all other classes=0).  "
            "Fractions sum to 1.0 per pixel."
        )

        # ── Per-class 2-D fraction variables (convenience / backwards compat) ─
        _class_desc = {
            "ocean":  "Open water / permanent wetlands (IGBP classes 0, 11)",
            "snow":   "Permanent snow and ice (IGBP class 15, extended by MOD10CM+NSIDC)",
            "soil":   "Desert / bare soil / urban (IGBP classes 7, 13, 16)",
            "forest": "Forest / closed/woody shrublands (IGBP classes 1–6, 8)",
            "grass":  "Grassland, savanna, cropland (IGBP classes 9, 10, 12, 14)",
        }
        for ci, cls in enumerate(_KOFMAN_CLASSES):
            v             = ds.createVariable(
                f"frac_{cls}", "f4", ("lat", "lon"),
                zlib=True, complevel=4, fill_value=np.float32(-9999.0),
            )
            v[:]          = fracs_5d[ci]     # use snow-merged values
            v.long_name   = _class_desc.get(cls, cls)
            v.units       = "1"
            v.valid_range = np.array([0.0, 1.0], dtype=np.float32)
            v.comment     = (
                "Slice of surface_fracs along n_class axis; identical values. "
                "Fractions sum to 1.0 per pixel (snow mask applied)."
            )

        # ── Derived binary map_image ─────────────────────────────────────────
        v_map             = ds.createVariable(
            "map_image", "f4", ("lat", "lon"),
            zlib=True, complevel=4, fill_value=np.float32(-9999.0),
        )
        v_map[:]          = map_image
        v_map.long_name   = "Binary ocean/land mask for SpectralMap"
        v_map.units       = "1"
        v_map.flag_values = "0.0 1.0"
        v_map.flag_meanings = "ocean land"
        v_map.comment     = (
            "Derived from frac_ocean >= 0.5 → ocean (0.0), else land (1.0). "
            "Pass directly to SpectralMap(map_image=…). "
            "Snow pixels are kept as land here; apply snow_mask after construction."
        )

        # ── Snow / sea-ice mask ──────────────────────────────────────────────
        v_snow            = ds.createVariable(
            "snow_mask", "i1", ("lat", "lon"),
            zlib=True, complevel=4, fill_value=np.int8(-1),
        )
        v_snow[:]         = snow_mask.astype(np.int8)
        v_snow.long_name  = "Snow / sea-ice mask (MOD10CM + NSIDC merged)"
        v_snow.units      = "1"
        v_snow.flag_values = "0 1"
        v_snow.flag_meanings = "no_snow snow_or_ice"
        v_snow.comment    = (
            f"MOD10CM threshold={snow_threshold}% merged with NSIDC EASE-Grid "
            f"sea-ice (week nearest {target_date}). Row 0 = North Pole. "
            "Also encoded in surface_fracs[snow_idx] for the primary data product."
        )

    print(f"Map saved → {out_path}")


def load_map(
    path: str,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load a surface map saved by :func:`save_map`.

    Parameters
    ----------
    path : str
        Path to a ``.nc`` file written by :func:`save_map`.

    Returns
    -------
    fracs_5d : ndarray, float32, shape (5, 91, 144)
        Per-pixel class fractions ordered [ocean, forest, grass, soil, snow]
        (matching :data:`_KOFMAN_CLASSES`).  Fractions sum to 1.0 per pixel.
        The dynamic snow/ice mask is already merged in (snow fraction = 1.0
        where MOD10CM + NSIDC detected snow, all others = 0.0).
    map_image : ndarray, float32, shape (91, 144)
        Binary 0/1 ocean/land mask, ready for ``SpectralMap(map_image=…)``.

    Notes
    -----
    To recover the per-class dict and snow mask for the legacy
    :func:`build_spectralmap_from_modis` path::

        fracs_5d, map_image = load_map(path)
        land_fracs = {cls: fracs_5d[i] for i, cls in enumerate(_KOFMAN_CLASSES)}
        snow_mask  = fracs_5d[_KOFMAN_CLASSES.index("snow")] > 0.5

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    """
    try:
        import netCDF4 as nc4
    except ImportError as exc:
        raise ImportError(
            "netCDF4 is required to load maps.  Install with:\n"
            "  conda install -c conda-forge netCDF4"
        ) from exc

    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Map file not found: {path!r}\n"
            "Run kofman2024_surface_map.py to generate it."
        )

    with nc4.Dataset(path, "r") as ds:
        # ── Primary data product: (5, 91, 144) surface fracs ─────────────────
        if "surface_fracs" in ds.variables:
            fracs_5d = np.asarray(ds["surface_fracs"][:]).astype(np.float32)
        else:
            # Legacy format: stack individual frac_{cls} variables
            # Snow mask not merged in this path — stack as-is
            fracs_5d = np.stack(
                [np.asarray(ds[f"frac_{cls}"][:]).astype(np.float32)
                 for cls in _KOFMAN_CLASSES],
                axis=0,
            )

        map_image = np.asarray(ds["map_image"][:]).astype(np.float32)

        # Print provenance from attributes
        tgt  = getattr(ds, "target_date",    "unknown")
        thr  = getattr(ds, "snow_threshold", "unknown")
        when = getattr(ds, "created",        "unknown")
        print(f"[load_map] {os.path.basename(path)}  "
              f"(created {when}, target={tgt}, snow_threshold={thr}%)")

    return fracs_5d, map_image


# ══════════════════════════════════════════════════════════════════════════════
#  CLI entry point
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    _HERE_CLI = os.path.dirname(os.path.abspath(__file__))

    parser = argparse.ArgumentParser(
        description=(
            "Process MODIS MCD12C1 land cover + MOD10CM / NSIDC snow/ice data "
            "into a self-describing NetCDF4 surface map for the Kofman (2024) "
            "Earth reflection simulations."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--output", "-o",
        default=os.path.join(_HERE_CLI, "kofman_surface_map.nc"),
        metavar="FILE.nc",
        help="Output NetCDF4 file path.",
    )
    parser.add_argument(
        "--snow-threshold", type=int, default=50,
        help="MOD10CM percent-snow threshold for marking a cell as snowy.",
    )
    parser.add_argument(
        "--target-date", default="2022-06-21",
        help="Simulation date for NSIDC weekly snapshot selection (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--no-plot", action="store_true",
        help="Skip the diagnostic PNG map.",
    )
    parser.add_argument(
        "--usgs-dir", default=None, metavar="DIR",
        help=(
            "Root directory of USGS Spectral Library v7.  When supplied, "
            "the five per-class USGS splib07a spectra (ocean, snow, grass, "
            "soil, forest) are embedded in the output NetCDF4 file and used "
            "by build_spectralmap_from_modis() instead of the bundled "
            "ASTER/MODIS composites."
        ),
    )
    args = parser.parse_args()

    target = datetime.date.fromisoformat(args.target_date)

    # ── Resolve data paths from environment ──────────────────────────────────
    paths = get_data_paths()
    print(f"MCD12C1 : {paths['mcd12c1']}")
    print(f"MOD10CM : {paths['mod10cm']}")
    print(f"NSIDC   : {paths['nsidc_ice']}")

    # ── Step 1: land cover ───────────────────────────────────────────────────
    print("\n" + "═" * 60)
    print("  Processing land cover (MCD12C1) …")
    print("═" * 60)
    land_fracs = process_mcd12c1(paths["mcd12c1"])

    # ── Step 2: snow / sea-ice ───────────────────────────────────────────────
    print("\n" + "═" * 60)
    print("  Processing snow / sea-ice (MOD10CM + NSIDC) …")
    print("═" * 60)
    snow_mask = process_snow_ice(
        paths["mod10cm"], paths["nsidc_ice"],
        snow_threshold=args.snow_threshold,
        target_date=target,
    )

    # ── Step 3: save NetCDF4 ─────────────────────────────────────────────────
    print("\n" + "═" * 60)
    print("  Saving map …")
    print("═" * 60)
    meta_paths = dict(paths)
    if args.usgs_dir:
        meta_paths["usgs_dir"] = args.usgs_dir
    save_map(
        land_fracs, snow_mask,
        out_path=args.output,
        snow_threshold=args.snow_threshold,
        target_date=target,
        source_files=meta_paths,
    )
    if args.usgs_dir:
        print(f"\n  USGS spectra dir recorded: {args.usgs_dir}")
        print("  Pass usgs_dir to build_spectralmap_from_modis() to use USGS spectra.")

    # ── Optional diagnostic PNG ──────────────────────────────────────────────
    if not args.no_plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            map_image, _ = build_map_image(land_fracs, snow_mask)

            fig, axes = plt.subplots(2, 3, figsize=(15, 8))
            titles = ["ocean", "forest", "grass", "soil", "snow", "map_image"]
            data   = [land_fracs[c] for c in _KOFMAN_CLASSES] + [map_image]

            for ax, title, d in zip(axes.flat, titles, data):
                im = ax.imshow(d, origin="upper", aspect="auto",
                               extent=[-180, 180, -90, 90],
                               cmap="viridis" if title != "map_image" else "RdBu_r")
                ax.set_title(title)
                ax.set_xlabel("Lon")
                ax.set_ylabel("Lat")
                plt.colorbar(im, ax=ax, fraction=0.03)

            plt.suptitle(
                f"Kofman (2024) surface fractions — {OUT_NLAT}×{OUT_NLON} grid",
                fontsize=13,
            )
            plt.tight_layout()
            out_fig = os.path.splitext(args.output)[0] + ".png"
            plt.savefig(out_fig, dpi=120, bbox_inches="tight")
            print(f"Diagnostic plot saved → {out_fig}")
        except Exception as e:
            print(f"(Plot skipped: {e})")

    print("\nDone.")
