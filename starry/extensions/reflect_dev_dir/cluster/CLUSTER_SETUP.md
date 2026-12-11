# Running the Proxima b pipeline on a cluster

Written from the working local setup (macOS arm64, env `starry_dev25_arm64`). **The Linux
steps below have not been run on a cluster** -- expect to adjust module names and the
compiler setup for your site.

Two environments, kept separate on purpose:

| env | used by | why separate |
|---|---|---|
| `starry_sim` | simulations, `vre_metric.py`, PCA/NMF/diagnostics | needs starry + theano; pins numpy 1.22 / scipy 1.7 |
| `starry_fit` | `double_step_vre_fit.py` | needs dynesty + arviz 0.17; has **no** starry; needs newer numpy/scipy |

Upgrading arviz inside `starry_sim` would pull numpy 1.26 / scipy 1.13 and break pymc3 /
Theano-PyMC. Don't.

## 1. Get the code and the non-git data

```bash
git clone git@github.com:ring0162/starry.git && cd starry
git checkout reflect            # the merged branch; NOT pushed to origin by me -- push it first
```

`reflect` currently exists only locally. Push it (`git push origin reflect`) before cloning,
or `rsync` the checkout.

Two files the simulations need are **gitignored** (`*.npz`) and must be copied over:

```bash
D=starry/extensions/reflect_dev_dir/hamster_ringing_test_output
mkdir -p $D
rsync -av LOCAL:.../reflect_dev_dir/hamster_ringing_test_output/doy081_surface_map_ydeg30.npz $D/
rsync -av LOCAL:.../reflect_dev_dir/hamster_ringing_test_output/doy081_ocean_mask.npz        $D/
```

(~1.5 MB total; regenerating them needs the HAMSTER DOY081 source data, which is not in the
repo.) For `--surface-model kofman` runs also copy `kofman_surface_map.nc` into
`starry/extensions/reflect_dev_dir/`. `input_spectra/` is tracked in git.

## 2. Create the environments

```bash
module load anaconda   # or miniforge/mambaforge -- site specific
conda env create -f starry/extensions/reflect_dev_dir/cluster/environment_sim.yml
conda activate starry_sim
# --no-deps is REQUIRED: this exact package set is unsatisfiable under a normal solve
pip install --no-deps -r starry/extensions/reflect_dev_dir/cluster/requirements_sim.txt
conda env create -f starry/extensions/reflect_dev_dir/cluster/environment_fit.yml
```

## 3. Build starry (C++ extension) into `starry_sim`

```bash
conda activate starry_sim
cd starry                              # repo root (where setup.py lives)
export CC=$(which x86_64-conda-linux-gnu-gcc) CXX=$(which x86_64-conda-linux-gnu-g++)  # conda `compilers`
pip install -e . --no-deps
python -c "import starry; print(starry.__file__)"
```

If the build can't find the compiler, run it on a login/build node that has a toolchain;
the extension must be built **on the same architecture as the compute nodes**. (The local
mismatch I hit today -- an arm64 `_c_ops*.so` under an x86_64 Python -- is exactly this
failure.)

## 4. Theano JIT: per-job compile cache, single-threaded BLAS

Theano compiles C code at first use. On a shared filesystem, many concurrent jobs fighting
over one `~/.theano` cache lock each other. Give every job its own, on node-local scratch:

```bash
export THEANO_FLAGS="base_compiledir=${TMPDIR:-/tmp}/theano_${SLURM_JOB_ID:-$$},floatX=float64,device=cpu"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

Do **not** copy my `~/.theanorc` -- its `cxx` is a macOS code-signing wrapper.

## 5. Smoke test before submitting real jobs

```bash
python -u starry/extensions/reflect_dev_dir/proxima_rotational_phase_grid.py --test --rotation-mode sidereal_8h
```

## 6. Rotation modes now available

`tidally_locked` (11.18 d), `resonant_3_2` (7.46 d), `sidereal_24h` (1 d), **`sidereal_8h`**
(8 h -- one run sweeps 450 deg, so a single starting phase), **`sidereal_72h`** (3 d, 24
starting phases). Each writes `proxima_rot_grid_{mode}[_kofman]_obl{X}.h5` into
`proxima_rotational_phase_grid_output/`, so concurrent jobs for different modes never collide.
One job covers all obliquities for its (mode, surface model).

```bash
sbatch starry/extensions/reflect_dev_dir/cluster/run_sims.sbatch      # 5 modes x 2 surfaces
```

`run_sims.sbatch`'s time/memory/cpu requests are **placeholders** -- I haven't timed a full
production run on this machine, so set them from a `--test` run plus your queue limits.

## 7. Fitting (second env)

```bash
conda activate starry_fit
python starry/extensions/reflect_dev_dir/double_step_vre_fit.py \
    --source rotational --rotation-mode sidereal_72h --run-full-grid --n-workers $SLURM_CPUS_PER_TASK
```

Fit time scales with grid size: ~15-30 s/spectrum for `double_step`, more for the poly
variants (see the runtime estimate the script prints before it starts).

## 8. VRE metric

New simulations write `vre_{glint_on,glint_off}` (plus `vre_Rr_*`, `vre_Ri_*`) into each HDF5.
For files produced before this change (read-only, writes CSVs):

```bash
python starry/extensions/reflect_dev_dir/vre_metric.py --out-dir vre_tables \
    starry/extensions/reflect_dev_dir/proxima_rotational_phase_grid_output/proxima_rot_grid_*.h5
```
