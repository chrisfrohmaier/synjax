# Benchmarks

Two scripts. `fit_race.py` measures what matters: time to a finished fit, SYNAPPS against synjax with L-BFGS. `timing.py` measures the cost of one model run, which the run count multiplies.

## fit_race.py

Both codes fit the same SYN++ spectrum (a detached-shell validation test), with five free parameters, the same bounds, errors (1% of the continuum) and random starts near the truth. Each fit's wall time, model runs, chi-squared and parameter errors are printed and added to `results.jsonl`.

```bash
.venv/bin/python benchmarks/fit_race.py si2_detached --starts 5
.venv/bin/python benchmarks/fit_race.py fe2_detached --starts 3    # about 45 min on the laptop
```

SYNAPPS runs under MPI (`mpirun`, or set `MPIRUN`), with `--workers` single-thread workers; its files go to `benchmarks/runs/` (ignored by git). The target comes from SYN++'s default 293 km/s radial grid, which smears v_min (see "Known quirks" in `docs/PLAN.md`), so synjax's parameter errors here measure that grid as much as synjax. Judge synjax's accuracy on the `*_detached_fine` tests instead; use this script for run counts and time.

## timing.py

`timing.py` times synjax spectra and gradients on whatever device JAX finds, for the Si II and Fe II validation tests (801 wavelengths). It also times batches with `vmap`, and with `--synpp` it times SYN++. Every run appends to `results.jsonl`, tagged with host, device and JAX version.

## On the laptop (CPU)

```bash
.venv/bin/python benchmarks/timing.py --synpp
```

## On a cluster GPU (SCIAMA, IRIDIS)

1. Copy SYN++'s atomic data (`~/local/share/es`, 563 MB) to the cluster and point synjax at it: `export SYNJAX_ES_DATA=/path/to/es`.
2. Install with CUDA JAX, in a venv on the cluster:
   ```bash
   python3 -m venv .venv && .venv/bin/pip install -e . "jax[cuda12]"
   ```
3. Submit a job on a GPU node. Partition and module names differ between machines, so check them in each cluster's docs. A template:
   ```bash
   #!/bin/bash
   #SBATCH --job-name=synjax-timing
   #SBATCH --partition=<gpu partition>
   #SBATCH --gres=gpu:1
   #SBATCH --time=01:00:00
   #SBATCH --mem=32G
   export SYNJAX_ES_DATA=/path/to/es
   nvidia-smi --query-gpu=name,memory.total --format=csv
   .venv/bin/python benchmarks/timing.py --batch 1 4 16 64
   ```
4. Copy `results.jsonl` back and commit it.

Ask for an A100, H100 or V100 if you can. synjax runs in double precision, and gaming cards such as the RTX 4090 run double precision at 1/64 of single-precision speed (see "Hardware" in `docs/PLAN.md`).

## Reading the results

- `compile_s`: one-off cost of compiling. It matters for short jobs, not for long fits.
- `per_spectrum_s`: run time divided by batch size. GPUs should gain most at large batches.
- `memory_gb`: XLA's estimate of the memory one call needs. Gradients cost about 3 GB per Si II spectrum and 8 GB per Fe II spectrum, and the cost grows in proportion to batch size. That caps batch size on a GPU: at most about ten Fe II gradients fit on an 80 GB card. Batches that run out of memory are logged as failures.
