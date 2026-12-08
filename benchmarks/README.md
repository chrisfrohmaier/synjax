# Benchmarks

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
