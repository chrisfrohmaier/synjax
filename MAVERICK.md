# Running synjax on Maverick

A note for a Claude Code session on Maverick, the user's Linux desktop. Read
`CLAUDE.md` and `docs/PLAN.md` first; their rules apply here too. Written
2026-12-10 by the session that set this machine up from the user's laptop.

## The machine

- Ubuntu 24.04; Intel i9-14900K: 8 performance cores (logical CPUs 0-15, two
  threads each, 5.7 GHz) and 16 efficiency cores (16-31, 4.4 GHz); 125 GB memory.
- RTX 4090, 24 GB, NVIDIA driver 595. JAX 0.12.1 with CUDA 12 in `.venv`.
- Repository: `~/Documents/synjax`, branch `fit-speedups`, cloned over HTTPS.
  This machine has no GitHub credentials: it can pull but not push. Commit
  only when the user asks, and ask them how to push (or push from the laptop).
- ES (SYN++, SYNAPPS, APPSPACK) built in `~/local/bin`, line data in
  `~/local/share/es`, sources and build notes in `~/astro_dev/synapps_stuff/`.
- The SYN++ control files in `validation/synpp/` were pointed at this machine's
  data by `validation/synpp/set_es_paths.py` and marked `--skip-worktree`, so git
  ignores the change. Leave them so; do not commit them.

## Checks already done (2026-12-10)

- `pytest`: 72 passed on the CPU and on the GPU.
- SYN++ here gives the same output as on the laptop, to the last printed digit
  (seven test files).
- `compare_synpp.py` gives the laptop's numbers on both devices: si2 0.0086,
  fe2 0.0151, demo_flat 0.0202. Whole script: demo_flat 40 s on the CPU, 5.4 s
  on the GPU.
- Race smoke tests: SYNAPPS, 8 workers, 188 runs in 60 s. synjax on the GPU,
  `--budget 240`: 176 model runs (about 1.2 s each on the cheap grid, 3 s on
  SYN++'s), chi2 23,483 -> 4,820. For scale: SYNAPPS on the laptop reached
  10,688 after 4 h 48 min (not converged).

## Two things to know before running anything

1. **JAX uses the GPU by default here.** For a CPU run set `JAX_PLATFORMS=cpu`.
2. **Pin CPU runs to the performance cores** with `taskset -c 0-15`. Left to
   itself, XLA spreads work over all 32 threads and waits on the slow cores: a
   cheap-grid gradient takes 27.7 s on all 32, 15.4 s on 0-15 (the laptop: 16.3 s).

Run long jobs inside `tmux` so they outlive the SSH session, one at a time (two
at once spoil both timings), and log to a file.

## The job: the SN 2011fe race on one machine

**Done 2026-12-10**; results in `docs/PLAN.md`, build order 7. Runs 2 and 3 stopped
at the run caps, so on 2026-12-11 both were rerun to convergence
(`--max-runs 5000,2000 --budget 7200`, tags `gpu-warp-free-conv` and
`gpu-warp-solve-conv`), and Laplace rerun with `--auto-fix`, which holds the
parameters the data do not pin down (v_min below the photosphere, Fe II).
`benchmarks/report_2011fe.py` makes the report's plots. A trap from the overnight
script: `echo "$(date) exit=$?"` logs date's exit code, not the run's; save `$?`
first.

Background: `docs/PLAN.md`, build order 6 and 7, and "Fitting options beyond
SYNAPPS". The race compares SYNAPPS and synjax fits to the Gemini-N/GMOS
spectrum of SN 2011fe from 2011-09-13: twelve ions, 41 free parameters, same
start, same data, same 2% errors. The laptop race was not fair to synjax (memory
trouble since fixed) and SYNAPPS did not finish; this machine reruns both. The
target is already prepared (`benchmarks/runs/sn2011fe/target.dat`).

The user's rule: defaults copy SYN++ and SYNAPPS; each improvement is an option
named on the command line, and its effect is recorded for the paper.

Every run gets the same budget, 17294 s (4 h 48 min, what SYNAPPS had on the
laptop), and saves its progress after every model run, so any run can be
stopped and still analysed. Run, in this order:

```bash
cd ~/Documents/synjax
B=17294
R=".venv/bin/python benchmarks/race_2011fe.py"
L=benchmarks/runs/sn2011fe

# 1. SYNAPPS, all 24 cores (23 workers + 1 master)
JAX_PLATFORMS=cpu $R synapps --workers 23 --budget $B > $L/synapps.log 2>&1

# 2. synjax on the GPU, SYNAPPS's set-up (warp searched)
$R synjax --budget $B > $L/synjax_gpu-warp-free.log 2>&1

# 3. synjax on the GPU, warp solved (the option under test)
$R synjax --warp solve --budget $B > $L/synjax_gpu-warp-solve.log 2>&1

# 4. synjax on the CPU, SYNAPPS's set-up, performance cores only
JAX_PLATFORMS=cpu taskset -c 0-15 $R synjax --budget $B > $L/synjax_cpu-warp-free.log 2>&1

# 5. error bars at the GPU fits
$R laplace --tag gpu-warp-free > $L/laplace_gpu-warp-free.log 2>&1
$R laplace --tag gpu-warp-solve > $L/laplace_gpu-warp-solve.log 2>&1

# 6. plots (benchmarks/plots/, never committed) and the parameter table
$R plot
```

Runs 2 to 4 tag themselves by device and warp setting (`gpu-warp-free` and so
on; JAX names the CUDA device `gpu`). synjax stops at the budget, at L-BFGS's own tolerance, or at its run caps
(600 on the cheap grid, then 200 on SYN++'s grid; `--max-runs A,B` changes them);
on the GPU the caps may come first. Say which one stopped each run. Rough total: SYNAPPS
4.8 h, CPU synjax up to 4.8 h, the GPU runs under an hour each.

Also time one gradient on the GPU, for the hardware notes:
`.venv/bin/python benchmarks/profile_gradient.py` (the laptop's numbers are in
`docs/PLAN.md`, build order 6, "Profile of one gradient").

## What to report

To the user, and in `docs/PLAN.md` (build order 7, the "Fitting options" table
for the warp, and "Hardware" for the GPU):

- For each run: wall time, CPU-hours, model runs, final chi2, why it stopped.
- Time to reach SYNAPPS's best chi2, from the progress plot.
- chi2 of each best fit scored by one model (synjax, SYN++ grid), since the two
  codes' spectra differ by up to 0.02 and raw chi2 values are not comparable.
  Better still, also run SYN++ on synjax's best fit.
- What solving the warp gains (run 3 against run 2).
- Parameters at a bound, and the Laplace errors.
- Rows are appended to `benchmarks/results.jsonl` with this host's name; commit
  them when the user asks.

Not part of this job unless the user asks: tutorial 6 has not been executed
yet; tutorial updates for the warp option and the checkpoint fix are still owed
(see the write-tutorial skill).
