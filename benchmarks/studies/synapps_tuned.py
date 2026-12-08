"""Is SYNAPPS's poor finish just its settings? Give it a fair second chance.

For the same five Si II starts as fit_race.py (seed 1), runs SYNAPPS:
  default : unit scales (as in the race)
  restart : default, then a second run started from the first run's best point
  fine    : scales 0.1, so steps start at 0.1 (100 km/s, 0.1 dex, 100 K) and stop
            ten times finer
Writes benchmarks/plots/synapps_tuned.json.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("fit_race", ROOT / "benchmarks/fit_race.py")
race = importlib.util.module_from_spec(spec)
spec.loader.exec_module(race)
OUT = ROOT / "benchmarks/plots/synapps_tuned.json"
DEFAULT_YAML = race.SYNAPPS_YAML

s = np.loadtxt(race.VALID / "si2_detached.dat")
c = np.loadtxt(race.VALID / "si2_cont.dat")
w, flux, cont = s[:, 0], s[:, 1], c[:, 1]
results = []
for i, start in enumerate(race.starts(5, 1)):
    work = ROOT / f"benchmarks/runs/tuned/start{i}"
    race.SYNAPPS_YAML = DEFAULT_YAML
    a = race.run_synapps("si2_detached", start, w, flux, cont, work / "a", 10)
    b = race.run_synapps("si2_detached", {k: a["best"][k] for k in race.FREE}, w, flux, cont, work / "b", 10)
    race.SYNAPPS_YAML = DEFAULT_YAML.replace("scale: 1}", "scale: 0.1}").replace("scale: [1]}", "scale: [0.1]}")
    f = race.run_synapps("si2_detached", start, w, flux, cont, work / "fine", 10)
    for mode, r, runs, wall in [("default", a, a["runs"], a["wall_s"]),
                                ("restart", b, a["runs"] + b["runs"], a["wall_s"] + b["wall_s"]),
                                ("fine", f, f["runs"], f["wall_s"])]:
        row = dict(start=i, mode=mode, runs=runs, wall_s=wall, chi2=r["chi2"],
                   **{f"{k}_err": r["best"][k] - race.TRUTH[k] for k in race.FREE})
        results.append(row)
        print(f"start {i} {mode:7s}: {runs:5d} runs, {wall:5.1f} s, chi2 {r['chi2']:7.1f}, "
              f"v_min {row['v_min_err']:+5.0f}, v_phot {row['v_phot_err']:+5.0f} km/s", flush=True)
    OUT.write_text(json.dumps(results, indent=1))
