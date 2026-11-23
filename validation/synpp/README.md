# SYN++ comparison: Si II

This checks synjax against SYN++ for one ion before anything else is built on it.

## Run

```bash
syn++ si2_test.yaml > si2.dat
syn++ si2_continuum.yaml > si2_cont.dat
python compare_synpp.py            # synjax placeholder lines
python compare_synpp_linelist.py   # synjax on SYN++'s own Si II list (needs astropy)
python decompose_synpp.py          # split the difference into its causes
python fit_bias.py                 # how far fitted parameters move
```

`synpp_port.py` is a NumPy port of SYN++ that matches it to 4e-5, with switches to turn its features off. It is slow and has no gradients; use it to find where synjax and SYN++ part.

Use the project venv (`../../.venv/bin/python`). The control files point at `~/local/share/es/`; change `line_dir` and `ref_file` on another machine.

The script divides the SYN++ spectrum by its continuum, runs synjax at the same wavelengths, prints the largest difference and the Si II minimum and peak for each, and saves `comparison.png`.

## Settings

log tau = 0.5, excitation temperature 10,000 K, v_min = 11,000 km/s, v_max = 30,000 km/s, e-folding 2,000 km/s, v_phot = 11,000 km/s, T_phot = 12,000 K, 3500 to 7500 A.

## Expect differences from

- **Atomic data.** synjax uses placeholder Si II values (`src/synjax/opacity.py`). SYN++ uses its own line list. Fix this first if the line ratios disagree.
- **Reference line.** SYN++ takes each ion's reference line from `refs.dat` (Si II 6347.11, air). Its line files give vacuum wavelengths, so the matching line sits at 6348.86 with 1.014 times the reference depth.
- **Soft edges.** synjax smooths v_min and v_max over 200 km/s; SYN++ cuts sharply.
- **Grids.** SYN++ `p_size` and `bin_width` against synjax `n_inner` and `n_outer`. Raise both if the difference looks like noise.

## Record results

Write what you find in `docs/PLAN.md` under "Validation log".
