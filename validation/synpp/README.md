# SYN++ comparison: Si II

This checks synjax against SYN++ for one ion before anything else is built on it.

## Run

```bash
syn++ si2_test.yaml > si2.dat
syn++ si2_continuum.yaml > si2_cont.dat
syn++ fe2_test.yaml > fe2.dat              # Fe II: same settings, ion 2601
syn++ fe2_continuum.yaml > fe2_cont.dat
python compare_synpp.py [si2|fe2]  # synjax with SYN++'s atomic data, binned
python decompose_synpp.py          # split the difference into its causes
python fit_bias.py [test] [width]  # how far fitted parameters move; width = soft edge (km/s)
syn++ si2_detached.yaml > si2_detached.dat            # shell from 13,000 km/s, above the photosphere
syn++ si2_detached_fine.yaml > si2_detached_fine.dat  # the same on a 10 km/s grid (fe2: about 20 s)
python edge_smoothness.py [width ...]  # does the gradient in v_min stay smooth?
```

`synpp_port.py` is a NumPy port of SYN++ that matches it to 4e-5, with switches to turn its features off. It is slow and has no gradients; use it to find where synjax and SYN++ part.

Use the project venv (`../../.venv/bin/python`). The control files point at `~/local/share/es/`; change `line_dir` and `ref_file` on another machine.

The script divides the SYN++ spectrum by its continuum, runs synjax at the same wavelengths, prints the largest difference and the deepest absorption and peak for each, and saves `comparison_<test>.png`.

## Settings

log tau = 0.5, excitation temperature 10,000 K, v_min = 11,000 km/s, v_max = 30,000 km/s, e-folding 2,000 km/s, v_phot = 11,000 km/s, T_phot = 12,000 K, 3500 to 7500 A.

## Expect differences from

- **Atomic data.** Both codes read SYN++'s line list and `refs.dat`. synjax drops lines weaker than `min_strength` at load time; try `python compare_synpp.py 1e-6` to rule this out.
- **Reference line.** Both codes take each ion's reference line from `refs.dat` (Si II 6347.11, air). The line files give vacuum wavelengths, so the matching line sits at 6348.86 with 1.014 times the reference depth.
- **Soft edges.** synjax smooths v_min and v_max over 200 km/s; SYN++ cuts sharply, but only on its radial grid (293 km/s at v_size 100), so SYN++ cannot place v_min more finely than that. Judge edges with the `*_detached_fine` tests, where the shell starts above the photosphere and SYN++ runs on a 10 km/s grid. With v_min = v_phot (the plain si2 and fe2 tests) v_min trades off against log_tau and fits of it mean little. Since SYN++'s source function went in (2026-11-27), this is the largest gap left.
- **Source function.** synjax uses SYN++'s (light from every direction, with line overlap) by default; `spectrum(..., source="dilute")` gives the older S = W B, about 0.02 further from SYN++ for Fe II.
- **Grids.** SYN++ `p_size` and `bin_width` against synjax `n_inner` and `n_outer`. Raise both if the difference looks like noise.

## Record results

Write what you find in `docs/PLAN.md` under "Validation log".
