# Science goals and future projects

## Main goal: a physical classification of thermonuclear supernovae

Type Ia subtypes are named after the first object of each kind: 91T, 99aa, 91bg, 02es, and so on. With tens of thousands of spectra from 4MOST/TiDES and light curves from LSST, the plan is to fit one uniform sample with synjax and cluster on the fitted properties, such as silicon velocities and their change with time, to build a classification from what we measure.

Earlier steps away from naming by first object: Branch's groups (core normal, broad line, shallow silicon, cool) and Wang's split by Si II velocity. Both use a few measurements of the 6355 A line. synjax would use the whole spectrum, every ion, and the posteriors.

Points to keep in mind:

- **Cluster with uncertainties.** Use a probabilistic mixture model rather than k-means, so objects between groups show up as uncertain.
- **SYN++ parameters are empirical.** Optical depth and excitation temperature describe spectral features, not abundances or densities. Say so plainly in papers.
- **Phase matters.** Si II velocity changes by thousands of km/s in weeks. Use LSST light-curve phases, and cluster on time series, not single epochs.

## Host-galaxy light in TiDES

Fibre spectra will mix supernova and host light, and 4MOST will rarely revisit for a host spectrum.

- Model the host, do not subtract it: observed = synjax supernova + galaxy templates or principal components, fitted together, so host uncertainty flows into the supernova parameters.
- Template weights enter linearly: solve or marginalise them analytically at each step.
- LSST photometry as a prior: the light curve gives supernova brightness on the night; deep pre-explosion imaging gives host light in the fibre.
- Fit all epochs of an object with one shared host component; the part that changes must be the supernova.
- Add host dust reddening.
- Use the few late-time host spectra to check the template approach.

**Coordination with SIREN** ([EdCharleton/SIREN](https://github.com/EdCharleton/SIREN), Julia, Ed Charleton): SIREN classifies with supernova and host templates and an analytic linear solve. Agreed design: SIREN runs first on all spectra and passes type, redshift, phase and host fraction to synjax as priors; synjax fits the thermonuclear subset in depth. Host-template work stays with SIREN. Share galaxy templates so the two agree, and compare host fractions as a cross-check.

## Further projects

1. **Neural emulator.** Train a network on millions of synjax spectra: much faster, still differentiable. May be what makes fitting all of TiDES feasible.
2. **Hierarchical population model.** Fit all supernovae together with subtypes as a mixture, so faint spectra borrow strength from bright ones and classes come out of the fit.
3. **Ion selection by model comparison.** Bayesian evidence or sparsity priors to decide whether ions such as C II or Co II are present.
4. **Joint fits with LSST light curves.** Tie photospheric velocity and temperature to light-curve timing and colour.
5. **Stripped-envelope supernovae.** Apply the same code to Types Ib and Ic.

Projects 1 and 2 fit well together and could form a PhD chapter.
