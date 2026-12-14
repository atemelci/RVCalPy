# RVCalPy — An Easy Way to Measure Radial Velocities

RVCalPy is a single-file Python tool, [`rv_analysis.py`](rv_analysis.py), that
measures the radial velocity (RV) of a star by comparing an observed spectrum
with a template spectrum, by two independent methods — a weighted line-mask
**CCF** and the SVD **Broadening Function (BF)** — plus **TODCOR** for binaries
whose two peaks have merged. For a double-lined binary it carries the
velocities on to the **Wilson plot** (mass ratio and systemic velocity with no
orbit assumed) and to an **SB2 orbit fit**.

Result tables hold values only; the **star** is named in the report text
and in the batch report heading.

A whole observing series is handled in one go. In the graphical interface,
**Batch...** takes the settings already on the window — one template, one
method, one wavelength range — and applies them to as many spectra as you
queue. Raw frames can be continuum-normalized first, on one tick, into a
directory of their own; the raw files are never modified. Each spectrum's
own header supplies its epoch, so every point on the curve gets its own BJD,
barycentric correction and orbital phase.

**Usage is documented in [`Guide.txt`](Guide.txt)**: preparing data, the
interactive mode and its batch, every command-line command, the
barycentric-frame rules, the BF sampling guards, the outputs, and
troubleshooting. This file covers the benchmark, setup, license, references
and acknowledgements.

## Citation

If you use RVCalPy in research that leads to a scientific publication, please
cite the accompanying RVCalPy paper once it is publicly available. The full
article reference, BibTeX entry and DOI will be added here when available.
The manuscript is not presented as a published or accepted article at this
stage.

Until the article is publicly available, please acknowledge RVCalPy using
its [GitHub repository](https://github.com/atemelci/RVCalPy) and record the
exact Git commit used in your analysis. GitHub's **Cite this repository**
currently provides interim software citation metadata from
[`CITATION.cff`](CITATION.cff). After publication, the paper will be designated
as the preferred citation in that file.

Please also cite the relevant method papers listed under
[References](#references) and acknowledge the original data providers where
appropriate.

## Setup

Tested with Python 3.14 on Linux. Other Python 3 versions and operating
systems may work, but they have not been tested.

```bash
git clone https://github.com/atemelci/RVCalPy.git
cd RVCalPy
pip install -r requirements.txt
```

Required packages (`requirements.txt`):

| Package | Used for |
|---|---|
| `numpy` | Arrays, the SVD linear algebra |
| `scipy` | `curve_fit` profile fitting, filtering, B-spline continua |
| `matplotlib` | All figures |
| `astropy` | FITS I/O, time scales (BJD_TDB), coordinates, the barycentric correction |
| `PyAstronomy` | `pyasl.SVD` broadening function, rotational broadening |
| `emcee` | the Bayesian broadening-function velocities and errors (the `bf` default) and the orbit posterior |
| `corner` | the corner plot of the orbit posterior |

Without `emcee`, `bf` falls back to the Laplace error and the orbit
posterior is skipped, each with a warning; the velocities and errors then
differ from those of the benchmark.

Optional extras:

- `pip install expecto` — automatic download of PHOENIX model templates when
  no template file is given (`--teff/--logg/--feh`).
- `tkinter` — needed only for the graphical interface. It ships with most
  Python installations; on Debian/Ubuntu install it with
  `sudo apt install python3-tk`. Without it the tool falls back to a
  terminal wizard with the same steps.

Internet access is needed only for the optional online services: SIMBAD name
resolution, the VarAstro ephemeris lookup, PHOENIX template downloads and the
ESO archive queries of `fetch-adp`. Everything else runs offline.

No installation step is required beyond the dependencies — `rv_analysis.py`
is a single self-contained script and can simply be copied next to your data.

## License

RVCalPy is released under the **GNU General Public License, version 3
(GPL-3.0)**. The full text is in [`LICENSE`](LICENSE).

In short: you are free to use, study, modify and redistribute this program,
provided that derivative works are distributed under the same license and
with their source available. The program comes with **no warranty**, to the
extent permitted by law.

`examples/` holds the worked examples, described and run step by step in
[`Guide.txt`](Guide.txt#2-quick-start). The template there is synthetic and
covered by the same license as the code. The three spectra are **observed
data** — from the ESO Science Archive (HARPS, programme 084.D-0591(C)), the
OHP 1.93 m (SOPHIE) and the TBL 2 m (Neo-Narval) — redistributed here as
example data; any use of them should follow the terms of the archive or
observatory they came from.

## References

### Methods implemented

|---|Reference|
|---|---|
| Broadening Function, SVD formulation | Rucinski, S. M. 1992, AJ 104, 1968; Rucinski, S. M. 2002 |
| Cross-correlation with a weighted line mask | Baranne, A., et al. 1996, A&AS 119, 373; Pepe, F., et al. 2002, A&A 388, 632 |
| Mask construction and the contrast (peak) fit | Pino, L., et al. 2018, A&A 619, A3 |
| Chi-square (least-squares) template fit (`--ccf-mode chi2`) | Anglada-Escudé, G., & Butler, R. P. 2012, ApJS 200, 15; Zechmeister, M., et al. 2018, A&A 609, A12 |
| Formal CCF error: the pixel noise propagated through the CCF and its peak fit, with the noise shared by neighbouring pixels (Bartlett weights) | Newey, W. K., & West, K. D. 1987, Econometrica 55, 703 |
| CCF width error (`--formal-error simple`) | Zucker, S. 2003, MNRAS 342, 1291 |
| Bisector span of the CCF | Queloz, D., et al. 2001, A&A 379, 279 |
| Period check of the single-lined orbit: false-alarm probability; string length | Baluev, R. V. 2008, MNRAS 385, 1279; Dworetsky, M. M. 1983, MNRAS 203, 917 |
| Two-stage RV search, S/N and variability warnings | Katz, D., et al. 2025, A&A 704, A294 |
| Two-dimensional correlation (`todcor`) | Zucker, S., & Mazeh, T. 1994, ApJ 420, 806; Mazeh, T., & Zucker, S. 1994, Ap&SS 212, 349; review: Zucker, S. 2012, IAU Symp. 282, 371 |
| Mass ratio from the RV1-vs-RV2 line (`wilson`) | Wilson, O. C. 1941, ApJ 93, 29 |
| The Wilson step ahead of the orbit; circular SB2 orbit fit (`orbit`) | Kovalev, M., & Straumit, I. 2022, MNRAS 510, 1515; Nachmani, G., Faigler, S., & Mazeh, T. 2026, MNRAS 546 (MESS) |
| Barycentric correction with the relativistic cross term | Wright, J. T., & Eastman, J. D. 2014, PASP 126, 838 |
| Rotational line profile (`--profile rot`) | Gray, D. F. 1992, *The Observation and Analysis of Stellar Photospheres* |
| FEROS/MIDAS barycentric accuracy caveat | Müller, A., et al. 2013, A&A 556, A3 |
| Model error of the velocities in the orbit (`--model-error`): a random term with its own parameters, sampled and integrated out | Kennedy, M. C., & O'Hagan, A. 2001, J. R. Stat. Soc. B 63, 425; Beck, J. L., & Katafygiotis, L. S. 1998, J. Eng. Mech. 124, 455; Papadimitriou, C., & Papadimitriou, D. I. 2014, WCCM XI / ECCM V / ECFD VI (Barcelona); Sargsyan, K., Najm, H. N., & Ghanem, R. 2015, Int. J. Chem. Kinet. 47, 246; Grandón, D., & Sellentin, E. 2022, Open J. Astrophys., doi:10.21105/astro.2205.11587 |
| Uncertain inputs of Bayes' rule propagated, not fixed | Srinivasan, P., Westover, M. B., & Bianchi, M. T. 2012, South. Med. J. 105, 452 |
| Choice of the error model (BIC) | Schwarz, G. 1978, Ann. Stat. 6, 461; Kass, R. E., & Raftery, A. E. 1995, J. Am. Stat. Assoc. 90, 773 |
| Differential-evolution MCMC steps (orbit posterior with a model error) | ter Braak, C. J. F. 2006, Stat. Comput. 16, 239 |
| Benchmark: published velocities of LL Aqr | Graczyk, D., Smolec, R., Pavlovski, K., et al. 2016, A&A 594, A92 |
| Benchmark: published velocities of AK For | Hełminiak, K. G., Brahm, R., Ratajczak, M., et al. 2014, A&A 567, A64 |

### Software this tool builds on or follows

- [saphires](https://github.com/tofflemire/saphires) (B. Tofflemire) — the
  per-order BF weighting, the instrumental BF smoothing, the BF edge
  trimming, the cosmic-ray/unphysical-pixel handling, the `cont_norm`
  continuum model and the `brvc` barycentric convention are followed here;
  its [method notes](https://saphires.readthedocs.io/en/latest/intro.html)
  also set the Tonry & Davis (1979) overlap normalization used by `todcor`
  and the BF-vs-TODCOR guidance in
  the `todcor` section of [`Guide.txt`](Guide.txt).
- [Simchon/TODCOR](https://github.com/Simchon/TODCOR) (MIT) — the TODCOR
  engine, vendored unmodified inside `rv_analysis.py` (see "TODCOR engine" at
  the end of the file, between the `---8<---` markers, with its commit hash and
  licence); everything RVCalPy adds around it (the log-λ grid, the spectrum
  cleaning, the α and detection logic) lives in the wrapper.
- [PyAstronomy](https://github.com/sczesla/PyAstronomy) — `pyasl.SVD`, the
  SVD broadening-function solver used underneath, and the rotational
  broadening routines.
- [astropy](https://www.astropy.org/) — FITS, `Time`, `SkyCoord` and
  `radial_velocity_correction`.
- [expecto](https://github.com/bmorris3/expecto) — optional PHOENIX model
  template downloads.
- The full-spectrum cross-covariance mode (`--ccf-mode template`) follows the
  *Between the Lines* 2024 workshop material (E. Sedaghati).

### Data services

- [SIMBAD](https://simbad.cds.unistra.fr/simbad/) (CDS, Strasbourg) — target
  coordinates and cross-identifiers.
- [VarAstro](https://var.astro.cz/) — eclipsing-binary ephemerides (T0, P).
- [ESO Science Archive](https://archive.eso.org/) — the TAP/ObsCore service
  and the dataportal used by `fetch-adp`.

## Benchmark

RVCalPy's velocities were checked night by night against the published
HARPS/FEROS measurements of two double-lined eclipsing binaries, LL Aqr and
AK For, and the cross-correlation velocities of 16 high-velocity stars against
the published velocities of the same UVES spectra. What was compared, how the
statistics are defined, the night-by-night residuals and the phased velocity
figures are in the report. The main results:

- **Broadening function** (Bayesian velocities and errors; LL Aqr, 16 HARPS
  spectra; AK For, 14 FEROS and HARPS spectra). Against the published
  velocities, the scatter is 0.017 / 0.033 km/s for the LL Aqr primary /
  secondary and 0.127 / 0.134 km/s for AK For. The velocity scale agrees
  within 0.15 %. An orbit fitted to our velocities alone has an rms of
  0.025 / 0.044 km/s (LL Aqr) and 0.095 / 0.140 km/s (AK For).
- **Cross-correlation** (full template; 16 UVES stars from −409 to
  +510 km/s; Alazzawi et al. 2026). The median |difference| is 0.483 km/s,
  and the weighted offset is +0.180 ± 0.126 km/s. Over the 919 km/s span the
  slope of a weighted fit (RVCalPy error combined with the 0.5 km/s
  slit-centring term of the reference) is 1.000182 ± 0.000484, so the
  velocity scale agrees to 0.05 %. The
  reported errors (the larger of the formal error and the chunk error) are
  0.022–0.095 km/s.

All benchmark velocities were measured again with the software snapshot
used for the benchmark verification. The
cross-correlation velocities are identical; the broadening-function
velocities agree within 0.1 times their errors (the Monte Carlo noise of
the Bayesian sampler).

**[RV benchmark report (PDF)](https://github.com/atemelci/RVCalPy/raw/HEAD/RV_benchmark_report.pdf)**

## Acknowledgements

I am grateful to **Tobias Cornelius Hinse**, **Özgür Baştürk**, **Piercarlo Bonifacio**, **Mehmet Alperen Kul** and
**Otmar Stahl** for their guidance, discussions and feedback during the
development of this tool. Their input shaped the methods, the data handling
and the checks built into `rv_analysis.py`.

Thanks are due as well to the authors and maintainers of the open-source
packages and the archive and catalogue services listed under
[References](#references), without which this work would not be possible.
