# subthz-bf v1.4.0: Sub-THz Beamforming Architecture Crossover

Analog, subarray-hybrid, fully-connected-hybrid and fully-digital transmit
beamforming at sub-THz, compared on achievable sum rate per watt per relative
hardware cost. Companion code for the manuscript "Analog, Hybrid, or Fully Digital
Beamforming at Sub-Terahertz? A Rate-per-Watt-per-Cost Crossover Analysis".

## Run

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

`SubTHz_Crossover_SelfContained_v11.ipynb` inlines every module and reproduces
every figure and table of the paper in Google Colab or locally (numpy, scipy,
matplotlib only). Full run: about 3.3 hours on two cores, including the
clustered-channel check of Section V-F. Set `FAST = True` in the first code cell
for a 25-minute check with fewer channel draws. The quoted numbers,
configuration, seeds and per-draw thresholds are written to `results.json`.

The clustered-channel check also runs on its own:

```bash
python clustered_study.py          # 'los' and 'rich', about 45 min on two cores
```

It writes `results_clustered.json`; the file in the repository holds the run
quoted in the manuscript.

## Package layout

| Module | Role |
|---|---|
| `physics.py` | FSPL, ULA helpers, link budget; gas loss delegates to `itu.py` |
| `itu.py` | ITU-R P.676-13 Annex 1 line-by-line gas, P.838-3 rain coefficients, P.837-7 monthly rain-rate CCDF per site, P.530-18 path factor |
| `channel.py` | LoS + two reflected paths with random phases and excess delays (frequency selective); optional clustered channel with sub-THz measurement statistics |
| `precoders.py` | Constant-modulus quantized RF, semi-orthogonal user ordering, strict ZF baseband, per-antenna limit, distortion-aware SINDR with spatially correlated PA distortion (single and batched) |
| `distortion.py` | PA (Rapp + AM-PM, Bussgang) with spatial distortion covariance, IQ imbalance, phase noise, DAC quantization, DAC-resolution rule |
| `hardware.py` | Per-band PA data, transmitter power model, relative cost |
| `arrays.py` | Four architectures behind one interface, search policies and tracking loop rates |
| `evaluate.py` | Shared user ordering with per-architecture prefix sets, rate, drive-dependent power, cost, metric; noise modes with spherical waves in the link budget; ensemble K* with paired bootstrap CI and per-draw statistics; exact fixed-service rate under blockage |
| `availability.py` | Annual availability: P.837/P.838 rain, renewal blockage, search policies, causal tracker |
| `studies.py` | Studies behind every figure and table |

## Status

All models are first-order and none is measurement-validated against a sub-THz
campaign. Hardware constants are anchored where a source is named (DAC power: ETSI GR
THz 004 low-resolution examples; 300 GHz PA: Nakasha et al.) and are otherwise explicit
assumptions, all module-level names in `hardware.py`, swept in the sensitivity
study. The ITU-R implementations were checked against the `itur` package
(P.676 to numerical precision at matched dry-air pressure; P.838-3 exact;
P.837-7 CCDF within 1e-5 relative).

## Changes in 1.4.0

- `channel.py`: clustered channel option (`user_population(..., channel="los" | "rich")`). Cluster count and inter-cluster power decay from NYU 142 GHz urban-microcell statistics (Ju and Rappaport, IEEE GLOBECOM 2021, doi:10.1109/GLOBECOM46510.2021.9685929); subpaths per cluster, intra-cluster angular spread and delay from NYU 140 GHz indoor statistics (Ju et al., IEEE JSAC 2021, doi:10.1109/JSAC.2021.3071844). The default two-reflection channel is unchanged (identical draws for the same seed).
- `studies.raw_ensemble` takes a `channel` argument; the digital-result cache is used only for the default channel.
- `clustered_study.py` and `results_clustered.json`: thresholds of Section V-F against the fully connected and subarray hybrids with 4 and 8 RF chains (300 GHz, N = 256, 10 GHz, 50 paired draws), and the channel statistics quoted in the text.
- Notebook v11 adds the clustered-channel cell; all other cells are those of v10. No other study was rerun; `results.json` is still the v1.2.0 full run.
- Tests for the clustered channel (unit LoS-cluster power, cluster counts, ensemble run).

## Changes in 1.3.0

- Every figure is drawn at IEEE one-column width (3.5 in, 8 pt serif, 600 dpi) without in-figure titles; the captions carry the settings. Figs. 2, 10 and 12 stack their two panels vertically.
- No study was rerun. `results.json` is the v1.2.0 full run. `figs_from_results.py` redraws the figures from it with the notebook's plotting code; Figs. 1, 2, 3, 5 and 8 come from a partial notebook run with the same seeds, and the eight-chain curves of Fig. 6 are recomputed with the notebook's seeds and checked against `results.json`.
- `SubTHz_Crossover_SelfContained_v8_executed.ipynb` is the executed v1.2 run: same numbers, previous figure layout. `SubTHz_Crossover_SelfContained_v10.ipynb` (replaced by v11 in 1.4.0) draws the figures in the new layout.

## Changes in 1.2.1

- Fig. 7 (`figs/fig09_tornado.png`): each threshold label now sits at the end of the bar it belongs to; previously the x0.5 label was always drawn at the left end. The figure was replotted from the stored `results.json` of the v1.2.0 full run; no number changed.
- `sindr` treats a square RF matrix as the identity only when it is the identity (regression test added). The paper's configurations (N = 256 with 4, 8 or 16 chains) are unaffected.
- Notebook headings use the manuscript's figure and table numbers; package keywords updated; NumPy >= 1.22 (needed for `quantile(method="inverted_cdf")`).
- `results.json` and all other figures are those of the v1.2.0 full run.

## Changes in 1.2.0

- PA distortion covariance: the three correlation weights are fitted with a_k >= 0 and sum 1, so the covariance is positive semidefinite for every precoder (the unconstrained fit gave a negative seventh-order weight).
- Diagonal PA control keeps each element's drive-dependent distortion variance and removes only the cross-element terms (`diagonal_pa=True`).
- Hierarchical beam search takes ceil(log2 N) successive levels, ceil(2/C) dwells each.
- The digital-result cache is used only for nominal settings; custom SNR, link, constants or impairments are always recomputed.
- The all-user digital baseline keeps the hybrids on their nominal schedule.
- Link-budget noise uses the requested PA output power.
- Notebook: FC driver-budget and 300 GHz PA-output sensitivities, bandwidth decomposition, whole-transmission search pause, energy per bit at every offered-user count.

## Changes in 1.1.1

- Notebook scope matches the manuscript: the annual-availability study (rain, climates, pointing, reroute breakpoints) and the rain anchors are removed; a beam-search outage study versus blockage rate and array size is added (`figs/fig07_search.png`).
- Library modules are unchanged; the rain and availability functions remain in `itu.py` and `availability.py` but no figure of the paper uses them.

## Changes in 1.1.0

- PA distortion carries its spatial covariance (correlation shape fitted per band, per-element back-off); validated against a waveform Monte Carlo.
- Matched scheduling: every architecture serves the metric-maximizing prefix of one SUS ordering; all-user digital kept as a baseline.
- Class-AB PA DC power from each element's actual drive.
- Spherical-wave channels in the link-budget experiment.
- Exact fixed-service rate under blockage (enumeration of blocked patterns).
- P.837-7 monthly rain CCDF; mount displacement 0.02 m RMS; pointing loss at every range; breakpoints as numerical roots.
- Per-draw crossing statistics, phase-shifter power surface, local wideband convergence, full configuration in results.json.
