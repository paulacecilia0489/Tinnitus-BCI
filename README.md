# Tinnitus BCI: GammaGuard closed-loop sleep-headband controller (v1 to v5)

A simulation study of a sleep-headband controller that plays quiet, notched sound **only** when it detects a
tinnitus-like gamma flare-up **and** the wearer is in light sleep. The controller went through five design versions.
Each one changes a specific thing, is re-tested the same way, and is compared with what it would "catch" by pure chance.

Built by Team NeuroNova for the New York Academy of Sciences (NYAS) Junior Academy Innovation Challenge, BrainTech 2026.

> **Research prototype, not a medical device or treatment.** Flare-ups are **simulated** (30–45 Hz bursts added to EEG)
> on both data sources. No tinnitus patients were tested, no headband has been built, and nothing here shows that the
> therapy works.

![The closed loop: detect, check, treat, stop](docs/loop_figure.png)

## Results on real sleep EEG

10 overnight recordings from the public Sleep-EDF database. The sleep-stage model is always tested on a person it never
saw in training (accuracy 77.8%, kappa 0.69). Simulated flare-ups are 4 µV, two sets of flare times per night.

| Version | What changed | Flares caught | Caught by chance | False-alarm sound (% of night) | Sound in deep sleep (s/night) | Flare sound in blocked stages |
|---|---|---|---|---|---|---|
| v1 | First prototype; uses future data | 95% | 37% | 7.0 | 87 | 17.1% |
| v2 | Real-time only: causal filter, previous epoch's sleep stage | 94% | 39% | 7.4 | 132 | 20.2% |
| v3 | Blocks when P(N3) ≥ 0.15; 2 s fade-out | 93% | 37% | 6.2 | 58 | 15.1% |
| v4 | Plays only if P(N1) + P(N2) ≥ 0.80 | 76% | 25% | 2.4 | 52 | 5.1% |
| **v5** | Gamma itself must reach 2× its usual level | **75%** | **19%** | **1.6** | **48** | **5.1%** |

"Blocked stages" are deep sleep (N3), REM and wake. "Caught by chance" is the same test with no flare-up added.

![Version comparison on real sleep EEG](results/real_sleep_edf/fig1_version_comparison.png)

**What we learned**

- **v2 looks worse than v1 on purpose.** v1 used future data, which a real device doesn't have. v2 is the honest baseline.
- **A high catch rate can mean nothing.** On synthetic nights v1 "caught" 100% of flare-ups, but scored 90% with no
  flare-ups there. Its trigger, gamma ÷ (alpha + theta), also rises when alpha and theta dip. v5 fixes this: chance drops
  to 17% and 97% are still caught.
- **Safety cost coverage.** On real EEG, v5 plays during 41% of light-sleep flare time, compared with 78% for v1.

Full tables, confidence intervals, sweeps and the muscle-artifact tests are in [docs/RESULTS.md](docs/RESULTS.md).

## Run it

Needs Python 3.12 or newer (tested on 3.12.10, Windows 11).

```bash
pip install -r requirements.txt

# quick look, a few minutes, no download
python tinnitus_iterate.py --subjects 3 --hours 3

# full synthetic study, about 25 minutes
python tinnitus_iterate.py --subjects 12

# real Sleep-EDF study, about 40 minutes plus the first download from PhysioNet
python tinnitus_iterate.py --real --subjects 10 --out out_real
```

Each run writes four figures, `results.json` and `version_log.md` to `./out` (or the `--out` folder).

Tests for the safety rules and controls (under a minute):

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Files

| Path | What it is |
|---|---|
| `tinnitus_iterate.py` | The whole study: signal processing, controller, versions v1–v5, metrics, figures |
| `diag.py` | Diagnostics that traced the false alarms and stage leaks to their causes |
| `tune_v4v5.py` | Picks the v4 and v5 thresholds on separate tuning nights |
| `calibrate_jitter.py` | Sets how hard the synthetic nights are for the sleep-stage model |
| `tests/` | Checks of the safety rules, the causal filter and the chance control |
| `results/` | Published figures and numbers (`synthetic/` and `real_sleep_edf/`) |
| `docs/RESULTS.md` | Detailed results and findings |

The versions are defined in the `VERSIONS` dictionary in `tinnitus_iterate.py`, and the rules live in `Controller.step`.
v1 is kept because v2–v5 are measured against it.

## Limitations

- **Simulated flare-ups.** Whether real tinnitus produces gamma bursts like these during sleep is untested.
- **Deep-sleep sound is reduced, not eliminated:** 48 s per night on real EEG, varying a lot between people (SD 58 s).
- **Weak flare-ups are often missed.** On real EEG, v5 catches 49% at 1 µV (17% by chance).
- **Muscle activity still causes some triggers.** A 65–95 Hz check removes them in a synthetic 250 Hz test, but also cuts
  flare detection from 90% to 66%. It is not part of v5.
- **Thresholds were tuned on synthetic nights only,** and v4's looks too strict for real EEG.
- **v4 and v5 were designed after seeing v3's results on synthetic nights that are also in the final synthetic test.** Their
  thresholds were chosen on separate nights, but the synthetic results are not a fully independent test of the ideas.
- **Small sample:** 10 people, one EEG channel (Fpz-Cz) that is not over the temples, where the headband would record.
- **Sound levels are nominal.** The 55 dB level and 65 dB cap assume a calibrated speaker.

## Data

Sleep-EDF Expanded is downloaded from [PhysioNet](https://physionet.org/content/sleep-edfx/) by MNE and is not included
here. If you use it, please cite:

- Kemp B, et al. Analysis of a sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of the EEG.
  *IEEE Trans Biomed Eng* 2000;47:1185–94.
- Goldberger AL, et al. PhysioBank, PhysioToolkit, and PhysioNet. *Circulation* 2000;101:e215–20.

## Credits and license

Team NeuroNova. The code, tests and documentation were developed with AI assistance (Claude Code).

Released under the [MIT License](LICENSE).
