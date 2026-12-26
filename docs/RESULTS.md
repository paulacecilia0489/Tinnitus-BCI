# Detailed results (v1 to v5)

## Synthetic run (2026-11-18)

**Data: SYNTHETIC nights** (prototype generator, `SYNTH_JITTER = 0.65`), 12 nights x 6 h, leave-one-subject-out.
Flare-ups are simulated 30-45 Hz bursts. These numbers test the controller logic and its trade-offs. They are **not**
clinical efficacy. The real-EEG run is further down.

## Stager calibration
`SYNTH_JITTER` sweep (8 nights, causal): 0.55 -> kappa 0.84, **0.65 -> 0.78**, 0.80 -> 0.69. Final run (12 nights):
accuracy 85.7% +/- 1.1%, kappa 0.79 +/- 0.02 (target: 83.6%, 0.78, from an earlier single-person Sleep-EDF test).

## Version log (flare 4 uV, threshold x3, 12 nights x 2 flare placements = 24 night-runs)

| version | caught (95% CI) | chance catch* | flare-sec covered | flare sound in blocked stages | true-N3 sound (s/night) | false-alarm sound (% night) | spontaneous part |
|---|---|---|---|---|---|---|---|
| v1 original | 100% (98-100) | 90% | 88% | 13.6 +/- 5.0% | 106 +/- 59 | 17.7 +/- 2.5 | 15.9 |
| v2 causal | 99% (98-100) | 92% | 86% | 15.5 +/- 5.0% | 177 +/- 87 | 18.2 +/- 2.7 | 16.3 |
| v3a fast fade only | 99% (98-100) | 92% | 84% | 12.9 +/- 4.1% | 145 +/- 74 | 17.3 +/- 2.6 | 15.6 |
| v3b N3 gate only | 99% (97-100) | 91% | 81% | 13.6 +/- 4.4% | 110 +/- 38 | 16.9 +/- 2.5 | 15.2 |
| v3 safety-tuned | 99% (97-100) | 91% | 79% | 11.2 +/- 3.5% | 85 +/- 32 | 15.9 +/- 2.3 | 14.3 |
| v4 stage-confidence | 98% (96-99) | 85% | 67% | 4.1 +/- 2.5% | 83 +/- 29 | 12.5 +/- 1.7 | 11.1 |
| **v5 gamma-rise gate** | **97% (94-98)** | **17%** | 65% | **4.0 +/- 2.5%** | **33 +/- 32** | **2.1 +/- 0.4** | **0.9** |

\* Chance catch: the same flare windows on the same night with **nothing injected**. A catch rate means something only when it is well above this.
Max volume is 55.0 dB SPL in every version (cap 65). Median latency is 3-7 s.

## Findings
1. **Removing the look-ahead makes safety worse (v1 -> v2), as expected.** With a causal filter and the previous-epoch stage, true-N3 sound goes from 106 to 177 s/night and blocked-stage flare sound from 13.6% to 15.5%. v1's numbers were optimistic because it used future data.
2. **The v3 fixes help, but only partly.** N3 sound drops to 85 s and blocked-stage flare sound to 11.2%. The N3 gate does most of the N3 work, and the fast fade trims the tail after the stage becomes blocked.
3. **The leaks come from the stager, not the controller.** In the diagnostics (`diag.py`), giving the controller the true stages (oracle) brings blocked-stage flare sound down to 0.1-0.9%. Most of the remaining leak is **true REM that the stager calls N1/N2**, which an N3 gate can't catch. -> **v4**: play only if P(N1)+P(N2) >= 0.8. Blocked-stage flare sound goes 11.2% -> 4.1%, but the fraction of flare seconds covered drops from 79% to 67%.
4. **False alarms were a detector design flaw, not a code bug.** With oracle stages, spontaneous triggering happened just as often (15-26% of the night), so stale stage labels weren't the cause. The ratio gamma/(alpha+theta) goes up whenever **alpha+theta dips** (r = 0.87 with the denominator). That also made the old "100% caught" meaningless: chance was 90%. -> **v5**: gamma power itself must also rise to >= 2x its per-stage median. Spontaneous sound falls from 11.1% to 0.9% of the night and chance catch from 85% to 17%, while 97% of flares are still caught.
5. **Detectability (v5 sweep).** At 4 uV, 97-98% are caught. At 2 uV, 81-96%. At **1 uV, only 18-37%** (chance 11-20%), so the detector can't find a weak flare reliably. The pre-fix v3 sweep looked fine at 1 uV (94%), but that was its 92% chance level.
6. **Muscle (EMG) negative control (no flares).** v5 plays 1.2% of the night without EMG and 3.4% with EMG bursts, so muscle still triggers it (~3x). At 250 Hz, adding the 65-95 Hz muscle check cuts muscle-triggered flags from 89% to 0%, but it also lowers flare detection from 90% to 66% (the bursts overlap in time). This is a strong reason for the 250 Hz headband.
7. **Passband.** At fs 250, the originally planned 0.5-50 Hz zero-phase band-pass loses 0.8 dB at 40 Hz and 2.5 dB at 45 Hz. The proposed 0.5-70 Hz loses <= 0.04 dB. At Sleep-EDF's 100 Hz, the 47.5 Hz edge is very sharp near Nyquist, so the loss in 30-45 Hz is ~0 dB and the original worry doesn't apply there.
8. **Still not solved:** about 33 s/night of sound in true N3 (goal 0), with a large spread (SD 32). The remaining cases are mostly N3 epochs the stager calls N2 with confidence. Making the gates stricter (tuning table below) trades coverage for safety. Getting to zero probably needs a better stager (for example a neural network, or more channels), not more gating.

## Tuning (separate tuning nights, seeds 100-107, never the test nights), gamma gate x2
| allow_p | N3_BLOCK_P | caught 4uV | caught 2uV | chance | flare-sec covered | blocked flare sound | N3 s/night | spontaneous % |
|---|---|---|---|---|---|---|---|---|
| 0.7 | 0.15 | 98% | 91% | 23% | 68% | 8.1% | 38 | 1.1 |
| **0.8** | **0.15** | 96% | 89% | 22% | 61% | 5.8% | 34 | 0.7 |
| 0.8 | 0.05 | 96% | 89% | 21% | 54% | 5.5% | 27 | 0.6 |
| 0.9 | 0.15 | 87% | 80% | 17% | 43% | 2.7% | 23 | 0.4 |

## Small bug fixed along the way
Flare placement used the seed `10000 + seed` for every subject, so all nights had identical flare times. Now it's per subject (`100*i + seed`).

## Real Sleep-EDF run (2026-11-19, `--real --subjects 10`, results in `results/real_sleep_edf/`)
10 real overnight recordings (Fpz-Cz, 100 Hz, about 7 h each after trimming), leave-one-subject-out, 2 flare placements per night, flare-ups 4 µV and **still simulated**.

Stager on unseen people: **accuracy 77.8% ± 4.8%, kappa 0.69 ± 0.07** (earlier single-person test: 83.6% / 0.78).

| version | caught (95% CI) | chance | flare-sec covered | flare sound in blocked stages | true-N3 sound (s/night) | false-alarm sound (% night) |
|---|---|---|---|---|---|---|
| v1 original | 95% (92–97) | 37% | 78% | 17.1 ± 12.1% | 87 ± 104 | 7.0 ± 2.6 |
| v2 causal | 94% (91–97) | 39% | 77% | 20.2 ± 11.0% | 132 ± 128 | 7.4 ± 2.5 |
| v3 safety-tuned | 93% (89–95) | 37% | 67% | 15.1 ± 8.7% | 58 ± 56 | 6.2 ± 2.3 |
| v4 stage-confidence | 76% (71–81) | 25% | 41% | 5.1 ± 4.9% | 52 ± 58 | 2.4 ± 1.5 |
| **v5 gamma-rise gate** | **75% (69–80)** | **19%** | **41%** | **5.1 ± 4.9%** | **48 ± 58** | **1.6 ± 1.0** |

**What the real data shows:**
- **Removing the look-ahead makes it worse here too:** v2 is worse than v1 (N3 sound 87 → 132 s/night).
- **The safety fixes transfer to real EEG:** false alarms 7.0% → 1.6%, blocked-stage sound 17% → 5%, N3 sound 87 → 48 s/night.
- **v1's real false-alarm rate (7.0%) is close to the 5.5% seen in the earlier single-person test.**
- **Trade-off:** the v4 gate (P(N1)+P(N2) ≥ 0.8) was tuned on synthetic data. The real stager is less confident (kappa 0.69), so the gate blocks more often: catches drop 93% → 76% and coverage 67% → 41%. v5 is still well above chance (75% vs 19%). Next step: re-tune ALLOW_P on held-out real subjects.
- **Detection limit (v5, threshold ×3):** 4 µV 72%, 2 µV 69%, 1 µV 49% (chance 17%). The plateau around 72% comes from the stage gate, not the detector.
- **Muscle control (no flare-ups):** v5 sound 1.2% → 1.7% of the night with muscle bursts (v3: 5.8% → 7.5%).
