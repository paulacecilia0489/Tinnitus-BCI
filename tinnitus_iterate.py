#!/usr/bin/env python3
"""
GammaGuard: iteration study of a closed-loop sleep-headband controller (v1 -> v5)
================================================================================
Runs the SAME closed-loop controller under five design versions and re-tests each one:

  v1  first prototype       zero-phase filter, stage taken from the CURRENT epoch (look-ahead),
                            10 s fade-out always
  v2  causal / realistic    causal filter, stage taken from the PREVIOUS epoch (what a real
                            device actually knows)
  v3  safety-tuned          v2 + (a) block sound whenever P(N3) >= N3_BLOCK_P
                                 (b) fast 2 s fade-out when the stage becomes blocked
  v4  stage-confidence      v3 + play only if P(N1) + P(N2) >= ALLOW_P  (leaks were REM mis-staged as N1/N2)
  v5  gamma-rise gate       v4 + gamma power itself must rise >= GAMMA_GATE x its per-stage median
                            (spontaneous triggers came from dips in alpha+theta, not from gamma)

Every catch rate is reported next to a CHANCE level (same flare windows, nothing injected).
Flare-ups are SIMULATED (injected 30-45 Hz bursts) on both data sources.

Also: ablation of the two v3 fixes, leave-one-subject-out (LOSO) over all nights,
flare-strength x threshold sweep, muscle (EMG) negative control, 250 Hz EMG
discriminator experiment, and a passband check of the gamma band.

    python tinnitus_iterate.py --subjects 12                      synthetic nights (no download)
    python tinnitus_iterate.py --real --subjects 10 --out out_real   Sleep-EDF through MNE
"""
import os, sys, time, json, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfilt, sosfiltfilt, iirnotch, tf2sos, welch, sosfreqz
from scipy.signal.windows import dpss
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, cohen_kappa_score

# ----------------------------------------------------------------- settings (same as prototype)
CALIBRATION_DB_AT_FULL_SCALE = 85.0
MAX_DB_SPL, THERAPY_DB_SPL = 65.0, 55.0
FADE_IN_S, FADE_OUT_S = 5.0, 10.0
BANDPASS_HZ, BANDPASS_ORDER, MAINS_HZ = (0.5, 50.0), 4, 60
BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 12),
         "sigma": (12, 15), "beta": (15, 30), "gamma": (30, 45)}
FEATURE_BANDS = ["delta", "theta", "alpha", "sigma", "beta"]
ARTIFACT_UV = 250
EPOCH_S = 30
STAGES = ["W", "N1", "N2", "N3", "REM"]
ALLOWED_STAGES = {"N1", "N2"}
GAMMA_WINDOW_S = 1.0
BASELINE_WINDOWS, SMOOTH_WINDOWS = 600, 10
ON_WINDOWS, OFF_WINDOWS = 3, 20
# v3 additions
N3_BLOCK_P = 0.15
FAST_FADE_S = 2.0
# v4 / v5 additions (tuned on separate tuning nights, see tune_v4v5.py)
ALLOW_P = 0.80       # v4: play only if P(N1) + P(N2) >= ALLOW_P   (stager confidence gate)
GAMMA_GATE = 2.0      # v5: gamma power itself must exceed GAMMA_GATE x its per-stage median
                      #     (so a dip in alpha+theta alone cannot trigger sound)
# synthetic-data difficulty (tuned so the stager's kappa is near the real 0.78)
# calibrated 2026-11-18 (calibrate_jitter.py, 8 nights, LOSO, causal): 0.55 -> kappa 0.84, 0.65 -> 0.78, 0.80 -> 0.69
SYNTH_JITTER = 0.65

OUT = "./out"
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def db_to_gain(db):
    db = min(db, MAX_DB_SPL)
    return float(min(1.0, 10 ** ((db - CALIBRATION_DB_AT_FULL_SCALE) / 20)))


# ----------------------------------------------------------------- signal processing
def clean(x, fs, causal=False, band=BANDPASS_HZ):
    """Band-pass + mains notch.  causal=False -> zero-phase (needs the future),
    causal=True -> sosfilt (what a real-time device can do)."""
    nyq = fs / 2
    sos = butter(BANDPASS_ORDER, [band[0] / nyq, min(band[1], 0.95 * nyq) / nyq],
                 "bandpass", output="sos")
    f = sosfilt if causal else sosfiltfilt
    y = f(sos, x, axis=-1)
    if MAINS_HZ < nyq:
        sos_n = tf2sos(*iirnotch(MAINS_HZ, 30, fs))
        y = f(sos_n, y, axis=-1)
    return y


def band_power(psd, freqs, band):
    m = (freqs >= band[0]) & (freqs < band[1])
    return psd[..., m].mean(axis=-1)


def mt_psd(windows, fs, NW=1.5, K=2):
    """Multitaper PSD (DPSS tapers) - own implementation so MNE is not required."""
    n = windows.shape[1]
    tapers = dpss(n, NW, Kmax=K)
    spec = np.fft.rfft(windows[:, None, :] * tapers[None], axis=-1)
    return (np.abs(spec) ** 2).mean(1) / fs, np.fft.rfftfreq(n, 1 / fs)


def gamma_ratios(windows, fs, return_gamma=False):
    psd, f = mt_psd(windows, fs)
    g, a, t = (band_power(psd, f, BANDS[b]) for b in ("gamma", "alpha", "theta"))
    r = g / (a + t + 1e-12)
    return (r, g) if return_gamma else r


def epoch_features(sig, fs, causal=False):
    n = int(EPOCH_S * fs)
    ep = clean(sig, fs, causal)[: len(sig) // n * n].reshape(-1, n)
    f, p = welch(ep, fs, nperseg=int(4 * fs))
    bp = np.stack([band_power(p, f, BANDS[b]) for b in FEATURE_BANDS], 1)
    total = bp.sum(1, keepdims=True)
    X = np.hstack([np.log(bp / total), np.log(total),
                   np.log(bp[:, [0]] / bp[:, [4]]),
                   np.log(bp[:, [1]] / bp[:, [2]]),
                   np.log(ep.std(1, keepdims=True))])
    prev = np.vstack([X[:1], X[:-1]])
    return np.hstack([prev, X])


# ----------------------------------------------------------------- data
def fake_night(seed, fs=100, hours=6.0, jit=SYNTH_JITTER):
    """Synthetic night (from the prototype).  Per-epoch band amplitude jitter widened
    so stage separability is realistic rather than perfect."""
    r = np.random.default_rng(seed)
    per_min = 2
    st, c = ["W"] * 30, 0
    while len(st) < hours * 120:
        for s, m in [("N1", 5), ("N2", 25), ("N3", max(2, 25 - 8 * c)), ("N2", 15), ("REM", 10 + 8 * c)]:
            st += [s] * int(max(1, m * r.uniform(0.7, 1.3)) * per_min)
        c += 1
    st = st[: int(hours * 120)]
    amp = {"W": (4, 4, 14, 1, 6), "N1": (8, 12, 4, 1, 3), "N2": (14, 10, 3, 3, 2),
           "N3": (55, 8, 2, 1, 1), "REM": (6, 10, 4, 1, 5)}
    bands = [(0.5, 2.5), (4, 8), (8, 12), (12, 15), (15, 30)]
    n = EPOCH_S * fs
    f = np.fft.rfftfreq(n, 1 / fs)
    scale = r.uniform(0.7, 1.4)
    out = []
    for s in st:
        x = 2.0 * r.standard_normal(n)
        for a, (lo_, hi_) in zip(amp[s], bands):
            sp = np.fft.rfft(r.standard_normal(n)); sp[(f < lo_) | (f > hi_)] = 0
            b = np.fft.irfft(sp, n)
            x += a * np.exp(r.normal(0, jit)) * b / b.std()
        out.append(scale * x)
    return np.concatenate(out), st, fs


STAGE_MAP = {"Sleep stage W": "W", "Sleep stage 1": "N1", "Sleep stage 2": "N2",
             "Sleep stage 3": "N3", "Sleep stage 4": "N3", "Sleep stage R": "REM"}


def load_sleep_edf(subject):
    import mne
    from mne.datasets.sleep_physionet.age import fetch_data
    psg, hyp = fetch_data(subjects=[subject], recording=[1], on_missing="warn")[0]
    raw = mne.io.read_raw_edf(psg, include=["EEG Fpz-Cz"], preload=True)
    fs = raw.info["sfreq"]
    sig = raw.get_data()[0] * 1e6
    ann = mne.read_annotations(hyp)
    labels = np.full(len(sig) // int(EPOCH_S * fs), None, dtype=object)
    for onset, dur, desc in zip(ann.onset, ann.duration, ann.description):
        if desc in STAGE_MAP:
            first = int(onset // EPOCH_S)
            labels[first:first + int(dur // EPOCH_S)] = STAGE_MAP[desc]
    asleep = [i for i, s in enumerate(labels) if s not in (None, "W")]
    lo, hi = max(0, asleep[0] - 60), min(len(labels), asleep[-1] + 61)
    labels = labels[lo:hi]
    sig = sig[int(lo * EPOCH_S * fs): int(hi * EPOCH_S * fs)]
    labels = np.where(np.array([s is not None for s in labels]), labels, "W")
    return sig, list(labels), fs


def band_noise(n, fs, lo, hi, rng):
    sp = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / fs)
    sp[(f < lo) | (f > hi)] = 0
    return np.fft.irfft(sp, n)


def _inject(sig, fs, rng, n, lo, hi, amp_uv, dur_range):
    sig = sig.copy()
    secs = len(sig) // int(fs)
    mask = np.zeros(secs, bool)
    starts = rng.choice(np.arange(20 * 60, secs - 300), n, replace=False)
    for s0 in starts:
        dur = int(rng.integers(*dur_range))
        b = band_noise(int(dur * fs), fs, lo, hi, rng)
        b = amp_uv * b / b.std()
        ramp = np.arange(len(b))
        b *= np.minimum(1, np.minimum(ramp, ramp[::-1]) / fs)
        sig[int(s0 * fs): int(s0 * fs) + len(b)] += b
        mask[s0: s0 + dur] = True
    return sig, mask


def add_flares(sig, fs, rng, n_flares=25, amp_uv=4.0):
    return _inject(sig, fs, rng, n_flares, 30, 45, amp_uv, (60, 240))


def add_emg(sig, fs, rng, n_bursts=25, amp_uv=5.4, lo=20, hi=None):
    return _inject(sig, fs, rng, n_bursts, lo, hi or 0.95 * fs / 2, amp_uv, (10, 60))


# ----------------------------------------------------------------- controller
class Controller:
    """Prototype controller + v3 safety options."""

    def __init__(self, classes, thr=3.0, gate_n3=False, fast_fade=False, allow_p=None, gamma_gate=None):
        self.classes = list(classes)
        self.i_n3 = self.classes.index("N3") if "N3" in self.classes else None
        self.i_ok = [self.classes.index(s) for s in ALLOWED_STAGES if s in self.classes]
        self.thr, self.gate_n3, self.fast_fade = thr, gate_n3, fast_fade
        self.allow_p, self.gamma_gate = allow_p, gamma_gate
        self.history = {s: [] for s in STAGES}
        self.g_history = {s: [] for s in STAGES}
        self.recent, self.g_recent = [], []
        self.stage, self.p_n3, self.p_ok = "W", 0.0, 0.0
        self.high_run = self.low_run = 0
        self.sound_on, self.volume = False, 0.0
        self.target_gain = db_to_gain(THERAPY_DB_SPL)

    def new_epoch(self, proba_row):
        self.stage = self.classes[int(np.argmax(proba_row))]
        self.p_n3 = float(proba_row[self.i_n3]) if self.i_n3 is not None else 0.0
        self.p_ok = float(sum(proba_row[i] for i in self.i_ok))

    def step(self, ratio, artifact, gamma=None):
        allowed = self.stage in ALLOWED_STAGES
        if self.gate_n3 and self.p_n3 >= N3_BLOCK_P:
            allowed = False
        if self.allow_p is not None and self.p_ok < self.allow_p:
            allowed = False
        hist, ghist = self.history[self.stage], self.g_history[self.stage]
        if not artifact:
            self.recent = (self.recent + [ratio])[-SMOOTH_WINDOWS:]
            ratio = sum(self.recent) / len(self.recent)
            high = len(hist) >= 60 and ratio > self.thr * np.median(hist)
            if self.gamma_gate is not None:
                self.g_recent = (self.g_recent + [gamma])[-SMOOTH_WINDOWS:]
                g = sum(self.g_recent) / len(self.g_recent)
                high = high and len(ghist) >= 60 and g > self.gamma_gate * np.median(ghist)
            if high:
                self.high_run += 1; self.low_run = 0
            else:
                self.low_run += 1; self.high_run = 0
                hist.append(ratio); del hist[:-BASELINE_WINDOWS]
                if self.gamma_gate is not None:
                    ghist.append(g); del ghist[:-BASELINE_WINDOWS]
            if allowed and self.high_run >= ON_WINDOWS:
                self.sound_on = True
            if self.low_run >= OFF_WINDOWS:
                self.sound_on = False
        if not allowed:
            self.sound_on = False
        if self.sound_on:
            self.volume = min(1.0, self.volume + 1 / FADE_IN_S)
        else:
            fade = FAST_FADE_S if (self.fast_fade and not allowed) else FADE_OUT_S
            self.volume = max(0.0, self.volume - 1 / fade)
        return self.volume * self.target_gain


VERSIONS = {
    "v1 original":          dict(mode="zerophase", lag=False, gate_n3=False, fast_fade=False),
    "v2 causal":            dict(mode="causal",    lag=True,  gate_n3=False, fast_fade=False),
    "v3a fast-fade only":   dict(mode="causal",    lag=True,  gate_n3=False, fast_fade=True),
    "v3b N3-gate only":     dict(mode="causal",    lag=True,  gate_n3=True,  fast_fade=False),
    "v3 safety-tuned":      dict(mode="causal",    lag=True,  gate_n3=True,  fast_fade=True),
    # added after the first full run showed (a) leaks are REM mis-staged as N1/N2 and
    # (b) spontaneous triggers come from dips in alpha+theta, not from gamma
    "v4 stage-confidence":  dict(mode="causal",    lag=True,  gate_n3=True,  fast_fade=True, allow_p=ALLOW_P),
    "v5 gamma-rise gate":   dict(mode="causal",    lag=True,  gate_n3=True,  fast_fade=True, allow_p=ALLOW_P,
                                 gamma_gate=GAMMA_GATE),
}


# ----------------------------------------------------------------- pipeline pieces
def night_feats(night, mode):
    key = f"feats_{mode}"
    if key not in night:
        night[key] = epoch_features(night["sig"], night["fs"], mode == "causal")
    return night[key]


def prepare(night, mode, flare_amp, seed, emg_amp=None, placement_only=False):
    """flare_amp > 0 injects flares; placement_only=True records WHERE they would go but injects
    nothing (null / chance-level control: any 'catch' is then pure luck)."""
    sig, st, fs = night["sig"], night["st"], night["fs"]
    x, fmask = sig, np.zeros(len(sig) // int(fs), bool)
    if flare_amp:
        xf, fmask = add_flares(x, fs, np.random.default_rng(10_000 + seed), amp_uv=flare_amp)
        if not placement_only:
            x = xf
    if emg_amp:
        x, _ = add_emg(x, fs, np.random.default_rng(20_000 + seed), amp_uv=emg_amp)
    causal = mode == "causal"
    feats = epoch_features(x, fs, causal)
    n_sec = len(feats) * EPOCH_S
    win = int(GAMMA_WINDOW_S * fs)
    windows = clean(x, fs, causal)[: n_sec * win].reshape(n_sec, win)
    ratios, gamma = gamma_ratios(windows, fs, return_gamma=True)
    return dict(feats=feats, n_sec=n_sec, mask=fmask[:n_sec], ratios=ratios, gamma=gamma,
                artifacts=np.abs(windows).max(1) > ARTIFACT_UV,
                true_sec=np.repeat(np.array(st[: len(feats)], dtype=object), EPOCH_S), fs=fs)


def simulate(prep, proba, classes, cfg, thr=3.0):
    ctl = Controller(classes, thr, cfg["gate_n3"], cfg["fast_fade"], cfg.get("allow_p"), cfg.get("gamma_gate"))
    n = prep["n_sec"]
    ratios, arts, gam = prep["ratios"].tolist(), prep["artifacts"].tolist(), prep["gamma"].tolist()
    gain, pred = np.zeros(n), np.empty(n, dtype=object)
    for sec in range(n):
        if sec % EPOCH_S == 0:
            k = sec // EPOCH_S
            ctl.new_epoch(proba[max(0, k - 1) if cfg["lag"] else k])
        gain[sec] = ctl.step(ratios[sec], arts[sec], gam[sec])
        pred[sec] = ctl.stage
    return gain, pred


def metrics(prep, gain):
    n, true_sec, mask = prep["n_sec"], prep["true_sec"], prep["mask"]
    playing = gain > 0
    allowed_true = np.isin(true_sec, list(ALLOWED_STAGES))
    fa, fb = mask & allowed_true, mask & ~allowed_true
    starts = np.flatnonzero(np.diff(np.r_[0, mask.astype(int)]) == 1)
    n_fl = n_ca = 0
    lat = []
    for s0 in starts:
        if allowed_true[s0]:
            n_fl += 1
            hit = np.flatnonzero(playing[s0: s0 + 240])
            if len(hit):
                n_ca += 1; lat.append(int(hit[0]))
    # sound in the first 40 s after a flare ends is the designed hang-over (20 s OFF_WINDOWS + fade),
    # not a spontaneous trigger; count it separately
    near = mask.copy()
    for e in np.flatnonzero(np.diff(np.r_[mask.astype(int), 0]) == -1):
        near[e + 1: e + 41] = True
    return dict(n_flares=n_fl, n_caught=n_ca, lat=lat,
                fa_sec=int(fa.sum()), fa_played=int((playing & fa).sum()),
                fb_sec=int(fb.sum()), fb_played=int((playing & fb).sum()),
                false_alarm_sec=int((playing & ~mask).sum()),
                spont_sec=int((playing & ~near).sum()), n_sec=n,
                n3_sound_sec=int((playing & (true_sec == "N3")).sum()),
                blocked_sound_sec=int((playing & ~allowed_true).sum()),
                max_db=float(20 * np.log10(gain.max() + 1e-12) + CALIBRATION_DB_AT_FULL_SCALE))


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def summarize(ms):
    k, n = sum(m["n_caught"] for m in ms), sum(m["n_flares"] for m in ms)
    lo, hi = wilson(k, n)
    per = lambda f: np.array([f(m) for m in ms], float)
    fa = per(lambda m: 100 * m["false_alarm_sec"] / m["n_sec"])
    sp = per(lambda m: 100 * m["spont_sec"] / m["n_sec"])
    n3 = per(lambda m: m["n3_sound_sec"])
    fb = per(lambda m: 100 * m["fb_played"] / max(1, m["fb_sec"]))
    bl = per(lambda m: m["blocked_sound_sec"] / 60)
    lat = [x for m in ms for x in m["lat"]]
    return dict(caught=k, flares=n, caught_pct=100 * k / max(1, n), ci_lo=100 * lo, ci_hi=100 * hi,
                cover_pct=100 * sum(m["fa_played"] for m in ms) / max(1, sum(m["fa_sec"] for m in ms)),
                blocked_flare_sound_pct=(fb.mean(), fb.std()),
                false_alarm_pct=(fa.mean(), fa.std()), spont_pct=(sp.mean(), sp.std()),
                n3_sec=(n3.mean(), n3.std()), blocked_sound_min=(bl.mean(), bl.std()),
                median_latency_s=float(np.median(lat)) if lat else float("nan"),
                max_db=max(m["max_db"] for m in ms))


# ----------------------------------------------------------------- extra experiments
def passband_check(path):
    configs = [("spec: fs 250, 0.5-50 Hz", 250, (0.5, 50)),
               ("Sleep-EDF: fs 100, 0.5-47.5 Hz", 100, (0.5, 50)),
               ("proposed: fs 250, 0.5-70 Hz", 250, (0.5, 70))]
    fr = np.array([30, 35, 40, 45])
    rows, plt_data = [], []
    for name, fs, band in configs:
        nyq = fs / 2
        sos = butter(BANDPASS_ORDER, [band[0] / nyq, min(band[1], 0.95 * nyq) / nyq], "bandpass", output="sos")
        w, h = sosfreqz(sos, worN=2048, fs=fs)
        gain_db = 20 * np.log10(np.abs(h) ** 2 + 1e-12)       # zero-phase (filtfilt) amplitude gain
        at = np.interp(fr, w, gain_db)
        rows.append((name, [round(float(v), 2) for v in at]))
        plt_data.append((name, w, gain_db))
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for name, w, g in plt_data:
        ax.plot(w, g, label=name)
    ax.axvspan(30, 45, color="orange", alpha=0.25, label="gamma band (30-45 Hz)")
    ax.set_xlim(0, 100); ax.set_ylim(-30, 2)
    ax.set_xlabel("frequency (Hz)"); ax.set_ylabel("zero-phase amplitude gain (dB)")
    ax.set_title("Passband check: does the filter attenuate the band we detect?")
    ax.legend(fontsize=8); plt.tight_layout(); plt.savefig(path, dpi=130); plt.close()
    return rows


def emg_discriminator(seeds=3):
    """250 Hz mini-experiment: gamma-only detector vs gamma + high-band (65-95 Hz) muscle check."""
    fs = 250
    res = dict(A=dict(flare=[0, 0], emg=[0, 0], quiet=[0, 0]), B=dict(flare=[0, 0], emg=[0, 0], quiet=[0, 0]))
    for sd in range(seeds):
        sig, st, _ = fake_night(900 + sd, fs=fs, hours=3.0)
        x, fm = add_flares(sig, fs, np.random.default_rng(1 + sd), n_flares=12, amp_uv=4.0)
        x, em = add_emg(x, fs, np.random.default_rng(50 + sd), n_bursts=12, amp_uv=10.2, lo=20, hi=118)
        cl = clean(x, fs, causal=True, band=(0.5, 110))
        n_sec = len(cl) // fs
        w = cl[: n_sec * fs].reshape(n_sec, fs)
        psd, f = mt_psd(w, fs)
        at = band_power(psd, f, BANDS["alpha"]) + band_power(psd, f, BANDS["theta"]) + 1e-12
        rg = band_power(psd, f, BANDS["gamma"]) / at
        rh = band_power(psd, f, (65, 95)) / at
        sm = lambda v: np.convolve(v, np.ones(10) / 10, "full")[:n_sec]           # trailing mean
        rg, rh = sm(rg), sm(rh)
        fm, em = fm[:n_sec], em[:n_sec]
        quiet = ~fm & ~em
        quiet[:30] = False
        bg, bh = np.median(rg[quiet]), np.median(rh[quiet])
        A = rg > 3 * bg
        B = A & (rh < 2 * bh)
        for name, d in (("A", A), ("B", B)):
            for key, m in (("flare", fm & ~em), ("emg", em & ~fm), ("quiet", quiet)):
                res[name][key][0] += int(d[m].sum()); res[name][key][1] += int(m.sum())
    return {k: {kk: (v[0], v[1], 100 * v[0] / max(1, v[1])) for kk, v in d.items()} for k, d in res.items()}


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", type=int, default=8)
    ap.add_argument("--hours", type=float, default=6.0)
    ap.add_argument("--real", action="store_true", help="use Sleep-EDF through MNE")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    out = lambda name: os.path.join(args.out, name)

    # ---- data
    src = "SYNTHETIC"
    nights = []
    for s in range(args.subjects):
        if args.real:
            sig, st, fs = load_sleep_edf(s); src = "Sleep-EDF"
        else:
            sig, st, fs = fake_night(s, hours=args.hours)
        nights.append(dict(sig=sig, st=st, fs=fs))
    log(f"data source: {src}; {len(nights)} nights, {len(nights[0]['st']) / 120:.1f} h each (subject 0)")
    tag = f"[{src} data]"

    # ---- sleep stagers, leave-one-subject-out, one set per filter mode
    stagers, stager_eval = {}, {}
    for mode in ("zerophase", "causal"):
        accs, kaps = [], []
        for i in range(len(nights)):
            tr = [j for j in range(len(nights)) if j != i]
            X = np.vstack([night_feats(nights[j], mode) for j in tr])
            y = np.concatenate([nights[j]["st"] for j in tr])
            rf = RandomForestClassifier(n_estimators=100, min_samples_leaf=3, class_weight="balanced",
                                        n_jobs=1, random_state=0).fit(X, y)
            stagers[(i, mode)] = rf
            yh = rf.predict(night_feats(nights[i], mode))
            accs.append(accuracy_score(nights[i]["st"], yh)); kaps.append(cohen_kappa_score(nights[i]["st"], yh))
        stager_eval[mode] = (float(np.mean(accs)), float(np.std(accs)), float(np.mean(kaps)), float(np.std(kaps)))
        log(f"stager LOSO [{mode}]: acc {np.mean(accs):.1%} +/- {np.std(accs):.1%}, kappa {np.mean(kaps):.2f} +/- {np.std(kaps):.2f}")

    # ---- cache prepared nights  (amp, seed, mode)
    cache = {}

    def get_prep(i, mode, amp, seed, null=False):
        """seed is per subject (100*i + seed) so every night gets its own flare placement.
        null=True: same placement, nothing injected -> chance-level 'catch' rate."""
        k = (i, mode, amp, seed, null)
        if k not in cache:
            prep = prepare(nights[i], mode, amp, 100 * i + seed, placement_only=null)
            rf = stagers[(i, mode)]
            prep["proba"], prep["classes"] = rf.predict_proba(prep["feats"]), rf.classes_
            cache[k] = prep
        return cache[k]

    def run_set(cfg, amp, thr, seeds, null=False):
        ms = []
        for i in range(len(nights)):
            for sd in seeds:
                p = get_prep(i, cfg["mode"], amp, sd, null)
                ms.append(metrics(p, simulate(p, p["proba"], p["classes"], cfg, thr)[0]))
        return ms

    # ---- 1) version comparison  (amp 4 uV, thr 3, two flare placements per subject)
    #         + chance level: same flare windows, no flare injected
    amp0, thr0, seeds = 4.0, 3.0, (0, 1)
    ver_res, ver_sum = {}, {}
    for vname, cfg in VERSIONS.items():
        ms = run_set(cfg, amp0, thr0, seeds)
        ver_res[vname], ver_sum[vname] = ms, summarize(ms)
        s = ver_sum[vname]
        ch = summarize(run_set(cfg, amp0, thr0, seeds, null=True))
        s["chance_caught_pct"], s["chance_ci"] = ch["caught_pct"], (ch["ci_lo"], ch["ci_hi"])
        log(f"{vname:20s} caught {s['caught']}/{s['flares']} ({s['caught_pct']:.0f}%, chance {ch['caught_pct']:.0f}%)  "
            f"cover {s['cover_pct']:.0f}%  blocked-stage flare sound {s['blocked_flare_sound_pct'][0]:.1f}%  "
            f"false alarm {s['false_alarm_pct'][0]:.1f}% (spontaneous {s['spont_pct'][0]:.1f}%)  "
            f"N3 sound {s['n3_sec'][0]:.0f}s/night  latency {s['median_latency_s']:.0f}s")

    # ---- 2) sweep: flare strength x threshold, for v3 and the final v5
    sweep = []
    for vname in ("v3 safety-tuned", "v5 gamma-rise gate"):
        for thr in (2.0, 3.0, 4.0):
            ch = summarize(run_set(VERSIONS[vname], 4.0, thr, (0,), null=True))["caught_pct"]
            for amp in (1.0, 2.0, 4.0):
                s = summarize(run_set(VERSIONS[vname], amp, thr, (0,)))
                sweep.append(dict(version=vname, amp=amp, thr=thr,
                                  **{k: s[k] for k in ("caught", "flares", "caught_pct", "ci_lo", "ci_hi")},
                                  chance_caught_pct=ch, false_alarm_pct=s["false_alarm_pct"][0],
                                  spont_pct=s["spont_pct"][0], n3_sec=s["n3_sec"][0]))
                log(f"sweep {vname[:2]} amp {amp} uV thr {thr}: caught {s['caught_pct']:.0f}% ({s['caught']}/{s['flares']}, "
                    f"chance {ch:.0f}%), false alarm {s['false_alarm_pct'][0]:.1f}% (spont {s['spont_pct'][0]:.1f}%), "
                    f"N3 {s['n3_sec'][0]:.0f}s")

    # ---- 3) EMG negative control (fs as loaded, no flares, with vs without muscle bursts), v3 and v5
    emg = {}
    for vname in ("v3 safety-tuned", "v5 gamma-rise gate"):
        for label, emg_amp in (("no muscle bursts", None), ("with muscle bursts", 5.4)):
            ms = []
            for i in range(len(nights)):
                p = prepare(nights[i], "causal", None, 100 * i, emg_amp=emg_amp)
                rf = stagers[(i, "causal")]
                gain, _ = simulate(p, rf.predict_proba(p["feats"]), rf.classes_, VERSIONS[vname], 3.0)
                ms.append(metrics(p, gain))
            key = f"{vname.split()[0]} {label}"
            emg[key] = float(np.mean([100 * m["false_alarm_sec"] / m["n_sec"] for m in ms]))
            log(f"EMG control [{key}]: sound playing {emg[key]:.2f}% of the night (no real flares present)")

    # ---- 4) 250 Hz EMG discriminator  + passband check
    disc = emg_discriminator()
    log("250 Hz discriminator  (% of seconds flagged)  A = gamma only | B = gamma + high-band muscle check")
    for d in ("A", "B"):
        log(f"   {d}: flare {disc[d]['flare'][2]:.0f}%  muscle {disc[d]['emg'][2]:.0f}%  quiet {disc[d]['quiet'][2]:.1f}%")
    pb = passband_check(out("fig3_passband.png"))
    for name, v in pb:
        log(f"passband {name}: gain at 30/35/40/45 Hz = {v} dB")

    # ---- figures
    names = list(VERSIONS)
    colors = ["#888", "#e08a00", "#7aa6d6", "#7aa6d6", "#1f77b4", "#2ca02c", "#17611f"]
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
    panels = [("Flare-ups caught (%)", lambda s: s["caught_pct"], lambda s: (s["caught_pct"] - s["ci_lo"], s["ci_hi"] - s["caught_pct"])),
              ("Sound in true N3 (s/night)", lambda s: s["n3_sec"][0], lambda s: (s["n3_sec"][1], s["n3_sec"][1])),
              ("Flare sound in blocked stages (%)", lambda s: s["blocked_flare_sound_pct"][0], lambda s: (s["blocked_flare_sound_pct"][1],) * 2),
              ("False-alarm sound (% of night)", lambda s: s["false_alarm_pct"][0], lambda s: (s["false_alarm_pct"][1],) * 2)]
    for j, (a, (ttl, f, e)) in enumerate(zip(ax, panels)):
        v = [f(ver_sum[n]) for n in names]
        err = np.array([e(ver_sum[n]) for n in names]).T
        a.bar(range(len(names)), v, yerr=np.clip(err, 0, None), color=colors, capsize=3)
        if j == 0:
            a.plot(range(len(names)), [ver_sum[n]["chance_caught_pct"] for n in names], "k_", ms=18, mew=2,
                   label="chance (no flare injected)")
            a.legend(fontsize=7, loc="lower left")
        if j == 3:
            a.bar(range(len(names)), [ver_sum[n]["spont_pct"][0] for n in names], color="none", edgecolor="k",
                  hatch="//", label="spontaneous part")
            a.legend(fontsize=7)
        a.set_xticks(range(len(names))); a.set_xticklabels([n.split(" ")[0] for n in names], fontsize=8)
        a.set_title(ttl, fontsize=9)
    fig.suptitle(f"Design iterations, leave-one-subject-out, {len(nights)} nights x {len(seeds)} flare placements {tag}", fontsize=10)
    plt.tight_layout(); plt.savefig(out("fig1_version_comparison.png"), dpi=130); plt.close()

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    for k, vname in enumerate(("v3 safety-tuned", "v5 gamma-rise gate")):
        for amp, c in zip((1.0, 2.0, 4.0), ("#d62728", "#e08a00", "#1f77b4")):
            pts = [r for r in sweep if r["amp"] == amp and r["version"] == vname]
            ax[k].plot([r["false_alarm_pct"] for r in pts], [r["caught_pct"] for r in pts], "o-", color=c, label=f"flare {amp:g} uV")
            for r in pts:
                ax[k].annotate(f"x{r['thr']:g}", (r["false_alarm_pct"], r["caught_pct"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ch = [r for r in sweep if r["amp"] == 4.0 and r["version"] == vname]
        ax[k].plot([r["false_alarm_pct"] for r in ch], [r["chance_caught_pct"] for r in ch], "k--", lw=1, label="chance (no flare)")
        ax[k].set_xlabel("false-alarm sound (% of night)"); ax[k].set_ylabel("flare-ups caught (%)"); ax[k].set_ylim(0, 105)
        ax[k].set_title(f"{vname}: label = threshold factor", fontsize=9); ax[k].legend(fontsize=7)
    lab = list(emg)
    ax[2].bar(range(len(lab)), [emg[k] for k in lab], color=["#1f77b4", "#d62728"] * 2)
    ax[2].set_xticks(range(len(lab))); ax[2].set_xticklabels([l.replace(" muscle", "\nmuscle") for l in lab], fontsize=7)
    ax[2].set_ylabel("sound playing, % of night"); ax[2].set_title("Muscle (EMG) negative control: no real flares present", fontsize=9)
    fig.suptitle(tag, fontsize=9); plt.tight_layout(); plt.savefig(out("fig2_sweep_and_emg.png"), dpi=130); plt.close()

    # timeline of one night under the final version  (same layout as the prototype figure)
    final = "v5 gamma-rise gate"
    p = get_prep(0, "causal", amp0, 0)
    gain, pred = simulate(p, p["proba"], p["classes"], VERSIONS[final], thr0)
    order = {s: i for i, s in enumerate(["N3", "N2", "N1", "REM", "W"])}
    hrs = np.arange(p["n_sec"]) / 3600
    fig, ax = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
    ax[0].plot(hrs, [order[s] for s in p["true_sec"]], lw=1, label="true")
    ax[0].plot(hrs, [order[s] for s in pred], lw=1, alpha=0.7, label="predicted (causal)")
    ax[0].set_yticks(range(5), list(order)); ax[0].legend(loc="upper right"); ax[0].set_title(f"Sleep stages {tag}")
    r = np.convolve(p["ratios"], np.ones(10) / 10, "same")
    ax[1].semilogy(hrs, r, lw=0.5, color="k")
    ax[1].fill_between(hrs, r.min(), r.max(), where=p["mask"], color="red", alpha=0.2, label="simulated flare-up")
    ax[1].set_title("Gamma / (alpha + theta), 10 s average"); ax[1].legend(loc="upper right")
    ax[2].plot(hrs, 20 * np.log10(np.maximum(gain, 1e-6)) + CALIBRATION_DB_AT_FULL_SCALE, color="tab:green")
    ax[2].axhline(MAX_DB_SPL, ls="--", color="r", lw=1, label="65 dB cap")
    ax[2].set_ylim(20, 70); ax[2].set_ylabel("dB SPL"); ax[2].set_xlabel("hours into the night")
    ax[2].set_title(f"Therapy sound volume ({final})"); ax[2].legend(loc="upper right")
    plt.tight_layout(); plt.savefig(out("fig4_final_night.png"), dpi=130); plt.close()

    # ---- version log table (markdown)
    L = [f"Data: {src}, {len(nights)} nights x {len(seeds)} flare placements, flare {amp0:g} uV, threshold x{thr0:g}. "
         f"Mean +/- SD across night-runs; catch rate with Wilson 95% CI.", "",
         "| version | flares caught | 95% CI | chance catch | flare-sec covered | flare sound in blocked stages | "
         "sound in true N3 (s/night) | false-alarm sound (% night) | of which spontaneous | median latency (s) | max dB |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        s = ver_sum[n]
        L.append(f"| {n} | {s['caught']}/{s['flares']} ({s['caught_pct']:.0f}%) | {s['ci_lo']:.0f}-{s['ci_hi']:.0f}% | "
                 f"{s['chance_caught_pct']:.0f}% | {s['cover_pct']:.0f}% | "
                 f"{s['blocked_flare_sound_pct'][0]:.1f} +/- {s['blocked_flare_sound_pct'][1]:.1f}% | "
                 f"{s['n3_sec'][0]:.0f} +/- {s['n3_sec'][1]:.0f} | {s['false_alarm_pct'][0]:.1f} +/- {s['false_alarm_pct'][1]:.1f} | "
                 f"{s['spont_pct'][0]:.1f} +/- {s['spont_pct'][1]:.1f} | {s['median_latency_s']:.0f} | {s['max_db']:.1f} |")
    open(out("version_log.md"), "w").write("\n".join(L) + "\n")

    # ---- save everything
    def clean_json(o):
        if isinstance(o, dict):
            return {str(k): clean_json(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean_json(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return o
    json.dump(clean_json(dict(data_source=src, n_nights=len(nights), stager_loso=stager_eval, versions=ver_sum,
                              sweep=sweep, emg_control=emg, emg_discriminator_250hz=disc, passband_db=pb)),
              open(out("results.json"), "w"), indent=1)
    log("done")


if __name__ == "__main__":
    main()
