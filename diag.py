"""Diagnostics for the false-alarm rate and the blocked-stage leaks (synthetic data)."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import tinnitus_iterate as T

N = 8
nights = [dict(zip(("sig", "st", "fs"), T.fake_night(s))) for s in range(N)]
rfs = {}
for i in range(N):
    tr = [j for j in range(N) if j != i]
    rfs[i] = RandomForestClassifier(n_estimators=100, min_samples_leaf=3, class_weight="balanced", n_jobs=-1,
                                    random_state=0).fit(np.vstack([T.night_feats(nights[j], "causal") for j in tr]),
                                                        np.concatenate([nights[j]["st"] for j in tr]))
v2, v3 = T.VERSIONS["v2 causal"], T.VERSIONS["v3 safety-tuned"]

def oracle_proba(prep, classes):
    st = prep["true_sec"][::T.EPOCH_S]
    return np.array([[1.0 if c == s else 0.0 for c in classes] for s in st])

print("=== A. no flares injected: where does the sound come from? ===")
for i in range(N):
    p = T.prepare(nights[i], "causal", None, 0)
    rf = rfs[i]; pr = rf.predict_proba(p["feats"])
    g, _ = T.simulate(p, pr, rf.classes_, v3)
    go, _ = T.simulate(p, oracle_proba(p, rf.classes_), rf.classes_, v3)
    # how many sound-ON events and how long
    on = np.diff(np.r_[0, (g > 0).astype(int)]) == 1
    print(f"night {i}: playing {100*(g>0).mean():5.1f}% ({on.sum()} events)  with oracle stages {100*(go>0).mean():5.1f}%  "
          f"artifact windows {100*p['artifacts'].mean():.2f}%")

print("\n=== B. Does a spontaneous trigger line up with a per-epoch denominator dip? (night 0) ===")
p = T.prepare(nights[0], "causal", None, 0)
fs = p["fs"]; win = int(fs)
cl = T.clean(nights[0]["sig"], fs, True)[: p["n_sec"] * win].reshape(-1, win)
psd, f = T.mt_psd(cl, fs)
gam = T.band_power(psd, f, T.BANDS["gamma"]); den = T.band_power(psd, f, T.BANDS["alpha"]) + T.band_power(psd, f, T.BANDS["theta"])
ep = lambda v: v[: len(v) // 30 * 30].reshape(-1, 30).mean(1)
lg, ld = np.log(ep(gam)), np.log(ep(den))
print(f"per-epoch SD of log gamma power {lg.std():.2f},  of log (alpha+theta) power {ld.std():.2f}")
print(f"correlation of per-epoch log ratio with -log denominator: {np.corrcoef(lg-ld, -ld)[0,1]:.2f}")

print("\n=== C. Chance catch rate: flare windows scored on a night with NO flares injected ===")
for amp_label in ("v3 thr3",):
    k = n = 0
    for i in range(N):
        p = T.prepare(nights[i], "causal", None, 0)
        _, mask = T.add_flares(nights[i]["sig"], p["fs"], np.random.default_rng(10_000), amp_uv=4.0)   # placement only
        p["mask"] = mask[: p["n_sec"]]
        rf = rfs[i]
        g, _ = T.simulate(p, rf.predict_proba(p["feats"]), rf.classes_, v3)
        m = T.metrics(p, g); k += m["n_caught"]; n += m["n_flares"]
    print(f"{amp_label}: 'caught' {k}/{n} = {100*k/n:.0f}% with NO flare present (chance level)")

print("\n=== D. Blocked-stage leaks: stager error vs fade tail (4 uV flares) ===")
for label, cfg, use_oracle in (("v2 predicted stages", v2, False), ("v2 oracle stages", v2, True),
                               ("v3 predicted stages", v3, False), ("v3 oracle stages", v3, True)):
    fb = n3 = 0; fbs = 0
    for i in range(N):
        p = T.prepare(nights[i], "causal", 4.0, i)
        rf = rfs[i]
        pr = oracle_proba(p, rf.classes_) if use_oracle else rf.predict_proba(p["feats"])
        cfg2 = dict(cfg, lag=False) if use_oracle else cfg
        g, pred = T.simulate(p, pr, rf.classes_, cfg2)
        m = T.metrics(p, g); fb += m["fb_played"]; fbs += m["fb_sec"]; n3 += m["n3_sound_sec"]
    print(f"{label:22s} blocked-stage flare sound {100*fb/fbs:5.1f}%   N3 sound {n3/N:6.1f} s/night")

print("\n=== E. Which true stage is the blocked-stage flare sound in? which predicted stage did it? (v3) ===")
from collections import Counter
cnt = Counter()
for i in range(N):
    p = T.prepare(nights[i], "causal", 4.0, i)
    rf = rfs[i]
    g, pred = T.simulate(p, rf.predict_proba(p["feats"]), rf.classes_, v3)
    bad = (g > 0) & p["mask"] & ~np.isin(p["true_sec"], list(T.ALLOWED_STAGES))
    for t, q in zip(p["true_sec"][bad], pred[bad]):
        cnt[(t, q)] += 1
for (t, q), c in cnt.most_common():
    print(f"  true {t:3s} predicted {q:3s}: {c/N:6.1f} s/night")
