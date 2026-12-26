"""Find SYNTH_JITTER so the LOSO stager kappa on synthetic nights is ~0.78 (the real Sleep-EDF value)."""
import sys
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, cohen_kappa_score
import tinnitus_iterate as T

N = int(sys.argv[1]) if len(sys.argv) > 1 else 8
for jit in [float(j) for j in (sys.argv[2:] or ["0.55", "0.6", "0.65", "0.7", "0.75", "0.8"])]:
    nights = [T.fake_night(s, hours=6.0, jit=jit) for s in range(N)]
    feats = [T.epoch_features(sig, fs, causal=True) for sig, _, fs in nights]
    accs, kaps = [], []
    for i in range(N):
        tr = [j for j in range(N) if j != i]
        rf = RandomForestClassifier(n_estimators=100, min_samples_leaf=3, class_weight="balanced",
                                    n_jobs=-1, random_state=0).fit(np.vstack([feats[j] for j in tr]),
                                                                    np.concatenate([nights[j][1] for j in tr]))
        yh = rf.predict(feats[i])
        accs.append(accuracy_score(nights[i][1], yh)); kaps.append(cohen_kappa_score(nights[i][1], yh))
    print(f"jit {jit:.2f}: acc {np.mean(accs):.1%} +/- {np.std(accs):.1%}  kappa {np.mean(kaps):.3f} +/- {np.std(kaps):.3f}", flush=True)
