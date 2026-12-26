"""Pick ALLOW_P (v4) and GAMMA_GATE (v5) on TUNING nights (seeds 100-107), never on the test nights 0-11."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import tinnitus_iterate as T

N, SEEDS = 8, range(100, 108)
nights = [dict(zip(("sig", "st", "fs"), T.fake_night(s))) for s in SEEDS]
rfs = []
for i in range(N):
    tr = [j for j in range(N) if j != i]
    rfs.append(RandomForestClassifier(n_estimators=100, min_samples_leaf=3, class_weight="balanced", n_jobs=-1,
                                      random_state=0).fit(np.vstack([T.night_feats(nights[j], "causal") for j in tr]),
                                                          np.concatenate([nights[j]["st"] for j in tr])))
preps = {}
for i in range(N):
    for amp, null in ((4.0, False), (2.0, False), (4.0, True)):
        p = T.prepare(nights[i], "causal", amp, 500 + i, placement_only=null)
        p["proba"] = rfs[i].predict_proba(p["feats"]); p["classes"] = rfs[i].classes_
        preps[(i, amp, null)] = p

def run(cfg, amp, null=False):
    return T.summarize([T.metrics(p, T.simulate(p, p["proba"], p["classes"], cfg)[0])
                        for (i, a, n), p in preps.items() if a == amp and n == null])

base = T.VERSIONS["v3 safety-tuned"]
print(f"{'config':28s} {'caught4':>8s} {'caught2':>8s} {'chance':>7s} {'blkFlare%':>9s} {'N3 s':>6s} {'spontFA%':>8s} {'FA%':>6s}")
rows = [("v3 (reference)", base)]
rows += [(f"v4 allow_p {a}", dict(base, allow_p=a)) for a in (0.5, 0.6, 0.7, 0.8)]
rows += [(f"v5 allow_p 0.7 gamma x{g}", dict(base, allow_p=0.7, gamma_gate=g)) for g in (1.5, 2.0, 2.5, 3.0)]
for name, cfg in rows:
    s4, s2, s0 = run(cfg, 4.0), run(cfg, 2.0), run(cfg, 4.0, True)
    print(f"{name:28s} {s4['caught_pct']:7.0f}% {s2['caught_pct']:7.0f}% {s0['caught_pct']:6.0f}% "
          f"{s4['blocked_flare_sound_pct'][0]:8.1f}% {s4['n3_sec'][0]:6.0f} {s4['spont_pct'][0]:7.1f}% {s4['false_alarm_pct'][0]:5.1f}%",
          flush=True)

# final choice: v5 (gamma x2) over ALLOW_P and N3_BLOCK_P  (the table in docs/RESULTS.md)
print()
for a, b in ((0.7, 0.15), (0.8, 0.15), (0.8, 0.05), (0.9, 0.15)):
    T.N3_BLOCK_P = b
    cfg = dict(base, allow_p=a, gamma_gate=2.0)
    s4, s2, s0 = run(cfg, 4.0), run(cfg, 2.0), run(cfg, 4.0, True)
    print(f"v5 allow_p {a} n3_block {b}: caught4 {s4['caught_pct']:.0f}%  caught2 {s2['caught_pct']:.0f}%  "
          f"chance {s0['caught_pct']:.0f}%  cover {s4['cover_pct']:.0f}%  blocked {s4['blocked_flare_sound_pct'][0]:.1f}%  "
          f"N3 {s4['n3_sec'][0]:.0f}s  spont {s4['spont_pct'][0]:.1f}%", flush=True)
