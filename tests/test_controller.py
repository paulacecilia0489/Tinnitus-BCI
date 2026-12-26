"""Fast checks of the controller's safety rules and the experiment's controls.  Run: python -m pytest"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tinnitus_iterate as T

CLASSES = ["N1", "N2", "N3", "REM", "W"]


def proba(**p):
    return np.array([p.get(c, 0.0) for c in CLASSES])


def controller(version):
    cfg = T.VERSIONS[version]
    return T.Controller(CLASSES, 3.0, cfg["gate_n3"], cfg["fast_fade"], cfg.get("allow_p"), cfg.get("gamma_gate"))


def run(ctl, seconds, ratio, gamma):
    return [ctl.step(ratio, False, gamma) for _ in range(seconds)]


def playing_controller(version, stage):
    """Build a quiet baseline in `stage`, then a clear flare-up (ratio and gamma both x10)."""
    ctl = controller(version)
    ctl.new_epoch(stage)
    run(ctl, 120, 1.0, 1.0)
    run(ctl, 60, 10.0, 10.0)
    return ctl


@pytest.mark.parametrize("version", list(T.VERSIONS))
def test_flare_in_light_sleep_plays_at_therapy_level(version):
    ctl = playing_controller(version, proba(N2=1.0))
    assert ctl.sound_on
    gain = ctl.step(10.0, False, 10.0)
    db = 20 * np.log10(gain) + T.CALIBRATION_DB_AT_FULL_SCALE
    assert db == pytest.approx(T.THERAPY_DB_SPL)


def test_volume_is_capped():
    assert T.db_to_gain(200) == T.db_to_gain(T.MAX_DB_SPL)


@pytest.mark.parametrize("stage", ["N3", "REM", "W"])
def test_no_sound_when_stager_says_blocked_stage(stage):
    ctl = playing_controller("v5 gamma-rise gate", proba(**{stage: 1.0}))
    assert not ctl.sound_on and ctl.volume == 0


def test_v3_blocks_when_n3_is_likely_enough():
    p = proba(N2=0.80, N3=0.20)
    assert playing_controller("v2 causal", p).sound_on
    assert not playing_controller("v3 safety-tuned", p).sound_on


def test_v3_fades_out_fast_when_stage_becomes_blocked():
    def seconds_to_silence(version):
        ctl = playing_controller(version, proba(N2=1.0))
        ctl.new_epoch(proba(N3=1.0))
        return next(i for i, g in enumerate(run(ctl, 30, 10.0, 10.0), 1) if g < 1e-9)
    assert seconds_to_silence("v3 safety-tuned") <= T.FAST_FADE_S + 1
    assert seconds_to_silence("v2 causal") >= T.FADE_OUT_S


def test_v4_needs_confident_light_sleep():
    p = proba(N2=0.60, REM=0.40)
    assert playing_controller("v3 safety-tuned", p).sound_on
    assert not playing_controller("v4 stage-confidence", p).sound_on


def test_v5_ignores_ratio_rise_without_gamma_rise():
    """A dip in alpha+theta raises the ratio while gamma stays flat."""
    def plays(version):
        ctl = controller(version)
        ctl.new_epoch(proba(N2=1.0))
        run(ctl, 120, 1.0, 1.0)
        run(ctl, 60, 10.0, 1.0)
        return ctl.sound_on
    assert plays("v4 stage-confidence")
    assert not plays("v5 gamma-rise gate")


def test_causal_filter_cannot_see_the_future():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(3000)
    y = x.copy()
    y[2000:] += 100 * rng.standard_normal(1000)
    same = lambda causal: np.allclose(T.clean(x, 100, causal)[:2000], T.clean(y, 100, causal)[:2000])
    assert same(True)
    assert not same(False)      # v1's zero-phase filter does use future samples


def test_chance_control_injects_nothing_but_keeps_flare_times():
    sig, st, fs = T.fake_night(0, hours=2.0)
    night = dict(sig=sig, st=st, fs=fs)
    base = T.prepare(night, "causal", None, 0)
    null = T.prepare(night, "causal", 4.0, 0, placement_only=True)
    real = T.prepare(night, "causal", 4.0, 0)
    assert np.array_equal(base["ratios"], null["ratios"])
    assert null["mask"].any() and np.array_equal(null["mask"], real["mask"])
    assert not np.array_equal(real["ratios"], null["ratios"])


def test_previous_epoch_stage_is_used_when_lagged():
    n = 4 * T.EPOCH_S
    prep = dict(n_sec=n, ratios=np.ones(n), artifacts=np.zeros(n, bool), gamma=np.ones(n))
    p = np.array([proba(W=1), proba(N1=1), proba(N2=1), proba(N3=1)])
    _, now = T.simulate(prep, p, CLASSES, T.VERSIONS["v1 original"])
    _, lag = T.simulate(prep, p, CLASSES, T.VERSIONS["v2 causal"])
    assert list(now[::T.EPOCH_S]) == ["W", "N1", "N2", "N3"]
    assert list(lag[::T.EPOCH_S]) == ["W", "W", "N1", "N2"]
