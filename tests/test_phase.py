"""Reproduce waveform timing independently of the chosen sample grid."""

import json
import math

import numpy as np
import pytest

from gravwave.cli import main
from gravwave.physics import BinaryConfig, compute_spectrogram, simulate_event
from gravwave.presets import PRESETS


@pytest.mark.parametrize("key", PRESETS)
def test_refinement_at_matching_times(key):
    cfg = BinaryConfig.from_preset(key)
    lo, hi = (simulate_event(cfg, n_samples=n) for n in (513, 2049))
    assert lo.h_peak == hi.h_peak
    assert lo.h_peak >= np.max(np.abs(lo.h_plus))
    for name in ("phase_gw", "phase_orb", "separation_rs", "h_plus", "h_cross"):
        np.testing.assert_allclose(getattr(lo, name), getattr(hi, name)[::4], rtol=1e-11, atol=0)


@pytest.mark.parametrize("key", PRESETS)
def test_ring_clock_and_independent_frequency_integral(key):
    sim = simulate_event(BinaryConfig.from_preset(key), n_samples=32769)
    j = sim.merger_idx
    assert sim.t_rel[j-1] < 0 <= sim.t_rel[j]
    np.testing.assert_allclose(sim.phase_gw[j:], 2*math.pi*sim.f_qnm_hz*sim.t_rel[j:])
    # Dense numerical integration is independent of the piecewise primitives.
    increments = math.pi * (sim.freq_hz[:-1] + sim.freq_hz[1:]) * np.diff(sim.t_rel)
    phases = np.r_[0, np.cumsum(increments)]
    phases -= np.interp(0, sim.t_rel, phases)
    np.testing.assert_allclose(sim.phase_gw, phases, rtol=0, atol=5e-5)


def test_spectrogram_uses_actual_window_samples():
    sim = simulate_event(BinaryConfig.from_preset("gw150914-first"))
    times, _, _ = compute_spectrogram(sim, n_time_bins=37)
    assert np.isin(times, sim.t_rel).all()


def test_undersampled_series_does_not_produce_a_misleading_spectrum():
    cfg = BinaryConfig.from_preset("gw150914-first")
    with pytest.raises(ValueError, match="Nyquist"):
        compute_spectrogram(simulate_event(cfg, n_samples=50))
    with pytest.raises(ValueError, match="n_samples"):
        simulate_event(cfg, n_samples=1)


def test_cli_peak_is_distinct_from_grid_maximum(capsys):
    assert main(["analyze", "gw150914-first", "--samples", "513", "--json"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["samples"] == 513 and info["below_nyquist"]
    assert info["sampled_h_peak"] < info["h_peak"]
