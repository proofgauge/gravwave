import json

import numpy as np
import pytest

from gravwave.cli import main
from gravwave.physics import BinaryConfig, compute_spectrogram, simulate_event
from gravwave.presets import PRESETS


@pytest.mark.parametrize("key", PRESETS)
def test_dense_waveform_retains_physical_frequency_axis(key):
    config = BinaryConfig.from_preset(key)
    low, high = (simulate_event(config, n_samples=n) for n in (2049, 131073))
    t0, f0, s0 = compute_spectrogram(low, n_time_bins=17)
    t1, f1, s1 = compute_spectrogram(high, n_time_bins=17)
    np.testing.assert_allclose(t0, t1, rtol=1e-14, atol=0)
    np.testing.assert_allclose(f0, f1, rtol=1e-14, atol=0)
    assert f1[-1] >= high.f_peak_hz
    # The dominant ridge may shift by one frequency cell under refinement.
    assert np.max(np.abs(s0.argmax(axis=0) - s1.argmax(axis=0))) <= 1


def test_direct_hann_weighted_fourier_sum_including_edges():
    sim = simulate_event(BinaryConfig.from_preset("gw150914-first"), n_samples=2049)
    times, freqs, image = compute_spectrogram(sim, n_time_bins=9)
    half_duration = np.ptp(sim.t_rel) / 16
    amplitudes = []
    for center in times:
        dt = sim.t_rel - center
        window = np.where(abs(dt) <= half_duration, np.cos(np.pi * dt / (2 * half_duration))**2, 0)
        phase = np.exp(-2j * np.pi * freqs[:, None] * dt)
        amplitudes.append(np.abs(phase @ (window * sim.h_plus)))
    spectrum = np.stack(amplitudes, axis=1)
    log_db = 20 * np.log10(spectrum / spectrum.max())
    np.testing.assert_allclose(image, np.clip(1 + log_db / 48, 0, 1), atol=1e-10, rtol=0)


@pytest.mark.parametrize("kw", [
    {"n_time_bins": 0}, {"n_time_bins": 2050}, {"n_time_bins": 3.5}, {"n_fft": 1.5},
])
def test_reject_duplicate_or_noninteger_centers(kw):
    sim = simulate_event(BinaryConfig.from_preset("gw150914-first"), n_samples=2049)
    with pytest.raises(ValueError):
        compute_spectrogram(sim, **kw)


def test_unresolved_explicit_window_cannot_return_only_dc():
    sim = simulate_event(BinaryConfig.from_preset("gw150914-first"), n_samples=131073)
    with pytest.raises(ValueError, match="n_fft"):
        compute_spectrogram(sim, n_fft=256)


def test_cli_spectrogram_json(capsys):
    assert main(["analyze", "gw150914-first", "--samples", "131073", "--spectrogram"]) == 0
    data = json.loads(capsys.readouterr().out)
    spec = data["spectrogram"]
    image = np.asarray(spec["intensity"])
    assert image.shape == (len(spec["frequency_hz"]), len(spec["time_s"])) == (38, 128)
    assert np.all(np.diff(spec["time_s"]) > 0)
    assert spec["floor_db"] == -48
    assert image.min() >= 0 and image.max() == 1
