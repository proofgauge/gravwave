"""Comprehensive first-principles test suite for gravwave."""

from __future__ import annotations

import io
import json
import math
import threading
import urllib.request
import wave
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from gravwave import (
    PRESETS,
    BinaryConfig,
    chirp_mass,
    compute_spacetime_field,
    compute_spectrogram,
    get_preset,
    simulate_event,
    synthesize_chirp_wav,
    synthesize_chirp_wav_bytes,
)
from gravwave.cli import main as cli_main
from gravwave.physics import peters_mathews_df_dt, remnant_properties
from gravwave.renderer import render_demo_gif, render_event_image, render_proof_sheet
from gravwave.studio import create_server


def test_chirp_mass_exact_formula() -> None:
    # GW150914: 36 + 29 Msun -> Mc = (36*29)^(3/5) / 65^(1/5) ~= 28.0956 Msun
    mc = chirp_mass(36.0, 29.0)
    expected = ((36.0 * 29.0) ** 0.6) / (65.0**0.2)
    assert math.isclose(mc, expected, rel_tol=1e-12)
    assert 28.0 < mc < 28.2

    # Equal-mass binary: Mc = M * 2^(-6/5) = m * 2^(-1/5)
    mc_eq = chirp_mass(10.0, 10.0)
    assert math.isclose(mc_eq, 10.0 * (2.0**-0.2), rel_tol=1e-12)


def test_peters_mathews_monotonic_frequency_chirp() -> None:
    cfg = BinaryConfig.from_preset("gw150914-first")
    sim = simulate_event(cfg, n_samples=2048)

    # Frequency must strictly increase throughout inspiral (df/dt > 0)
    insp_f = sim.freq_hz[: sim.isco_idx + 1]
    diffs = np.diff(insp_f)
    assert len(diffs) > 50
    assert np.all(diffs > 0.0), "Inspiral frequency must increase monotonically"

    # Verify Peters-Mathews analytical rate matches numerical derivative in mid-inspiral
    mid = sim.isco_idx // 2
    dt = float(sim.t_rel[mid + 1] - sim.t_rel[mid - 1])
    num_df_dt = float((sim.freq_hz[mid + 1] - sim.freq_hz[mid - 1]) / dt)
    ana_df_dt = float(peters_mathews_df_dt(sim.freq_hz[mid], sim.m_chirp_solar))
    assert math.isclose(num_df_dt, ana_df_dt, rel_tol=0.03)


def test_ringdown_exponential_decay_and_positive_radiated_energy() -> None:
    for key in PRESETS:
        cfg = BinaryConfig.from_preset(key)
        sim = simulate_event(cfg, n_samples=1024)

        assert sim.radiated_mass_solar > 0.0
        assert sim.radiated_energy_joules > 0.0
        assert sim.final_mass_solar < sim.m_total_solar
        assert math.isclose(sim.final_mass_solar + sim.radiated_mass_solar, sim.m_total_solar, rel_tol=1e-12)
        assert 0.0 < sim.final_spin < 1.0

        # Ringdown envelope must decay strictly after merger peak
        ring_amp = sim.amplitude[sim.merger_idx + 2 :]
        assert len(ring_amp) > 10
        assert np.all(np.diff(ring_amp) < 0.0), f"Ringdown envelope did not decay for {key}"
        assert ring_amp[-1] < 0.1 * ring_amp[0]


def test_gw150914_astrophysical_benchmarks() -> None:
    cfg = BinaryConfig.from_preset("gw150914-first")
    sim = simulate_event(cfg)
    # GW150914 observed: ~3 Msun radiated, M_f ~ 62 Msun, a_f ~ 0.68, h_peak ~ 1e-21
    assert 2.5 <= sim.radiated_mass_solar <= 3.6
    assert 61.0 <= sim.final_mass_solar <= 63.0
    assert 0.64 <= sim.final_spin <= 0.72
    assert 5e-22 <= sim.h_peak <= 5e-21


def test_gw170817_high_frequency_bns_and_lisa_mhz_band() -> None:
    bns = simulate_event(BinaryConfig.from_preset("gw170817-kilonova"))
    assert bns.f_peak_hz >= 1000.0  # kHz-band BNS chirp

    lisa = simulate_event(BinaryConfig.from_preset("lisa-supermassive"))
    assert lisa.f_peak_hz < 0.1  # millihertz LISA band
    assert lisa.radiated_mass_solar > 1e4


def test_spacetime_field_and_spectrogram_shapes() -> None:
    cfg = BinaryConfig.from_preset("nsbh-asymmetric")
    sim = simulate_event(cfg)
    st = compute_spacetime_field(sim, t_norm=0.72, grid_size=120)
    assert st.field.shape == (120, 120)
    assert float(np.max(np.abs(st.field))) <= 1.0
    assert not st.merged
    # Asymmetric binary: lighter neutron star orbits farther from center of mass than heavier BH
    r1 = math.hypot(*st.body1_xy)
    r2 = math.hypot(*st.body2_xy)
    assert r2 > 5.0 * r1

    times, freqs, power = compute_spectrogram(sim, n_fft=128, n_time_bins=64)
    assert power.shape == (len(freqs), 64)
    assert len(times) == 64
    assert 0.0 <= float(np.min(power)) <= float(np.max(power)) <= 1.0


def test_valid_wav_audio_export(tmp_path: Path) -> None:
    cfg = BinaryConfig.from_preset("gw150914-first")
    wav_bytes = synthesize_chirp_wav_bytes(cfg, duration_s=1.2, sample_rate=22050)
    assert wav_bytes[:4] == b"RIFF"

    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 22050
        n_frames = wf.getnframes()
        assert abs(n_frames - int(1.2 * 22050)) <= 2
        samples = np.frombuffer(wf.readframes(n_frames), dtype=np.int16)
        assert int(np.max(np.abs(samples))) > 5000  # audible non-silent signal

    out_wav = synthesize_chirp_wav(BinaryConfig.from_preset("lisa-supermassive"), tmp_path / "lisa.wav", duration_s=0.8)
    assert out_wav.exists() and out_wav.stat().st_size > 1000


def test_renderer_and_proof_sheet_and_demo_gif(tmp_path: Path) -> None:
    for key in ("gw150914-first", "ligo-chirp-panel"):
        img = render_event_image(BinaryConfig.from_preset(key), width=480, height=270)
        assert isinstance(img, Image.Image)
        assert img.size == (480, 270)

    sheet_path = render_proof_sheet(tmp_path / "sheet.png", cell_width=320, cell_height=180)
    assert sheet_path.exists()
    with Image.open(sheet_path) as im:
        assert im.width > 900 and im.height > 360

    gif_path = render_demo_gif(tmp_path / "demo.gif", width=240, height=135, n_frames=6, fps=10)
    assert gif_path.exists()
    with Image.open(gif_path) as im:
        assert getattr(im, "n_frames", 1) == 6


def test_cli_subcommands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["list"]) == 0
    out = capsys.readouterr().out
    assert "gw150914-first" in out
    assert "lisa-supermassive" in out

    assert cli_main(["analyze", "gw190521-imbh", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["m_total_solar"] == 151.0
    assert data["radiated_mass_solar"] > 5.0

    png_out = tmp_path / "out.png"
    assert cli_main(["render", "gw170817-kilonova", "-o", str(png_out), "--width", "360", "--height", "200"]) == 0
    assert png_out.exists()

    wav_out = tmp_path / "out.wav"
    assert cli_main(["audio", "gw150914-first", "-o", str(wav_out), "--duration", "0.6"]) == 0
    assert wav_out.exists() and wav_out.stat().st_size > 1000


def test_studio_http_endpoints() -> None:
    server = create_server(host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/") as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "gravwave studio" in html

        with urllib.request.urlopen(f"{base}/api/analyze?preset=gw150914-first&m1=40&m2=30") as resp:
            assert resp.status == 200
            payload = json.loads(resp.read().decode("utf-8"))
            assert payload["m_chirp_solar"] > 29.0

        with urllib.request.urlopen(f"{base}/api/render.png?preset=gw150914-first") as resp:
            assert resp.status == 200
            assert resp.read()[:8] == b"\x89PNG\r\n\x1a\n"

        with urllib.request.urlopen(f"{base}/api/audio.wav?preset=gw150914-first") as resp:
            assert resp.status == 200
            assert resp.read()[:4] == b"RIFF"
    finally:
        server.shutdown()
        server.server_close()


def test_invalid_inputs_raise() -> None:
    with pytest.raises(KeyError):
        get_preset("does-not-exist")
    with pytest.raises(ValueError):
        chirp_mass(-5.0, 10.0)
    with pytest.raises(ValueError):
        BinaryConfig.from_preset("gw150914-first", distance_mpc=0.0)
    m_f, m_rad, a_f, f_qnm, tau = remnant_properties(36.0, 29.0)
    assert m_f > 0 and m_rad > 0 and 0 < a_f < 1 and f_qnm > 0 and tau > 0
