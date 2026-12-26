"""Command-line interface for gravwave."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from gravwave.physics import (
    BinaryConfig,
    compute_spectrogram,
    simulate_event,
    synthesize_chirp_wav,
)
from gravwave.presets import PRESET_LIST
from gravwave.renderer import (
    format_freq,
    format_mass,
    format_strain,
    render_demo_gif,
    render_event_image,
    render_proof_sheet,
)
from gravwave.studio import run_studio


def _add_binary_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("preset", nargs="?", default="gw150914-first", help="Event preset key (default: gw150914-first)")
    parser.add_argument("--m1", type=float, default=None, help="Primary mass in solar masses")
    parser.add_argument("--m2", type=float, default=None, help="Secondary mass in solar masses")
    parser.add_argument("--distance", type=float, default=None, help="Luminosity distance in Mpc")
    parser.add_argument("--inclination", type=float, default=None, help="Orbital inclination in degrees")


def _config_from_args(args: argparse.Namespace) -> BinaryConfig:
    return BinaryConfig.from_preset(
        args.preset,
        m1_solar=args.m1,
        m2_solar=args.m2,
        distance_mpc=args.distance,
        inclination_deg=args.inclination,
    )


def cmd_list(_args: argparse.Namespace) -> int:
    print(f"{'PRESET':<20} {'BAND':<5} {'MASSES (Msun)':<18} {'DIST (Mpc)':>10} {'Mc':>12} {'f_peak':>10} {'h_peak':>10}")
    print("-" * 92)
    for p in PRESET_LIST:
        cfg = BinaryConfig.from_preset(p.key)
        sim = simulate_event(cfg, n_samples=512)
        masses = f"{p.m1_solar:g} + {p.m2_solar:g}"
        print(
            f"{p.key:<20} {p.band:<5} {masses:<18} {p.distance_mpc:>10.0f} "
            f"{format_mass(sim.m_chirp_solar):>12} {format_freq(sim.f_peak_hz):>10} {format_strain(sim.h_peak):>10}"
        )
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    cfg = _config_from_args(args)
    sim = simulate_event(cfg, n_samples=args.samples)
    payload = {
        "preset": args.preset,
        "title": cfg.title,
        "band": cfg.band,
        "m1_solar": cfg.m1_solar,
        "m2_solar": cfg.m2_solar,
        "m_total_solar": sim.m_total_solar,
        "m_chirp_solar": sim.m_chirp_solar,
        "symmetric_mass_ratio": sim.eta,
        "distance_mpc": cfg.distance_mpc,
        "inclination_deg": cfg.inclination_deg,
        "final_mass_solar": sim.final_mass_solar,
        "radiated_mass_solar": sim.radiated_mass_solar,
        "radiated_energy_joules": sim.radiated_energy_joules,
        "final_spin": sim.final_spin,
        "f_isco_hz": sim.f_isco_hz,
        "f_qnm_hz": sim.f_qnm_hz,
        "f_peak_hz": sim.f_peak_hz,
        "tau_qnm_s": sim.tau_qnm_s,
        "h_peak": sim.h_peak,
        "sampled_h_peak": float(max(abs(sim.h_plus))),
        "samples": args.samples,
        "sample_rate_hz": sim.sample_rate_hz,
        "below_nyquist": sim.f_peak_hz < .5 * sim.sample_rate_hz,
        "first_post_merger_s": float(sim.t_rel[sim.merger_idx]),
        "r_schwarzschild_km": sim.r_schwarzschild_km,
    }
    if args.spectrogram:
        times, freqs, intensity = compute_spectrogram(sim)
        payload["spectrogram"] = {
            "time_s": times.tolist(),
            "frequency_hz": freqs.tolist(),
            "intensity": intensity.tolist(),
            "floor_db": -48,
        }
    if args.json or args.spectrogram:
        print(json.dumps(payload, indent=2, allow_nan=False))
        return 0
    print(f"=== {cfg.title} ({cfg.band}) ===")
    print(f"  Component Masses : {cfg.m1_solar:g} + {cfg.m2_solar:g} Msun (M_tot = {sim.m_total_solar:g} Msun)")
    print(f"  Chirp Mass (Mc)  : {format_mass(sim.m_chirp_solar)} (eta = {sim.eta:.4f})")
    print(f"  Distance / Incl  : {cfg.distance_mpc:g} Mpc / {cfg.inclination_deg:g} deg")
    print(f"  Remnant Mass/Spin: {format_mass(sim.final_mass_solar)} / a_f = {sim.final_spin:.3f}")
    print(f"  Radiated Energy  : {format_mass(sim.radiated_mass_solar)} c^2 ({sim.radiated_energy_joules:.3e} J)")
    print(f"  ISCO / QNM Freq  : {format_freq(sim.f_isco_hz)} -> {format_freq(sim.f_qnm_hz)} (tau = {sim.tau_qnm_s:.4g} s)")
    print(f"  Peak Strain h+   : {format_strain(sim.h_peak)}")
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    cfg = _config_from_args(args)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    img = render_event_image(cfg, width=args.width, height=args.height, phase=args.phase)
    img.save(out, format="PNG", optimize=True)
    print(f"Saved {out} ({img.width}x{img.height})")
    return 0


def cmd_audio(args: argparse.Namespace) -> int:
    cfg = _config_from_args(args)
    out = synthesize_chirp_wav(cfg, args.output, duration_s=args.duration, sample_rate=args.sample_rate)
    print(f"Saved gravitational-wave chirp audio: {out} ({out.stat().st_size} bytes)")
    return 0


def cmd_sheet(args: argparse.Namespace) -> int:
    out = render_proof_sheet(args.output, cell_width=args.cell_width, cell_height=args.cell_height)
    print(f"Saved 3x2 proof sheet: {out} ({out.stat().st_size} bytes)")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    out = render_demo_gif(
        args.output,
        preset_key=args.preset,
        width=args.width,
        height=args.height,
        n_frames=args.frames,
        fps=args.fps,
    )
    print(f"Saved demo GIF: {out} ({out.stat().st_size} bytes)")
    return 0


def cmd_studio(args: argparse.Namespace) -> int:
    run_studio(host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gravwave",
        description="First-principles gravitational-wave inspiral, merger, QNM ringdown, and chirp audio simulator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List all astrophysical event presets")
    p_list.set_defaults(func=cmd_list)

    p_an = sub.add_parser("analyze", help="Compute and display GR/PN event telemetry")
    _add_binary_args(p_an)
    p_an.add_argument("--json", action="store_true", help="Output telemetry as JSON")
    p_an.add_argument("--samples", type=int, default=2048, help="Uniform waveform samples")
    p_an.add_argument("--spectrogram", action="store_true",
                      help="Include nonnegative frequencies, merger-relative times and normalized intensity in JSON")
    p_an.set_defaults(func=cmd_analyze)

    p_ren = sub.add_parser("render", help="Render a PNG spacetime & chirp visualization")
    _add_binary_args(p_ren)
    p_ren.add_argument("-o", "--output", default="gravwave.png", help="Output PNG path")
    p_ren.add_argument("--phase", type=float, default=None, help="Normalized time phase in [0.02, 0.995]")
    p_ren.add_argument("--width", type=int, default=960, help="Image width in pixels")
    p_ren.add_argument("--height", type=int, default=540, help="Image height in pixels")
    p_ren.set_defaults(func=cmd_render)

    p_aud = sub.add_parser("audio", help="Export a playable .wav gravitational-wave chirp")
    _add_binary_args(p_aud)
    p_aud.add_argument("-o", "--output", default="chirp.wav", help="Output WAV path")
    p_aud.add_argument("--duration", type=float, default=2.6, help="Audio duration in seconds")
    p_aud.add_argument("--sample-rate", type=int, default=44100, help="WAV sample rate in Hz")
    p_aud.set_defaults(func=cmd_audio)

    p_sh = sub.add_parser("sheet", help="Render the 3x2 comparison proof sheet for all 6 presets")
    p_sh.add_argument("-o", "--output", default="docs/proof-sheet.png", help="Output PNG path")
    p_sh.add_argument("--cell-width", type=int, default=720, help="Per-cell width in pixels")
    p_sh.add_argument("--cell-height", type=int, default=410, help="Per-cell height in pixels")
    p_sh.set_defaults(func=cmd_sheet)

    p_dm = sub.add_parser("demo", help="Render an animated GIF of binary inspiral, merger, and ringdown")
    p_dm.add_argument("preset", nargs="?", default="gw150914-first", help="Event preset key")
    p_dm.add_argument("-o", "--output", default="docs/demo.gif", help="Output GIF path")
    p_dm.add_argument("--width", type=int, default=480, help="GIF width in pixels")
    p_dm.add_argument("--height", type=int, default=270, help="GIF height in pixels")
    p_dm.add_argument("--frames", type=int, default=44, help="Number of frames")
    p_dm.add_argument("--fps", type=int, default=10, help="Frames per second")
    p_dm.set_defaults(func=cmd_demo)

    p_st = sub.add_parser("studio", help="Launch interactive dark-mode local web studio")
    p_st.add_argument("--host", default="127.0.0.1", help="Bind host")
    p_st.add_argument("--port", type=int, default=8765, help="Bind port")
    p_st.set_defaults(func=cmd_studio)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
