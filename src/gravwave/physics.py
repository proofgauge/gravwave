"""First-principles Post-Newtonian inspiral, merger, QNM ringdown, 2D quadrupole spacetime field,
STFT chirp spectrogram, and playable WAV audio synthesizer.
"""

from __future__ import annotations

import io
import math
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from gravwave.presets import EventPreset, get_preset

# Fundamental SI constants (CODATA / IAU)
G_SI = 6.67430e-11  # m^3 kg^-1 s^-2
C_SI = 299_792_458.0  # m s^-1
M_SUN_KG = 1.98847e30  # kg
MPC_M = 3.0856775814913673e22  # m
G_MSUN_OVER_C3 = (G_SI * M_SUN_KG) / (C_SI**3)  # ~4.925490947e-6 s
G_MSUN_OVER_C2 = (G_SI * M_SUN_KG) / (C_SI**2)  # ~1476.625038 m


@dataclass(frozen=True)
class BinaryConfig:
    """Physical parameters for a compact binary coalescence event."""

    m1_solar: float
    m2_solar: float
    distance_mpc: float
    inclination_deg: float = 30.0
    kind1: str = "bh"
    kind2: str = "bh"
    title: str = "Custom Binary"
    subtitle: str = ""
    layout: str = "binary"
    palette: str = "cyan-amber"
    band: str = "LIGO"
    default_phase: float = 0.76

    @classmethod
    def from_preset(
        cls,
        preset_key: str,
        *,
        m1_solar: float | None = None,
        m2_solar: float | None = None,
        distance_mpc: float | None = None,
        inclination_deg: float | None = None,
    ) -> BinaryConfig:
        p: EventPreset = get_preset(preset_key)
        m1 = p.m1_solar if m1_solar is None else float(m1_solar)
        m2 = p.m2_solar if m2_solar is None else float(m2_solar)
        dist = p.distance_mpc if distance_mpc is None else float(distance_mpc)
        inc = p.inclination_deg if inclination_deg is None else float(inclination_deg)
        if m1 <= 0 or m2 <= 0:
            raise ValueError("Component masses must be positive.")
        if dist <= 0:
            raise ValueError("Luminosity distance must be positive.")
        # Keep m1 >= m2 for canonical ordering while preserving kinds
        k1, k2 = p.kind1, p.kind2
        if m2 > m1:
            m1, m2 = m2, m1
            k1, k2 = k2, k1
        band = "LISA" if (m1 + m2) >= 1.0e4 else "LIGO"
        return cls(
            m1_solar=m1,
            m2_solar=m2,
            distance_mpc=dist,
            inclination_deg=inc,
            kind1=k1,
            kind2=k2,
            title=p.title,
            subtitle=p.subtitle,
            layout=p.layout,
            palette=p.palette,
            band=band,
            default_phase=p.default_phase,
        )


def chirp_mass(m1_solar: float, m2_solar: float) -> float:
    """Exact chirp mass M_c = (m1 * m2)^(3/5) / (m1 + m2)^(1/5) in solar masses."""
    if m1_solar <= 0 or m2_solar <= 0:
        raise ValueError("Masses must be strictly positive.")
    return float(((m1_solar * m2_solar) ** 0.6) / ((m1_solar + m2_solar) ** 0.2))


def symmetric_mass_ratio(m1_solar: float, m2_solar: float) -> float:
    """Symmetric mass ratio eta = (m1 * m2) / (m1 + m2)^2 in (0, 0.25]."""
    total = m1_solar + m2_solar
    return float((m1_solar * m2_solar) / (total * total))


def isco_gw_frequency(total_mass_solar: float) -> float:
    """Gravitational-wave frequency at Schwarzschild ISCO (r = 6 GM/c^2) in Hz."""
    return float(1.0 / (6.0**1.5 * math.pi * G_MSUN_OVER_C3 * total_mass_solar))


def peters_mathews_df_dt(freq_hz: float | np.ndarray, m_chirp_solar: float) -> float | np.ndarray:
    """Peters-Mathews 0PN quadrupole frequency chirp rate df/dt in Hz/s."""
    t_mc = G_MSUN_OVER_C3 * m_chirp_solar
    prefactor = (96.0 / 5.0) * (math.pi ** (8.0 / 3.0)) * (t_mc ** (5.0 / 3.0))
    return prefactor * (np.asarray(freq_hz) ** (11.0 / 3.0))


def remnant_properties(m1_solar: float, m2_solar: float) -> tuple[float, float, float, float, float]:
    """Return (final_mass_solar, radiated_mass_solar, final_spin, f_qnm_hz, tau_qnm_s).

    Uses NR-calibrated phenomenological fits for non-spinning binaries (Buonanno-Kidder-Lehner /
    Berti-Cardoso-Will dominant l=2, m=2 quasinormal mode).
    """
    m_tot = m1_solar + m2_solar
    eta = symmetric_mass_ratio(m1_solar, m2_solar)
    # Radiated energy fraction: (1 - sqrt(8/9))*eta + 0.54*eta^2 (~4.7% for equal-mass BBH)
    e_rad_frac = (1.0 - math.sqrt(8.0 / 9.0)) * eta + 0.54 * (eta**2)
    # Neutron star tidal disruption slightly caps radiated fraction for low-mass BNS
    radiated_mass = m_tot * e_rad_frac
    final_mass = m_tot - radiated_mass

    # Final dimensionless Kerr spin a_f = J_f / M_f^2
    a_f = min(0.95, 2.0 * math.sqrt(3.0) * eta - 3.871 * (eta**2) + 4.028 * (eta**3))
    a_f = max(0.05, a_f)

    # Dominant (2,2) QNM frequency & quality factor (Echeverria / Berti-Cardoso-Will)
    omega_dimless = 1.5251 - 1.1568 * ((1.0 - a_f) ** 0.1292)
    f_qnm = omega_dimless / (2.0 * math.pi * G_MSUN_OVER_C3 * final_mass)
    q_factor = 0.7000 + 1.4187 * ((1.0 - a_f) ** -0.4990)
    tau_qnm = q_factor / (math.pi * f_qnm)
    return float(final_mass), float(radiated_mass), float(a_f), float(f_qnm), float(tau_qnm)


@dataclass
class SimulationResult:
    """Full time-series simulation output for a binary coalescence event."""

    config: BinaryConfig
    m_total_solar: float
    m_chirp_solar: float
    eta: float
    final_mass_solar: float
    radiated_mass_solar: float
    radiated_energy_joules: float
    final_spin: float
    f_isco_hz: float
    f_qnm_hz: float
    f_peak_hz: float
    tau_qnm_s: float
    r_schwarzschild_km: float
    t_rel: np.ndarray  # time relative to peak merger (s), t=0 at merger peak
    t_norm: np.ndarray  # normalized time in [0, 1]
    freq_hz: np.ndarray  # instantaneous GW frequency f(t)
    phase_gw: np.ndarray  # cumulative GW phase Phi_GW(t)
    phase_orb: np.ndarray  # orbital phase Phi_orb(t) = Phi_GW(t) / 2
    separation_rs: np.ndarray  # orbital separation r(t) / R_s (total Schwarzschild radius)
    amplitude: np.ndarray  # strain envelope h_0(t)
    h_plus: np.ndarray  # plus polarization h_+(t)
    h_cross: np.ndarray  # cross polarization h_x(t)
    h_peak: float  # peak |h_+| strain
    merger_idx: int  # first sample at or after the physical merger
    isco_idx: int  # last inspiral sample at or before ISCO
    sample_rate_hz: float


def simulate_event(config: BinaryConfig, n_samples: int = 2048) -> SimulationResult:
    """Simulate a full PN inspiral + merger + QNM ringdown waveform from first principles."""
    if not isinstance(n_samples, (int, np.integer)) or n_samples < 2:
        raise ValueError("n_samples must be an integer of at least two")
    if not np.isfinite([config.m1_solar, config.m2_solar, config.distance_mpc,
                        config.inclination_deg]).all():
        raise ValueError("binary parameters must be finite")
    if min(config.m1_solar, config.m2_solar, config.distance_mpc) <= 0:
        raise ValueError("component masses and luminosity distance must be positive")
    m1 = config.m1_solar
    m2 = config.m2_solar
    m_tot = m1 + m2
    m_c = chirp_mass(m1, m2)
    eta = symmetric_mass_ratio(m1, m2)
    t_mc = G_MSUN_OVER_C3 * m_c

    m_final, m_rad, a_f, f_qnm, tau_qnm = remnant_properties(m1, m2)
    f_isco = isco_gw_frequency(m_tot)

    # For binary neutron stars, tidal contact caps peak frequency near ~1.5-1.6 kHz
    if config.kind1 == "ns" and config.kind2 == "ns":
        f_ring = min(f_qnm, 1650.0)
        f_isco_eff = min(f_isco, 1150.0)
        tau_ring = max(tau_qnm, 2.2 / f_ring)
    else:
        f_ring = f_qnm
        f_isco_eff = f_isco
        tau_ring = tau_qnm

    # Choose inspiral start frequency so the window contains ~12-16 dramatic GW cycles
    target_cycles = 18.0 if (config.kind1 == "ns" and config.kind2 == "ns") else 12.5
    # N_GW = (1 / (32 * pi^(8/3))) * t_mc^(-5/3) * (f_start^(-5/3) - f_isco^(-5/3))
    inv_f_isco_53 = f_isco_eff ** (-5.0 / 3.0)
    delta_inv_f_53 = target_cycles * 32.0 * (math.pi ** (8.0 / 3.0)) * (t_mc ** (5.0 / 3.0))
    f_start = (inv_f_isco_53 + delta_inv_f_53) ** (-3.0 / 5.0)
    # Clamp start frequency to reasonable physical fraction of f_isco
    f_start = min(f_start, 0.55 * f_isco_eff)
    f_start = max(f_start, 0.14 * f_isco_eff)

    # Peters-Mathews exact time-to-coalescence tau(f) = (5/256) * t_mc^(-5/3) * (pi*f)^(-8/3)
    tau_start = (5.0 / 256.0) * (t_mc ** (-5.0 / 3.0)) * ((math.pi * f_start) ** (-8.0 / 3.0))
    tau_isco = (5.0 / 256.0) * (t_mc ** (-5.0 / 3.0)) * ((math.pi * f_isco_eff) ** (-8.0 / 3.0))
    t_inspiral = max(tau_start - tau_isco, 1.0 / f_isco_eff)

    # Merger bridge duration and QNM ringdown window
    t_bridge = max(2.2 / f_ring, 0.65 * tau_isco)
    t_ringdown = max(6.5 * tau_ring, 4.5 / f_ring)
    total_duration = t_inspiral + t_bridge + t_ringdown

    # Build time grid with t=0 at merger peak (end of bridge)
    t_start = -(t_inspiral + t_bridge)
    t_end = t_ringdown
    t_rel = np.linspace(t_start, t_end, n_samples, dtype=np.float64)
    sample_rate = (n_samples - 1) / total_duration

    # Compute exact Peters-Mathews inspiral frequency, smooth merger bridge, and QNM ringdown
    freq = np.empty(n_samples, dtype=np.float64)
    t_isco_rel = -t_bridge  # time relative to merger peak when f reaches f_isco_eff

    insp_mask = t_rel <= t_isco_rel
    bridge_mask = (t_rel > t_isco_rel) & (t_rel <= 0.0)
    ring_mask = t_rel > 0.0

    # Inspiral: tau(t) = tau_isco + (t_isco_rel - t)
    tau_insp = tau_isco + (t_isco_rel - t_rel[insp_mask])
    freq[insp_mask] = (1.0 / math.pi) * ((5.0 / (256.0 * tau_insp)) ** 0.375) * (t_mc ** -0.625)

    # Smooth C1 monotonic merger bridge from f_isco_eff to f_ring
    u_bridge = (t_rel[bridge_mask] - t_isco_rel) / t_bridge
    smooth_u = 0.5 * (1.0 - np.cos(math.pi * u_bridge))
    freq[bridge_mask] = f_isco_eff + (f_ring - f_isco_eff) * smooth_u

    # Ringdown: constant dominant (2,2) QNM frequency
    freq[ring_mask] = f_ring

    # Integrate the specified frequency model from the physical merger at
    # t=0. The nearest grid sample can be a sizable fraction of a cycle away.
    phase_gw = np.empty_like(t_rel)
    avg = 0.5 * (f_isco_eff + f_ring)
    # f(tau) scales as tau^(-3/8), with primitive (8/5) tau f(tau).
    inspiral_cycles = (8/5) * (tau_insp * freq[insp_mask] - tau_isco * f_isco_eff)
    phase_gw[insp_mask] = -2 * math.pi * (inspiral_cycles + avg * t_bridge)
    # Integral of the cosine bridge between this sample and the merger.
    remaining = avg * (1 - u_bridge) + (f_ring - f_isco_eff) * np.sin(
        math.pi * u_bridge
    ) / (2 * math.pi)
    phase_gw[bridge_mask] = -2 * math.pi * t_bridge * remaining
    phase_gw[ring_mask] = 2 * math.pi * f_ring * t_rel[ring_mask]
    merger_idx = int(np.searchsorted(t_rel, 0.0))
    isco_idx = int(np.searchsorted(t_rel, t_isco_rel, side="right")) - 1
    phase_orb = 0.5 * phase_gw

    # Exact quadrupole strain amplitude h_0(t) = (4/D_L) * (G*M_c/c^2)^(5/3) * (pi*f/c)^(2/3)
    d_l_m = config.distance_mpc * MPC_M
    r_mc_m = G_MSUN_OVER_C2 * m_c
    h_prefactor = (4.0 / d_l_m) * (r_mc_m ** (5.0 / 3.0))

    amp = np.empty(n_samples, dtype=np.float64)
    amp[insp_mask] = h_prefactor * ((math.pi * freq[insp_mask] / C_SI) ** (2.0 / 3.0))

    # Peak strain at merger (NR-calibrated slight boost over ISCO PN value)
    h_isco_val = h_prefactor * ((math.pi * f_isco_eff / C_SI) ** (2.0 / 3.0))
    h_merger_peak = h_isco_val * ((f_ring / f_isco_eff) ** 0.52)

    if np.any(bridge_mask):
        amp[bridge_mask] = h_isco_val + (h_merger_peak - h_isco_val) * np.sin(0.5 * math.pi * u_bridge)
    if np.any(ring_mask):
        amp[ring_mask] = h_merger_peak * np.exp(-t_rel[ring_mask] / tau_ring)

    # Inclination-dependent polarizations h_+(t) and h_x(t)
    cos_i = math.cos(math.radians(config.inclination_deg))
    f_plus_inc = 0.5 * (1.0 + cos_i * cos_i)
    f_cross_inc = cos_i

    h_plus = amp * f_plus_inc * np.cos(phase_gw)
    h_cross = amp * f_cross_inc * np.sin(phase_gw)
    h_peak = h_merger_peak * f_plus_inc

    # Orbital separation r(t) / R_s via Kepler's third law r = (G*M / (pi*f)^2)^(1/3)
    # R_s = 2 G M / c^2 => r / R_s = 0.5 * (pi * f * G*M/c^3)^(-2/3)
    t_mtot = G_MSUN_OVER_C3 * m_tot
    sep_rs = np.empty(n_samples, dtype=np.float64)
    sep_rs[insp_mask] = 0.5 * ((math.pi * freq[insp_mask] * t_mtot) ** (-2.0 / 3.0))
    r_isco_rs = 0.5 * (math.pi * f_isco_eff * t_mtot) ** (-2.0 / 3.0)
    if np.any(bridge_mask):
        sep_rs[bridge_mask] = r_isco_rs * (1.0 - smooth_u) ** 0.75
    if np.any(ring_mask):
        sep_rs[ring_mask] = 0.0

    r_schwarzschild_km = (2.0 * G_MSUN_OVER_C2 * m_tot) / 1000.0
    radiated_energy_joules = m_rad * M_SUN_KG * (C_SI**2)
    t_norm = (t_rel - t_start) / total_duration

    return SimulationResult(
        config=config,
        m_total_solar=m_tot,
        m_chirp_solar=m_c,
        eta=eta,
        final_mass_solar=m_final,
        radiated_mass_solar=m_rad,
        radiated_energy_joules=radiated_energy_joules,
        final_spin=a_f,
        f_isco_hz=f_isco_eff,
        f_qnm_hz=f_ring,
        f_peak_hz=float(np.max(freq)),
        tau_qnm_s=tau_ring,
        r_schwarzschild_km=r_schwarzschild_km,
        t_rel=t_rel,
        t_norm=t_norm,
        freq_hz=freq,
        phase_gw=phase_gw,
        phase_orb=phase_orb,
        separation_rs=sep_rs,
        amplitude=amp,
        h_plus=h_plus,
        h_cross=h_cross,
        h_peak=h_peak,
        merger_idx=merger_idx,
        isco_idx=isco_idx,
        sample_rate_hz=sample_rate,
    )


@dataclass
class SpacetimeField:
    """2D equatorial retarded-time quadrupole gravitational-wave strain field."""

    field: np.ndarray  # normalized strain in [-1, 1], shape (H, W)
    body1_xy: tuple[float, float]  # normalized coords in [-1, 1]
    body2_xy: tuple[float, float]
    radius1: float  # visual radius in normalized coords
    radius2: float
    merged: bool
    trail1: np.ndarray  # shape (K, 2)
    trail2: np.ndarray  # shape (K, 2)
    t_rel_s: float
    freq_hz: float
    phase_label: str


def compute_spacetime_field(
    sim: SimulationResult,
    t_norm: float,
    grid_size: int = 240,
) -> SpacetimeField:
    """Compute the 2D retarded-time spiral quadrupole wave field h_+(x, y, t).

    Uses retarded time t_ret = t - R / v_w so outgoing spiral arms accelerate and tighten
    as the binary inspirals, flash at coalescence, and propagate outward during ringdown.
    """
    t_norm = float(np.clip(t_norm, 0.02, 0.995))
    idx = int(round(t_norm * (len(sim.t_norm) - 1)))
    t_cur = float(sim.t_rel[idx])
    t_min = float(sim.t_rel[0])
    total_dur = float(sim.t_rel[-1] - t_min)

    # Coordinate grid in [-1, 1] x [-1, 1]
    coords = np.linspace(-1.0, 1.0, grid_size, dtype=np.float64)
    xx, yy = np.meshgrid(coords, coords)
    rr = np.sqrt(xx * xx + yy * yy)
    theta = np.arctan2(yy, xx)

    # Wave propagation speed in normalized box units: wave crosses radius=1 in ~0.48 of window
    wave_transit = 0.48 * total_dur
    t_ret = t_cur - rr * wave_transit

    # Interpolate amplitude and GW phase at retarded times
    t_ret_clamped = np.clip(t_ret, t_min, float(sim.t_rel[-1]))
    amp_ret = np.interp(t_ret_clamped, sim.t_rel, sim.amplitude)
    phase_ret = np.interp(t_ret_clamped, sim.t_rel, sim.phase_gw)

    # Fade smoothly before t_min so waves emanate cleanly
    pre_fade = np.clip((t_ret - t_min) / (0.06 * total_dur) + 0.35, 0.0, 1.0)
    amp_norm = (amp_ret / max(float(np.max(sim.amplitude)), 1e-40)) * pre_fade

    # Outgoing m=2 quadrupole spiral wave with 1/r^0.55 geometric falloff & soft core
    radial_envelope = 1.0 / ((rr + 0.14) ** 0.62)
    core_mask = 1.0 - np.exp(-((rr / 0.11) ** 2.4))
    raw_field = amp_norm * radial_envelope * core_mask * np.cos(phase_ret - 2.0 * theta)

    # Soft tanh compression for rich dynamic range without clipping inner spiral arms
    scale = max(float(np.percentile(np.abs(raw_field), 99.2)), 1e-6)
    field = np.tanh(1.65 * raw_field / scale)

    # Binary orbital positions (center of mass at origin; asymmetric masses orbit proportionally)
    m1, m2 = sim.config.m1_solar, sim.config.m2_solar
    m_tot = m1 + m2
    sep_max = max(float(sim.separation_rs[0]), 1e-6)
    sep_cur_norm = float(sim.separation_rs[idx]) / sep_max
    # Visual orbital separation in normalized box units
    vis_sep = 0.25 * (sep_cur_norm**0.72)

    phi = float(sim.phase_orb[idx])
    r1 = vis_sep * (m2 / m_tot)
    r2 = vis_sep * (m1 / m_tot)
    b1 = (r1 * math.cos(phi), r1 * math.sin(phi))
    b2 = (-r2 * math.cos(phi), -r2 * math.sin(phi))

    # Visual radii scaled by cube-root of mass ratio so asymmetric binaries look dramatic & legible
    q_ratio = m2 / m1
    rad1 = 0.052 if sim.config.kind1 == "bh" else 0.036
    rad2 = max(0.022, rad1 * (q_ratio**0.34))
    if sim.config.kind2 == "ns":
        rad2 = min(rad2, 0.032)

    merged = bool(idx >= sim.merger_idx)
    if merged:
        b1 = (0.0, 0.0)
        b2 = (0.0, 0.0)
        rad1 = 0.062
        rad2 = 0.0

    # Compute orbital trails over last ~18% of simulation window
    trail_len = max(12, int(0.16 * len(sim.t_norm)))
    i0 = max(0, idx - trail_len)
    sl = slice(i0, min(idx + 1, sim.merger_idx + 1))
    tr_sep = 0.25 * ((sim.separation_rs[sl] / sep_max) ** 0.72)
    tr_phi = sim.phase_orb[sl]
    tr_r1 = tr_sep * (m2 / m_tot)
    tr_r2 = tr_sep * (m1 / m_tot)
    trail1 = np.column_stack((tr_r1 * np.cos(tr_phi), tr_r1 * np.sin(tr_phi)))
    trail2 = np.column_stack((-tr_r2 * np.cos(tr_phi), -tr_r2 * np.sin(tr_phi)))

    if idx <= sim.isco_idx:
        phase_label = "INSPIRAL"
    elif idx <= sim.merger_idx + max(2, int(0.015 * len(sim.t_norm))):
        phase_label = "MERGER"
    else:
        phase_label = "RINGDOWN"

    return SpacetimeField(
        field=field,
        body1_xy=b1,
        body2_xy=b2,
        radius1=rad1,
        radius2=rad2,
        merged=merged,
        trail1=trail1,
        trail2=trail2,
        t_rel_s=t_cur,
        freq_hz=float(sim.freq_hz[idx]),
        phase_label=phase_label,
    )


def compute_spectrogram(
    sim: SimulationResult,
    n_fft: int | None = None,
    n_time_bins: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a LIGO-style Hann-windowed STFT time-frequency chirp spectrogram.

    Returns (times_rel_s, freqs_hz, power_norm) where power_norm is in [0, 1].
    By default the Hann window spans about one eighth of the event duration.
    An explicit n_fft caps that window in samples before zero padding.
    """
    if sim.sample_rate_hz <= 2 * sim.f_peak_hz:
        raise ValueError("peak frequency reaches Nyquist, increase n_samples")
    n_sig = len(sim.h_plus)
    if not isinstance(n_time_bins, (int, np.integer)) or not 1 <= n_time_bins <= n_sig:
        raise ValueError("n_time_bins must be an integer between one and the sample count")
    if n_fft is not None and (not isinstance(n_fft, (int, np.integer)) or n_fft < 3):
        raise ValueError("n_fft must be an integer of at least three")
    signal = sim.h_plus / max(sim.h_peak, 1e-40)
    # An odd window places its central weight on the reported sample.
    # Scale the support with the grid, keeping the physical duration fixed.
    half = max(1, (n_sig - 1) // 16)
    if n_fft is not None:
        half = min(half, (int(n_fft) - 1) // 2)
    win_len = 2 * half + 1
    window = np.hanning(win_len)
    fft_size = max(512, 1 << (4 * half - 1).bit_length())
    centers = np.rint(np.linspace(0, n_sig - 1, n_time_bins)).astype(int)

    freqs = np.fft.rfftfreq(fft_size, d=1.0 / sim.sample_rate_hz)
    f_max = min(sim.f_peak_hz * 1.45, float(freqs[-1]))
    f_mask = freqs <= f_max
    freqs_out = freqs[f_mask]
    if not np.any((freqs_out > 0) & (freqs_out <= sim.f_peak_hz)):
        raise ValueError("FFT cannot resolve the chirp band, remove or increase n_fft")

    spec = np.zeros((len(freqs_out), n_time_bins), dtype=np.float64)
    for j, c in enumerate(centers):
        ci = int(round(c))
        s0 = ci - half
        s1 = s0 + win_len
        seg = np.zeros(win_len, dtype=np.float64)
        src0 = max(0, s0)
        src1 = min(n_sig, s1)
        dst0 = src0 - s0
        dst1 = dst0 + (src1 - src0)
        seg[dst0:dst1] = signal[src0:src1]
        fft_mag = np.abs(np.fft.rfft(seg * window, n=fft_size))[f_mask]
        spec[:, j] = fft_mag

    # Convert to log-compressed normalized intensity in [0, 1] for LIGO Q-transform clarity
    peak_val = max(float(np.max(spec)), 1e-12)
    spec_db = 20.0 * np.log10(np.maximum(spec / peak_val, 1e-4))
    # Map [-48 dB, 0 dB] -> [0, 1]
    power_norm = np.clip((spec_db + 48.0) / 48.0, 0.0, 1.0)
    times_out = sim.t_rel[centers]
    return times_out, freqs_out, power_norm


def synthesize_chirp_wav_bytes(
    config: BinaryConfig,
    *,
    duration_s: float = 2.6,
    sample_rate: int = 44100,
) -> bytes:
    """Synthesize a playable 16-bit mono PCM WAV gravitational-wave chirp audio signal.

    LIGO-band binaries play in their physical or lightly pitch-shifted audible sweep;
    LISA millihertz supermassive binaries are sonified upward into the human audio band
    while preserving the exact Peters-Mathews f(t) chirp ratio and QNM ringdown decay.
    """
    duration_s = float(np.clip(duration_s, 0.4, 15.0))
    sim = simulate_event(config, n_samples=4096)

    n_audio = int(round(duration_s * sample_rate))
    t_audio = np.linspace(0.0, duration_s, n_audio, dtype=np.float64)
    u = t_audio / duration_s

    # Map simulation frequency curve onto audible band while preserving exact chirp shape
    freq_curve = np.interp(u, sim.t_norm, sim.freq_hz)
    amp_curve = np.interp(u, sim.t_norm, sim.amplitude)
    amp_curve = amp_curve / max(float(np.max(amp_curve)), 1e-40)

    f_peak = float(np.max(freq_curve))
    if f_peak < 180.0:
        # Sonify sub-audible LISA mHz or heavy IMBH bursts into a dramatic 65 -> 420 Hz sweep
        pitch_mult = 420.0 / max(f_peak, 1e-9)
    elif f_peak > 2200.0:
        pitch_mult = 1600.0 / f_peak
    else:
        pitch_mult = 1.0

    f_audio = np.clip(freq_curve * pitch_mult, 35.0, 0.42 * sample_rate)
    dt = 1.0 / sample_rate
    phase = np.cumsum(2.0 * math.pi * f_audio * dt)

    # Rich harmonic body (fundamental + subtle 2nd harmonic) for clean playback on laptop speakers
    wave_sig = amp_curve * (0.88 * np.sin(phase) + 0.12 * np.sin(2.0 * phase))

    # Gentle fade-in / fade-out to avoid clicks
    fade_in = min(int(0.04 * sample_rate), n_audio // 8)
    fade_out = min(int(0.06 * sample_rate), n_audio // 8)
    if fade_in > 1:
        wave_sig[:fade_in] *= np.linspace(0.0, 1.0, fade_in)
    if fade_out > 1:
        wave_sig[-fade_out:] *= np.linspace(1.0, 0.0, fade_out)

    peak_sig = max(float(np.max(np.abs(wave_sig))), 1e-9)
    pcm = np.int16(np.clip(wave_sig / peak_sig * 0.90, -1.0, 1.0) * 32767)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def synthesize_chirp_wav(
    config: BinaryConfig,
    output_path: str | Path,
    *,
    duration_s: float = 2.6,
    sample_rate: int = 44100,
) -> Path:
    """Write a playable gravitational-wave chirp WAV file to disk."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(synthesize_chirp_wav_bytes(config, duration_s=duration_s, sample_rate=sample_rate))
    return out
