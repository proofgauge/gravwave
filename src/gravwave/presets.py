"""Declarative table of gravitational-wave astrophysical event presets."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EventPreset:
    """Declarative specification for a gravitational-wave binary event."""

    key: str
    title: str
    subtitle: str
    m1_solar: float
    m2_solar: float
    distance_mpc: float
    inclination_deg: float
    kind1: str  # "bh" or "ns"
    kind2: str  # "bh" or "ns"
    layout: str  # "binary" or "ligo"
    palette: str  # "cyan-amber", "cyan-violet", "gold-violet", "emerald-amber", "indigo-cyan"
    band: str  # "LIGO" or "LISA"
    default_phase: float  # normalized frame time in [0, 1] for still render
    description: str


PRESET_LIST: tuple[EventPreset, ...] = (
    EventPreset(
        key="gw150914-first",
        title="GW150914",
        subtitle="First Direct Detection · 36 + 29 Msun BBH",
        m1_solar=36.0,
        m2_solar=29.0,
        distance_mpc=410.0,
        inclination_deg=30.0,
        kind1="bh",
        kind2="bh",
        layout="binary",
        palette="cyan-amber",
        band="LIGO",
        default_phase=0.76,
        description="Historic 2015 binary black hole merger converting ~3 solar masses directly into spacetime ripples.",
    ),
    EventPreset(
        key="gw170817-kilonova",
        title="GW170817",
        subtitle="Binary Neutron Star · 1.46 + 1.27 Msun Kilonova",
        m1_solar=1.46,
        m2_solar=1.27,
        distance_mpc=40.0,
        inclination_deg=28.0,
        kind1="ns",
        kind2="ns",
        layout="binary",
        palette="cyan-violet",
        band="LIGO",
        default_phase=0.62,
        description="Long, high-frequency binary neutron star inspiral sweeping up to ~1.5 kHz with multimessenger kilonova.",
    ),
    EventPreset(
        key="gw190521-imbh",
        title="GW190521",
        subtitle="Intermediate-Mass BH · 85 + 66 Msun Merger",
        m1_solar=85.0,
        m2_solar=66.0,
        distance_mpc=5300.0,
        inclination_deg=25.0,
        kind1="bh",
        kind2="bh",
        layout="binary",
        palette="gold-violet",
        band="LIGO",
        default_phase=0.80,
        description="Pair-instability mass-gap black hole collision forming a ~142 Msun intermediate-mass remnant.",
    ),
    EventPreset(
        key="nsbh-asymmetric",
        title="NS-BH Asymmetric",
        subtitle="10 Msun Black Hole + 1.4 Msun Neutron Star",
        m1_solar=10.0,
        m2_solar=1.4,
        distance_mpc=180.0,
        inclination_deg=35.0,
        kind1="bh",
        kind2="ns",
        layout="binary",
        palette="emerald-amber",
        band="LIGO",
        default_phase=0.75,
        description="Extreme 7.1:1 mass-ratio merger showing asymmetric orbital wobble and rapid tidal plunge.",
    ),
    EventPreset(
        key="lisa-supermassive",
        title="LISA SMBH Binary",
        subtitle="Supermassive 1e6 + 5e5 Msun · mHz Band",
        m1_solar=1.0e6,
        m2_solar=5.0e5,
        distance_mpc=6500.0,
        inclination_deg=20.0,
        kind1="bh",
        kind2="bh",
        layout="binary",
        palette="indigo-cyan",
        band="LISA",
        default_phase=0.77,
        description="Space-based LISA millihertz supermassive black hole inspiral radiating tens of thousands of solar masses.",
    ),
    EventPreset(
        key="ligo-chirp-panel",
        title="LIGO H1/L1 Chirp Panel",
        subtitle="Whitened Strain + Q-Transform Spectrogram",
        m1_solar=36.0,
        m2_solar=29.0,
        distance_mpc=410.0,
        inclination_deg=30.0,
        kind1="bh",
        kind2="bh",
        layout="ligo",
        palette="cyan-amber",
        band="LIGO",
        default_phase=0.82,
        description="Observatory-grade dual-detector Hanford/Livingston whitened strain overlay and time-frequency chirp map.",
    ),
)

PRESETS: dict[str, EventPreset] = {p.key: p for p in PRESET_LIST}


def get_preset(key: str) -> EventPreset:
    """Return an EventPreset by key, raising KeyError with valid options if unknown."""
    if key not in PRESETS:
        valid = ", ".join(PRESETS.keys())
        raise KeyError(f"Unknown preset '{key}'. Valid presets: {valid}")
    return PRESETS[key]
