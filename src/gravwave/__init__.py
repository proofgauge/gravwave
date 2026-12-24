"""gravwave: First-principles gravitational-wave inspiral, merger, and ringdown simulator."""

from gravwave.physics import (
    BinaryConfig,
    SimulationResult,
    chirp_mass,
    compute_spacetime_field,
    compute_spectrogram,
    simulate_event,
    synthesize_chirp_wav,
    synthesize_chirp_wav_bytes,
)
from gravwave.presets import PRESETS, EventPreset, get_preset

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "BinaryConfig",
    "EventPreset",
    "PRESETS",
    "SimulationResult",
    "chirp_mass",
    "compute_spacetime_field",
    "compute_spectrogram",
    "get_preset",
    "simulate_event",
    "synthesize_chirp_wav",
    "synthesize_chirp_wav_bytes",
]
