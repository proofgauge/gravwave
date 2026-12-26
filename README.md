# gravwave

**CPU-only, first-principles gravitational-wave binary black hole & neutron star inspiral, merger, QNM ringdown, spacetime ripple, and LIGO chirp audio simulator.**

![gravwave live inspiral, merger, and ringdown demo](docs/demo.gif)

---

## Astrophysical Event Gallery (All 6 Presets)

![gravwave 3x2 proof sheet covering all 6 astrophysical presets](docs/proof-sheet.png)

---

## First-Principles General Relativity & Post-Newtonian Physics

`gravwave` models compact binary coalescence directly from quadrupole General Relativity and numerical-relativity-calibrated remnant relations with zero external physics binaries (pure `numpy` + `Pillow`):

1. **Exact Chirp Mass**:
   $$\mathcal{M}_c = \frac{(m_1 m_2)^{3/5}}{(m_1 + m_2)^{1/5}} = M \eta^{3/5}, \qquad \eta = \frac{m_1 m_2}{(m_1 + m_2)^2}$$
2. **Peters–Mathews 0PN Frequency Chirp**:
   $$\frac{df}{dt} = \frac{96}{5} \pi^{8/3} \left(\frac{G \mathcal{M}_c}{c^3}\right)^{5/3} f^{11/3}$$
   integrated analytically to Schwarzschild ISCO ($r_{\text{ISCO}} = 6 G M / c^2$, $f_{\text{ISCO}} = c^3 / (6^{3/2} \pi G M)$).
3. **Quadrupole Strain Polarizations**:
   $$h_0(t) = \frac{4}{D_L} \left(\frac{G \mathcal{M}_c}{c^2}\right)^{5/3} \left(\frac{\pi f(t)}{c}\right)^{2/3}$$
   $$h_+(t) = h_0(t) \frac{1 + \cos^2 \iota}{2} \cos\Phi_{\text{GW}}(t), \qquad h_\times(t) = h_0(t) \cos\iota \sin\Phi_{\text{GW}}(t)$$
4. **Remnant Mass, Radiated Energy ($\Delta E = \Delta M c^2$), and Dominant $(2,2)$ QNM Ringdown**:
   Uses NR-calibrated remnant mass/spin fits and the Berti–Cardoso–Will quasinormal-mode frequency $f_{\text{QNM}}$ and damping time $\tau_{\text{QNM}}$ for the damped ringdown $h(t) \propto e^{-t/\tau_{\text{QNM}}} \cos(2\pi f_{\text{QNM}} t + \phi_m)$.
5. **2D Retarded-Time Spacetime Quadrupole Field**:
   Evaluates $h_+(x, y, t) \propto A(t - R/v_w) \cos(\Phi_{\text{GW}}(t - R/v_w) - 2\theta)$ over a warped coordinate grid with center-of-mass binary orbits and trails.
6. **STFT Time-Frequency Chirp Spectrogram & Playable WAV Audio**:
   Hann-windowed FFT spectrogram plus 16-bit PCM `.wav` chirp synthesis.

---

## Included Astrophysical Presets

| Preset | System | Masses | Distance | Band |
| :--- | :--- | :--- | :--- | :--- |
| `gw150914-first` | First Direct Detection (BBH) | $36 + 29\,M_\odot \to 62\,M_\odot$ | 410 Mpc | LIGO |
| `gw170817-kilonova` | Binary Neutron Star Kilonova | $1.46 + 1.27\,M_\odot$ | 40 Mpc | LIGO (kHz) |
| `gw190521-imbh` | Intermediate-Mass BH Merger | $85 + 66\,M_\odot \to 142\,M_\odot$ | 5300 Mpc | LIGO |
| `nsbh-asymmetric` | Asymmetric NS–BH Merger | $10 + 1.4\,M_\odot$ | 180 Mpc | LIGO |
| `lisa-supermassive` | Supermassive BH Binary | $10^6 + 5\times 10^5\,M_\odot$ | 6500 Mpc | LISA (mHz) |
| `ligo-chirp-panel` | Dual-Detector H1/L1 Observatory Panel | $36 + 29\,M_\odot$ | 410 Mpc | LIGO |

---

## Quick Start

```bash
pip install -e ".[dev]"

# List all presets with chirp mass, peak frequency, and peak strain
gravwave list

# Inspect detailed GR/PN telemetry for GW150914
gravwave analyze gw150914-first

# Render a high-res spacetime ripple + spectrogram + strain panel
gravwave render gw150914-first -o gw150914.png

# Export a playable .wav sound of the gravitational-wave chirp
gravwave audio gw150914-first -o chirp.wav

# Generate the 3x2 comparison proof sheet and animated demo GIF
gravwave sheet -o docs/proof-sheet.png
gravwave demo gw150914-first -o docs/demo.gif

# Launch the interactive dark-mode local web studio (sliders + live WAV/PNG download)
gravwave studio --port 8765
```

---

## Test phase and peak convergence

```bash
python -m gravwave.cli analyze gw150914-first --samples 513 --json
python -m gravwave.cli analyze gw150914-first --samples 2049 --json
python -m pytest -q tests/test_phase.py
```

These grids have identical endpoints. Every fourth sample of the finer grid corresponds to a time on the coarse grid. The phase and both strain polarizations agree at these times. The model integrates the inspiral power law, cosine frequency bridge and constant ringdown frequency analytically. Phase zero is the physical merger at t = 0, even when that instant falls between samples.

Both runs report a continuous plus-polarization peak `h_peak` near 2.267 × 10⁻²¹. The largest sampled magnitude `sampled_h_peak` depends on resolution. `merger_idx` selects the first sample at or after zero. The JSON flag `below_nyquist` checks that the peak frequency lies below half the sample rate. The spectrogram refuses undersampled series. Increase the sample count until the quantities of interest converge.

The waveform is an educational leading-order inspiral with a phenomenological merger and ringdown. The preset names identify example parameters. The simulation contains no observatory recording.

## Export a time–frequency diagram

```bash
python -m gravwave.cli analyze gw150914-first --samples 131073 --spectrogram > spectrum.json
python -m pytest -W error tests/test_spectrum.py
```

The `spectrogram` object contains merger-relative `time_s`, ascending
`frequency_hz` and an `intensity` matrix with frequencies along rows and
times along columns. Intensity ranges from zero at −48 dB or lower to one
at the largest windowed Fourier magnitude. It is a display scale.
No detector noise model or physical power calibration is applied.

The default odd Hann window spans approximately one eighth of the event.
Its sample count grows with the input grid so increasing `--samples`
preserves the visible chirp band. At 2,049 and 131,073 waveform samples
the example produces the same 38 frequency bins. The Python argument
`n_fft` caps the window in samples before zero padding. A cap too small
to resolve any positive frequency up to the peak raises an error.

## License

MIT License — Copyright (c) 2026 proofgauge.

### Small screens

The Studio adapts its controls and preview to narrow windows. Resizing the page leaves the export dimensions unchanged.

To check the layout locally, start `gravwave studio` on the loopback address.
With Node.js, Playwright and Chromium installed, run the command below in a
second terminal. Set `STUDIO_URL` to the local URL printed by Studio.
The test checks the actual page at eight widths from 320 to 1280 pixels.
Playwright is only needed for this test.

```sh
node tests/check-studio.cjs "$STUDIO_URL"
```

For thumbnails below 240 pixels wide or 135 pixels high, the renderer fits a full panel inside the requested canvas and pads unused space with the background color.

## GIF timing and export

Use `demo --fps 24` for a 24 fps timeline. The default is 10 fps. Accepted rates
are integers from 1 to 100. GIF stores time in 10 ms units. Rounding each frame
boundary keeps the cumulative error within 5 ms. For example, six frames at
24 fps take 250 ms. Identical frames may merge. Some viewers impose a longer
minimum delay, especially above 50 fps.

The encoder writes a temporary GIF alongside the destination, then replaces
the target once encoding succeeds. Use a regular file, allow room for the new
GIF and avoid concurrent writers. The frames are still held in memory.

Run `python -m pytest -q tests/test_gif_output.py` for the export checks.
