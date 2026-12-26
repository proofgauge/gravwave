"""Museum-grade dark-space PIL/NumPy renderer for gravwave."""

from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from gravwave import _gif
from gravwave.physics import (
    BinaryConfig,
    SimulationResult,
    SpacetimeField,
    compute_spacetime_field,
    compute_spectrogram,
    simulate_event,
)
from gravwave.presets import PRESET_LIST

# Deep observatory dark-mode colors
BG_MAIN = (6, 9, 18)
BG_PANEL = (11, 16, 30)
BG_CARD = (15, 22, 40)
BORDER_SUBTLE = (34, 48, 78)
BORDER_GLOW = (54, 82, 128)
TEXT_PRIMARY = (238, 244, 255)
TEXT_MUTED = (140, 158, 190)
TEXT_DIM = (95, 114, 148)

# Positive / negative quadrupole ripple RGB accents per palette
PALETTES: dict[str, tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]] = {
    # (pos_rgb, neg_rgb, accent_rgb)
    "cyan-amber": ((0, 229, 255), (255, 158, 44), (56, 232, 255)),
    "cyan-violet": ((34, 211, 238), (186, 85, 255), (192, 132, 252)),
    "gold-violet": ((255, 196, 61), (147, 51, 234), (251, 191, 36)),
    "emerald-amber": ((16, 232, 172), (255, 145, 56), (52, 211, 153)),
    "indigo-cyan": ((99, 145, 255), (0, 240, 220), (129, 170, 255)),
}

_FONT_CANDIDATES_BOLD = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
)
_FONT_CANDIDATES_REG = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
)
_FONT_CANDIDATES_MONO = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
)


def _load_font(size: int, *, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    size = max(8, int(size))
    candidates = _FONT_CANDIDATES_MONO if mono else (_FONT_CANDIDATES_BOLD if bold else _FONT_CANDIDATES_REG)
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def format_mass(m_solar: float) -> str:
    if m_solar >= 1.0e5:
        return f"{m_solar / 1.0e6:.2f}M Msun"
    if m_solar >= 1.0e3:
        return f"{m_solar / 1.0e3:.1f}k Msun"
    if m_solar >= 100.0:
        return f"{m_solar:.1f} Msun"
    return f"{m_solar:.2f} Msun"


def format_freq(f_hz: float) -> str:
    if f_hz >= 1000.0:
        return f"{f_hz / 1000.0:.2f} kHz"
    if f_hz >= 1.0:
        return f"{f_hz:.1f} Hz"
    return f"{f_hz * 1000.0:.2f} mHz"


def format_strain(h: float) -> str:
    if h <= 0:
        return "0"
    exp = int(math.floor(math.log10(h)))
    mant = h / (10.0**exp)
    return f"{mant:.2f}e{exp}"


def format_time_span(t_s: float) -> str:
    a = abs(t_s)
    if a >= 60.0:
        return f"{t_s / 60.0:+.1f}m"
    if a >= 1.0:
        return f"{t_s:+.2f}s"
    return f"{t_s * 1000.0:+.0f}ms"


def _colorize_ripple_field(field: np.ndarray, palette_key: str) -> Image.Image:
    """Map normalized 2D strain field in [-1, 1] to a glowing dark-space RGB image."""
    pos_rgb, neg_rgb, _ = PALETTES.get(palette_key, PALETTES["cyan-amber"])
    h, w = field.shape
    pos = np.clip(field, 0.0, 1.0)
    neg = np.clip(-field, 0.0, 1.0)

    # Nonlinear glow curve for dramatic bright spiral crests against deep void
    p_glow = pos**0.82
    n_glow = neg**0.82
    core_hot = np.clip((np.abs(field) - 0.72) / 0.28, 0.0, 1.0) ** 1.6

    # Radial vignette to frame the spacetime ripple naturally
    yy, xx = np.mgrid[0:h, 0:w]
    xn = (xx / max(w - 1, 1)) * 2.0 - 1.0
    yn = (yy / max(h - 1, 1)) * 2.0 - 1.0
    r2 = xn * xn + yn * yn
    vig = np.clip(1.0 - 0.30 * np.maximum(r2 - 0.65, 0.0), 0.45, 1.0)

    rgb = np.zeros((h, w, 3), dtype=np.float64)
    for c in range(3):
        base = BG_MAIN[c] + 3.0
        val = base + p_glow * pos_rgb[c] + n_glow * neg_rgb[c] + core_hot * 95.0
        rgb[:, :, c] = np.clip(val * vig, 0.0, 255.0)

    # Subtle warped spacetime coordinate grid bent by local strain
    warp = 0.045 * field
    gx = np.abs(((xn + warp + 1.0) * 6.0) % 1.0 - 0.5)
    gy = np.abs(((yn - warp + 1.0) * 6.0) % 1.0 - 0.5)
    grid_mask = (gx < 0.022) | (gy < 0.022)
    rgb[grid_mask] = np.clip(rgb[grid_mask] + np.array([16.0, 24.0, 40.0]), 0.0, 255.0)

    return Image.fromarray(rgb.astype(np.uint8), mode="RGB")


def _colorize_spectrogram(power_norm: np.ndarray, palette_key: str) -> Image.Image:
    """Map normalized spectrogram [0, 1] (low freq at row 0) to a crisp LIGO-style heatmap."""
    # Flip vertically so high frequency is at the top
    p = np.flipud(np.clip(power_norm, 0.0, 1.0))
    # Rich inferno/cyan-gold stop table
    if palette_key == "cyan-violet":
        stops = np.array([
            [8, 12, 26],
            [36, 22, 86],
            [122, 42, 178],
            [34, 195, 235],
            [240, 250, 255],
        ], dtype=np.float64)
    else:
        stops = np.array([
            [7, 11, 24],
            [20, 42, 92],
            [0, 150, 200],
            [255, 168, 42],
            [255, 248, 220],
        ], dtype=np.float64)

    t = p * (len(stops) - 1)
    idx0 = np.clip(np.floor(t).astype(np.int32), 0, len(stops) - 2)
    frac = (t - idx0)[:, :, None]
    rgb = stops[idx0] * (1.0 - frac) + stops[idx0 + 1] * frac
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")


def _draw_binary_bodies(
    img: Image.Image,
    box: tuple[int, int, int, int],
    st: SpacetimeField,
    config: BinaryConfig,
) -> None:
    """Draw glowing orbital trails and event horizons / neutron stars onto the field panel."""
    draw = ImageDraw.Draw(img, "RGBA")
    x0, y0, x1, y1 = box
    bw = x1 - x0
    bh = y1 - y0
    cx = x0 + bw * 0.5
    cy = y0 + bh * 0.5
    scale = min(bw, bh) * 0.5

    def to_px(xy: tuple[float, float]) -> tuple[float, float]:
        return (cx + xy[0] * scale, cy + xy[1] * scale)

    pos_rgb, neg_rgb, _ = PALETTES.get(config.palette, PALETTES["cyan-amber"])

    # Orbital trails
    for trail, rgb in ((st.trail1, pos_rgb), (st.trail2, neg_rgb)):
        if len(trail) >= 2:
            n = len(trail)
            for i in range(n - 1):
                alpha = int(170 * ((i + 1) / n) ** 1.6)
                p0 = to_px((float(trail[i, 0]), float(trail[i, 1])))
                p1 = to_px((float(trail[i + 1, 0]), float(trail[i + 1, 1])))
                draw.line([p0, p1], fill=(rgb[0], rgb[1], rgb[2], alpha), width=max(1, bw // 220))

    def draw_body(xy: tuple[float, float], rad_norm: float, kind: str, glow_rgb: tuple[int, int, int]) -> None:
        if rad_norm <= 0:
            return
        px, py = to_px(xy)
        r = max(4.0, rad_norm * scale)
        # Soft outer photon-ring / magnetosphere halo
        for mult, alpha in ((2.4, 38), (1.75, 78), (1.32, 165)):
            rr = r * mult
            draw.ellipse([px - rr, py - rr, px + rr, py + rr], fill=(glow_rgb[0], glow_rgb[1], glow_rgb[2], alpha))
        if kind == "bh":
            # Crisp bright photon ring + obsidian event horizon
            rr = r * 1.12
            draw.ellipse([px - rr, py - rr, px + rr, py + rr], fill=(245, 250, 255, 235))
            draw.ellipse([px - r, py - r, px + r, py + r], fill=(3, 5, 10, 255))
        else:
            # Luminous neutron star core
            draw.ellipse([px - r, py - r, px + r, py + r], fill=(225, 248, 255, 255))

    if st.merged:
        draw_body(st.body1_xy, st.radius1, "bh", (255, 224, 150))
    else:
        draw_body(st.body1_xy, st.radius1, config.kind1, pos_rgb)
        draw_body(st.body2_xy, st.radius2, config.kind2, neg_rgb)


def _draw_spectrogram_panel(
    img: Image.Image,
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    sim: SimulationResult,
    t_norm: float,
    title: str,
    f_small: ImageFont.ImageFont,
    f_micro: ImageFont.ImageFont,
    *,
    show_axes: bool = True,
) -> None:
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(box, radius=6, fill=BG_PANEL, outline=BORDER_SUBTLE, width=1)

    bh = max(1, y1 - y0)
    pad_l = max(6, int((x1 - x0) * 0.11)) if show_axes else 6
    pad_r = max(4, min(10, (x1 - x0) // 16))
    pad_t = min(max(10, int(bh * 0.16)), max(4, bh // 3))
    pad_b = min(max(10, int(bh * 0.14)), max(4, bh // 4)) if show_axes else 4

    px0 = x0 + pad_l
    py0 = y0 + pad_t
    px1 = max(px0 + 8, x1 - pad_r)
    py1 = max(py0 + 8, y1 - pad_b)
    pw = px1 - px0
    ph = py1 - py0

    times, freqs, power = compute_spectrogram(sim, n_time_bins=120)
    spec_img = _colorize_spectrogram(power, sim.config.palette).resize((pw, ph), Image.Resampling.BILINEAR)
    img.paste(spec_img, (px0, py0))
    draw.rectangle([px0, py0, px1, py1], outline=BORDER_SUBTLE, width=1)

    # Panel title
    draw.text((x0 + 8, y0 + 3), title, fill=TEXT_MUTED, font=f_small)

    # Merger vertical marker (t_rel = 0)
    t_min, t_max = float(sim.t_rel[0]), float(sim.t_rel[-1])
    t_span = max(t_max - t_min, 1e-12)
    mx = int(px0 + ((0.0 - t_min) / t_span) * pw)
    if px0 < mx < px1:
        for y in range(py0 + 2, py1 - 2, 6):
            draw.line([(mx, y), (mx, min(y + 3, py1 - 2))], fill=(255, 255, 255), width=1)

    # Current time cursor
    cx = int(px0 + np.clip(t_norm, 0.0, 1.0) * pw)
    draw.line([(cx, py0), (cx, py1)], fill=(0, 235, 255), width=1)

    if show_axes:
        f_top = float(freqs[-1])
        f_mid = 0.5 * f_top
        draw.text((x0 + 4, py0), format_freq(f_top), fill=TEXT_DIM, font=f_micro)
        draw.text((x0 + 4, py0 + ph // 2 - 4), format_freq(f_mid), fill=TEXT_DIM, font=f_micro)
        draw.text((px0, py1 + 2), format_time_span(t_min), fill=TEXT_DIM, font=f_micro)
        t0_x = max(px0 + 34, min(mx - 10, px1 - 24))
        draw.text((t0_x, py1 + 2), "t=0", fill=TEXT_MUTED, font=f_micro)
        right_lbl = format_time_span(t_max)
        right_x = px1 - len(right_lbl) * 6 - 2
        if right_x > t0_x + 28:
            draw.text((right_x, py1 + 2), right_lbl, fill=TEXT_DIM, font=f_micro)


def _draw_waveform_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    sim: SimulationResult,
    t_norm: float,
    f_small: ImageFont.ImageFont,
    f_micro: ImageFont.ImageFont,
    *,
    ligo_dual: bool = False,
) -> None:
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(box, radius=6, fill=BG_PANEL, outline=BORDER_SUBTLE, width=1)

    bh = max(1, y1 - y0)
    pad_l = max(6, min(12, (x1 - x0) // 16))
    pad_r = max(4, min(10, (x1 - x0) // 16))
    pad_t = min(max(10, int(bh * 0.18)), max(4, bh // 3))
    pad_b = min(max(8, int(bh * 0.14)), max(4, bh // 4))
    px0 = x0 + pad_l
    py0 = y0 + pad_t
    px1 = max(px0 + 8, x1 - pad_r)
    py1 = max(py0 + 8, y1 - pad_b)
    pw = px1 - px0
    ph = py1 - py0
    mid_y = py0 + ph * 0.5

    pos_rgb, neg_rgb, accent_rgb = PALETTES.get(sim.config.palette, PALETTES["cyan-amber"])

    # Horizontal zero line
    draw.line([(px0, mid_y), (px1, mid_y)], fill=(30, 42, 68), width=1)

    # Merger vertical marker
    t_min, t_max = float(sim.t_rel[0]), float(sim.t_rel[-1])
    t_span = max(t_max - t_min, 1e-12)
    mx = int(px0 + ((0.0 - t_min) / t_span) * pw)
    if px0 < mx < px1:
        for y in range(py0 + 2, py1 - 2, 6):
            draw.line([(mx, y), (mx, min(y + 3, py1 - 2))], fill=(120, 140, 175), width=1)

    # Resample waveform onto pixel columns
    n_pts = min(pw, 420)
    u = np.linspace(0.0, 1.0, n_pts)
    hp = np.interp(u, sim.t_norm, sim.h_plus) / max(sim.h_peak, 1e-40)
    hx = np.interp(u, sim.t_norm, sim.h_cross) / max(sim.h_peak, 1e-40)
    xs = px0 + u * pw

    if ligo_dual:
        # Deterministic realistic LIGO H1 & L1 whitened noise + GR template overlay
        rng = np.random.default_rng(150914)
        noise_h1 = rng.normal(0.0, 0.14, size=n_pts)
        noise_l1 = rng.normal(0.0, 0.14, size=n_pts)
        # Light 3-point band-limit smoothing
        kernel = np.array([0.25, 0.5, 0.25])
        noise_h1 = np.convolve(noise_h1, kernel, mode="same")
        noise_l1 = np.convolve(noise_l1, kernel, mode="same")

        h1_pts = [(float(xs[i]), float(mid_y - (hp[i] * 0.80 + noise_h1[i]) * (ph * 0.44))) for i in range(n_pts)]
        l1_pts = [(float(xs[i]), float(mid_y - (hp[i] * 0.78 + noise_l1[i]) * (ph * 0.44))) for i in range(n_pts)]
        gr_pts = [(float(xs[i]), float(mid_y - hp[i] * 0.80 * (ph * 0.44))) for i in range(n_pts)]

        draw.line(h1_pts, fill=(0, 215, 255), width=1)
        draw.line(l1_pts, fill=(255, 162, 52), width=1)
        draw.line(gr_pts, fill=(245, 250, 255), width=2)

        draw.text((x0 + 8, y0 + 3), "LIGO H1 / L1 WHITENED STRAIN + GR TEMPLATE", fill=TEXT_MUTED, font=f_small)
        draw.text((px1 - 155, y0 + 4), "H1 cyan | L1 amber | GR white", fill=TEXT_DIM, font=f_micro)
    else:
        hx_pts = [(float(xs[i]), float(mid_y - hx[i] * (ph * 0.40))) for i in range(n_pts)]
        hp_pts = [(float(xs[i]), float(mid_y - hp[i] * (ph * 0.43))) for i in range(n_pts)]
        draw.line(hx_pts, fill=(neg_rgb[0] // 2, neg_rgb[1] // 2, neg_rgb[2] // 2), width=1)
        draw.line(hp_pts, fill=pos_rgb, width=max(1, pw // 210))

        # Highlight current cursor point on h_+(t)
        cur_idx = int(np.clip(round(t_norm * (n_pts - 1)), 0, n_pts - 1))
        cx, cy = hp_pts[cur_idx]
        draw.line([(cx, py0), (cx, py1)], fill=(70, 110, 160), width=1)
        draw.ellipse([cx - 3.5, cy - 3.5, cx + 3.5, cy + 3.5], fill=accent_rgb, outline=(255, 255, 255), width=1)

        draw.text((x0 + 8, y0 + 3), f"STRAIN h+(t)  |  h_peak = {format_strain(sim.h_peak)}", fill=TEXT_MUTED, font=f_small)

    draw.text((px0, py1 + 1), "INSPIRAL", fill=TEXT_DIM, font=f_micro)
    if px0 + 45 < mx < px1 - 45:
        draw.text((mx - 16, py1 + 1), "MERGER", fill=TEXT_MUTED, font=f_micro)
    draw.text((px1 - 48, py1 + 1), "RINGDOWN", fill=TEXT_DIM, font=f_micro)


def render_event_image(
    config: BinaryConfig,
    *,
    width: int = 960,
    height: int = 540,
    phase: float | None = None,
    sim: SimulationResult | None = None,
) -> Image.Image:
    """Render a complete dark-space gravitational-wave visualization panel."""
    if width < 1 or height < 1:
        raise ValueError("Image dimensions must be positive")
    if width < 240 or height < 135:
        # Keep panel padding and the telemetry badge on a consistent drawing grid.
        full = render_event_image(config, phase=phase, sim=sim)
        return ImageOps.pad(full, (width, height), method=Image.Resampling.LANCZOS, color=BG_MAIN)
    sim = simulate_event(config) if sim is None else sim
    t_norm = config.default_phase if phase is None else float(np.clip(phase, 0.02, 0.995))

    img = Image.new("RGB", (width, height), BG_MAIN)
    draw = ImageDraw.Draw(img)

    # Proportional typography
    s = min(width / 960.0, height / 540.0)
    f_title = _load_font(int(20 * s), bold=True)
    f_sub = _load_font(int(12 * s), bold=False)
    f_badge = _load_font(int(11 * s), bold=True, mono=True)
    f_small = _load_font(int(11 * s), bold=True)
    f_micro = _load_font(int(9.5 * s), mono=True)
    f_val = _load_font(int(13 * s), bold=True, mono=True)

    pad = max(4, int(14 * s))
    header_h = max(18, int(56 * s))
    footer_h = max(20, int(60 * s))

    _, _, accent_rgb = PALETTES.get(config.palette, PALETTES["cyan-amber"])

    # --- Header Bar ---
    draw.text((pad, max(4, int(7 * s))), config.title, fill=TEXT_PRIMARY, font=f_title)
    draw.text((pad, max(22, int(31 * s))), config.subtitle, fill=TEXT_MUTED, font=f_sub)

    st = compute_spacetime_field(sim, t_norm, grid_size=max(160, min(320, int(height * 0.62))))
    badge_text = f"{config.band}  |  {st.phase_label}"
    badge_w = max(92, int(len(badge_text) * 7.5 * s + 18 * s))
    bx1 = width - pad
    bx0 = bx1 - badge_w
    by0 = max(8, int(14 * s))
    by1 = by0 + max(20, int(26 * s))
    draw.rounded_rectangle([bx0, by0, bx1, by1], radius=5, fill=BG_CARD, outline=accent_rgb, width=1)
    draw.text((bx0 + int(9 * s), by0 + int(6 * s)), badge_text, fill=accent_rgb, font=f_badge)

    # --- Middle Workspace ---
    wy0 = header_h
    wy1 = height - footer_h - int(6 * s)
    wh = max(40, wy1 - wy0)

    if config.layout == "ligo":
        # Observatory-grade dual-detector strain + panoramic Q-transform chirp spectrogram
        top_h = int(wh * 0.44)
        gap = max(6, int(10 * s))
        wave_box = (pad, wy0, width - pad, wy0 + top_h)
        spec_box = (pad, wy0 + top_h + gap, width - pad, wy1)
        _draw_waveform_panel(draw, wave_box, sim, t_norm, f_small, f_micro, ligo_dual=True)
        _draw_spectrogram_panel(
            img,
            draw,
            spec_box,
            sim,
            t_norm,
            "Q-TRANSFORM TIME-FREQUENCY CHIRP SPECTROGRAM",
            f_small,
            f_micro,
            show_axes=True,
        )
    else:
        # Left: 2D Spacetime Quadrupole Ripple Field | Right: Spectrogram + Strain Waveform
        gap = max(8, int(12 * s))
        left_w = int((width - 2 * pad - gap) * 0.50)
        left_box = (pad, wy0, pad + left_w, wy1)

        # Render 2D spacetime field inside left_box
        draw.rounded_rectangle(left_box, radius=6, fill=BG_PANEL, outline=BORDER_GLOW, width=1)
        fx0, fy0, fx1, fy1 = left_box[0] + 2, left_box[1] + 2, left_box[2] - 2, left_box[3] - 2
        field_img = _colorize_ripple_field(st.field, config.palette).resize(
            (max(8, fx1 - fx0), max(8, fy1 - fy0)),
            Image.Resampling.BILINEAR,
        )
        img.paste(field_img, (fx0, fy0))
        _draw_binary_bodies(img, (fx0, fy0, fx1, fy1), st, config)

        # Subtle corner telemetry badge on field
        draw = ImageDraw.Draw(img)
        draw.rectangle([fx0 + 6, fy0 + 5, fx0 + int(170 * s), fy0 + int(22 * s)], fill=(6, 9, 18))
        draw.text((fx0 + 10, fy0 + 7), f"h+(x,y)  f={format_freq(st.freq_hz)}", fill=accent_rgb, font=f_micro)

        # Right column: Top Spectrogram + Bottom Strain Waveform
        rx0 = pad + left_w + gap
        rx1 = width - pad
        top_h = int((wh - gap) * 0.52)
        spec_box = (rx0, wy0, rx1, wy0 + top_h)
        wave_box = (rx0, wy0 + top_h + gap, rx1, wy1)

        _draw_spectrogram_panel(
            img,
            draw,
            spec_box,
            sim,
            t_norm,
            "CHIRP SPECTROGRAM f(t)",
            f_small,
            f_micro,
            show_axes=True,
        )
        _draw_waveform_panel(draw, wave_box, sim, t_norm, f_small, f_micro, ligo_dual=False)

    # --- Bottom Telemetry HUD (4 Equal Cards) ---
    fy_top = height - footer_h
    fy_bot = height - max(6, int(10 * s))
    card_gap = max(6, int(10 * s))
    card_w = (width - 2 * pad - 3 * card_gap) // 4

    metrics = [
        ("CHIRP MASS Mc", format_mass(sim.m_chirp_solar)),
        ("PEAK FREQ f_pk", format_freq(sim.f_peak_hz)),
        ("PEAK STRAIN h_pk", format_strain(sim.h_peak)),
        ("RADIATED dM c^2", format_mass(sim.radiated_mass_solar)),
    ]
    for i, (label, val) in enumerate(metrics):
        cx0 = pad + i * (card_w + card_gap)
        cx1 = cx0 + card_w
        draw.rounded_rectangle([cx0, fy_top, cx1, fy_bot], radius=5, fill=BG_CARD, outline=BORDER_SUBTLE, width=1)
        draw.text((cx0 + int(9 * s), fy_top + int(5 * s)), label, fill=TEXT_DIM, font=f_micro)
        draw.text((cx0 + int(9 * s), fy_top + int(20 * s)), val, fill=TEXT_PRIMARY, font=f_val)

    return img


def render_event_png_bytes(
    config: BinaryConfig,
    *,
    width: int = 960,
    height: int = 540,
    phase: float | None = None,
) -> bytes:
    """Render an event directly to PNG bytes for web/API use."""
    img = render_event_image(config, width=width, height=height, phase=phase)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def render_proof_sheet(
    output_path: str | Path,
    *,
    cell_width: int = 720,
    cell_height: int = 410,
) -> Path:
    """Render a 3x2 comparison proof sheet covering all 6 astrophysical presets."""
    cols, rows = 3, 2
    margin = 20
    gap = 16
    banner_h = 62
    sheet_w = 2 * margin + cols * cell_width + (cols - 1) * gap
    sheet_h = banner_h + margin + rows * cell_height + (rows - 1) * gap + margin

    sheet = Image.new("RGB", (sheet_w, sheet_h), (4, 6, 13))
    draw = ImageDraw.Draw(sheet)

    f_head = _load_font(26, bold=True)
    f_sub = _load_font(13, bold=False)
    draw.text((margin, 12), "gravwave v1.0.0 — Gravitational-Wave Binary Inspiral, Merger & Ringdown", fill=TEXT_PRIMARY, font=f_head)
    draw.text(
        (margin, 43),
        "First-Principles Peters-Mathews PN Chirp  ·  2D Quadrupole Spacetime Ripples  ·  QNM Ringdown  ·  LIGO & LISA Bands",
        fill=TEXT_MUTED,
        font=f_sub,
    )

    for idx, preset in enumerate(PRESET_LIST[:6]):
        r = idx // cols
        c = idx % cols
        cfg = BinaryConfig.from_preset(preset.key)
        cell_img = render_event_image(cfg, width=cell_width, height=cell_height)
        x = margin + c * (cell_width + gap)
        y = banner_h + r * (cell_height + gap)
        sheet.paste(cell_img, (x, y))
        draw.rectangle([x, y, x + cell_width, y + cell_height], outline=BORDER_GLOW, width=1)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, format="PNG", optimize=True)
    return out


def render_demo_gif(
    output_path: str | Path,
    *,
    preset_key: str = "gw150914-first",
    width: int = 480,
    height: int = 270,
    n_frames: int = 44,
    fps: int = 10,
) -> Path:
    """Render an animated GIF (480x270, 10 fps) of binary inspiral, merger, and ringdown."""
    _gif.validate(n_frames, fps)
    cfg = BinaryConfig.from_preset(preset_key)
    sim = simulate_event(cfg, n_samples=2048)

    # Smoothly sweep from early inspiral through merger flash into QNM ringdown
    phases = np.linspace(0.08, 0.96, n_frames)
    frames: list[Image.Image] = []
    for p in phases:
        frame = render_event_image(cfg, width=width, height=height, phase=float(p), sim=sim)
        frames.append(frame.quantize(colors=160, method=Image.Quantize.MEDIANCUT))

    return _gif.save(output_path, frames, fps)
