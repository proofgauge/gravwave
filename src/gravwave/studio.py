"""Zero-dependency dark-mode interactive web studio for gravwave."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from gravwave.physics import BinaryConfig, simulate_event, synthesize_chirp_wav_bytes
from gravwave.presets import PRESET_LIST
from gravwave.renderer import format_freq, format_mass, format_strain, render_event_png_bytes


def _parse_config(qs: dict[str, list[str]]) -> tuple[BinaryConfig, float | None]:
    preset = qs.get("preset", ["gw150914-first"])[0]
    m1 = float(qs["m1"][0]) if "m1" in qs and qs["m1"][0] else None
    m2 = float(qs["m2"][0]) if "m2" in qs and qs["m2"][0] else None
    dist = float(qs["distance"][0]) if "distance" in qs and qs["distance"][0] else None
    inc = float(qs["inclination"][0]) if "inclination" in qs and qs["inclination"][0] else None
    phase = float(qs["phase"][0]) if "phase" in qs and qs["phase"][0] else None
    cfg = BinaryConfig.from_preset(preset, m1_solar=m1, m2_solar=m2, distance_mpc=dist, inclination_deg=inc)
    return cfg, phase


def build_studio_html() -> str:
    presets_json = json.dumps([
        {
            "key": p.key,
            "title": p.title,
            "subtitle": p.subtitle,
            "m1": p.m1_solar,
            "m2": p.m2_solar,
            "distance": p.distance_mpc,
            "inclination": p.inclination_deg,
            "phase": p.default_phase,
            "band": p.band,
        }
        for p in PRESET_LIST
    ])
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>gravwave studio — Gravitational-Wave Simulator</title>
<style>
:root {{ color-scheme: dark; }}
  :root {{
    --bg: #060912; --panel: #0d1424; --card: #121c33; --border: #25365a;
    --text: #eef4ff; --muted: #8ea2c8; --accent: #00e5ff; --amber: #ff9e2c;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
    background: var(--bg); color: var(--text); display: grid;
    grid-template-columns: 320px 1fr; min-height: 100vh;
  }}
  aside {{
    background: var(--panel); border-right: 1px solid var(--border);
    padding: 20px; display: flex; flex-direction: column; gap: 14px;
  }}
  h1 {{ margin: 0; font-size: 20px; letter-spacing: 0.4px; color: var(--accent); }}
  .sub {{ font-size: 12px; color: var(--muted); margin-top: -8px; }}
  label {{ display: flex; flex-direction: column; gap: 5px; font-size: 12px; color: var(--muted); }}
  .row {{ display: flex; justify-content: space-between; font-family: ui-monospace, monospace; color: var(--text); }}
  select, input[type=range] {{ width: 100%; accent-color: var(--accent); }}
  select {{
    background: var(--card); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 8px; font-size: 13px;
  }}
  .btns {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 6px; }}
  a.btn, button {{
    background: var(--card); color: var(--text); border: 1px solid var(--accent);
    border-radius: 6px; padding: 9px 10px; font-size: 12px; font-weight: 600;
    text-align: center; text-decoration: none; cursor: pointer;
  }}
  a.btn:hover, button:hover {{ background: #182747; }}
  audio {{ width: 100%; height: 34px; margin-top: 4px; }}
  main {{ padding: 20px; display: flex; flex-direction: column; gap: 14px; align-items: center; }}
  img#preview {{
    width: 100%; max-width: 1080px; border-radius: 10px;
    border: 1px solid var(--border); background: #04060d;
  }}
  .metrics {{
    width: 100%; max-width: 1080px; display: grid;
    grid-template-columns: repeat(4, 1fr); gap: 10px;
  }}
  .card {{
    background: var(--card); border: 1px solid var(--border);
    border-radius: 8px; padding: 10px 12px;
  }}
  .card .k {{ font-size: 10px; color: var(--muted); text-transform: uppercase; }}
  .card .v {{ font-size: 15px; font-weight: 700; font-family: ui-monospace, monospace; margin-top: 4px; }}

@media (max-width: 900px) {{
  body {{ grid-template-columns: minmax(0, 1fr); }}
  aside, main {{ min-width: 0; padding: 14px; }}
  .row {{ flex-wrap: wrap; gap: 6px; }}
  label, input, select {{ min-width: 0; }}
  .metrics {{ grid-template-columns: repeat(auto-fit, minmax(min(138px, 100%), 1fr)); }}
  .card {{ overflow-wrap: anywhere; }}
  audio {{ min-width: 0; max-width: 100%; }}
  .btns {{ grid-template-columns: repeat(auto-fit, minmax(min(134px, 100%), 1fr)); }}
}}
</style>
</head>
<body>
<aside>
  <h1>gravwave studio</h1>
  <div class="sub">First-Principles GR / PN Inspiral &amp; Chirp Lab</div>
  <label>Event Preset
    <select id="preset"></select>
  </label>
  <label><span class="row"><span>Mass 1 (M☉)</span><span id="v-m1"></span></span>
    <input id="m1" type="range" min="1" max="150" step="0.5" />
  </label>
  <label><span class="row"><span>Mass 2 (M☉)</span><span id="v-m2"></span></span>
    <input id="m2" type="range" min="1" max="150" step="0.5" />
  </label>
  <label><span class="row"><span>Distance (Mpc)</span><span id="v-dist"></span></span>
    <input id="dist" type="range" min="10" max="7000" step="10" />
  </label>
  <label><span class="row"><span>Inclination (deg)</span><span id="v-inc"></span></span>
    <input id="inc" type="range" min="0" max="90" step="1" />
  </label>
  <label><span class="row"><span>Time Phase</span><span id="v-phase"></span></span>
    <input id="phase" type="range" min="0.05" max="0.98" step="0.01" />
  </label>
  <div class="btns">
    <a id="dl-png" class="btn" download="gravwave.png">Download PNG</a>
    <a id="dl-wav" class="btn" download="gravwave-chirp.wav">Download WAV</a>
  </div>
  <audio id="player" controls></audio>
</aside>
<main>
  <img id="preview" alt="Gravitational-wave visualization" />
  <div class="metrics">
    <div class="card"><div class="k">Chirp Mass</div><div class="v" id="m-mc">-</div></div>
    <div class="card"><div class="k">Peak Frequency</div><div class="v" id="m-fpk">-</div></div>
    <div class="card"><div class="k">Peak Strain h+</div><div class="v" id="m-hpk">-</div></div>
    <div class="card"><div class="k">Radiated Energy</div><div class="v" id="m-rad">-</div></div>
  </div>
</main>
<script>
const PRESETS = {presets_json};
const els = {{
  preset: document.getElementById('preset'),
  m1: document.getElementById('m1'), m2: document.getElementById('m2'),
  dist: document.getElementById('dist'), inc: document.getElementById('inc'),
  phase: document.getElementById('phase'), preview: document.getElementById('preview'),
  dlPng: document.getElementById('dl-png'), dlWav: document.getElementById('dl-wav'),
  player: document.getElementById('player'),
}};
PRESETS.forEach(p => {{
  const opt = document.createElement('option');
  opt.value = p.key; opt.textContent = p.title + ' — ' + p.band;
  els.preset.appendChild(opt);
}});
let timer = null;
function applyPreset(key) {{
  const p = PRESETS.find(x => x.key === key) || PRESETS[0];
  const isLisa = p.m1 >= 1e4;
  els.m1.max = isLisa ? 2e6 : 150; els.m1.step = isLisa ? 5e4 : 0.5;
  els.m2.max = isLisa ? 2e6 : 150; els.m2.step = isLisa ? 5e4 : 0.5;
  els.m1.value = p.m1; els.m2.value = p.m2;
  els.dist.value = p.distance; els.inc.value = p.inclination; els.phase.value = p.phase;
  update(true);
}}
function queryStr() {{
  return new URLSearchParams({{
    preset: els.preset.value, m1: els.m1.value, m2: els.m2.value,
    distance: els.dist.value, inclination: els.inc.value, phase: els.phase.value,
  }}).toString();
}}
function update(refreshAudio=false) {{
  document.getElementById('v-m1').textContent = els.m1.value;
  document.getElementById('v-m2').textContent = els.m2.value;
  document.getElementById('v-dist').textContent = els.dist.value;
  document.getElementById('v-inc').textContent = els.inc.value + '°';
  document.getElementById('v-phase').textContent = Number(els.phase.value).toFixed(2);
  const qs = queryStr();
  els.preview.src = '/api/render.png?' + qs;
  els.dlPng.href = '/api/render.png?' + qs;
  els.dlWav.href = '/api/audio.wav?' + qs;
  if (refreshAudio) els.player.src = '/api/audio.wav?' + qs;
  fetch('/api/analyze?' + qs).then(r => r.json()).then(d => {{
    document.getElementById('m-mc').textContent = d.m_chirp_fmt;
    document.getElementById('m-fpk').textContent = d.f_peak_fmt;
    document.getElementById('m-hpk').textContent = d.h_peak_fmt;
    document.getElementById('m-rad').textContent = d.radiated_fmt;
  }});
}}
els.preset.addEventListener('change', () => applyPreset(els.preset.value));
['m1','m2','dist','inc','phase'].forEach(id => {{
  els[id].addEventListener('input', () => {{
    clearTimeout(timer);
    timer = setTimeout(() => update(id !== 'phase'), 120);
  }});
}});
applyPreset(PRESETS[0].key);
</script>
</body>
</html>"""


class StudioHandler(BaseHTTPRequestHandler):
    """HTTP handler for the gravwave interactive studio."""

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def _send_bytes(self, body: bytes, content_type: str, status: int = HTTPStatus.OK, filename: str | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if filename:
            self.send_header("Content-Disposition", f'inline; filename="{filename}"')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        try:
            if parsed.path in ("/", "/index.html"):
                self._send_bytes(build_studio_html().encode("utf-8"), "text/html; charset=utf-8")
            elif parsed.path == "/api/analyze":
                cfg, _ = _parse_config(qs)
                sim = simulate_event(cfg, n_samples=1024)
                payload = {
                    "title": cfg.title,
                    "m_chirp_solar": sim.m_chirp_solar,
                    "m_chirp_fmt": format_mass(sim.m_chirp_solar),
                    "f_peak_hz": sim.f_peak_hz,
                    "f_peak_fmt": format_freq(sim.f_peak_hz),
                    "h_peak": sim.h_peak,
                    "h_peak_fmt": format_strain(sim.h_peak),
                    "radiated_mass_solar": sim.radiated_mass_solar,
                    "radiated_fmt": format_mass(sim.radiated_mass_solar) + " c^2",
                    "final_spin": sim.final_spin,
                }
                self._send_bytes(json.dumps(payload).encode("utf-8"), "application/json")
            elif parsed.path == "/api/render.png":
                cfg, phase = _parse_config(qs)
                png = render_event_png_bytes(cfg, width=960, height=540, phase=phase)
                self._send_bytes(png, "image/png", filename="gravwave.png")
            elif parsed.path == "/api/audio.wav":
                cfg, _ = _parse_config(qs)
                wav = synthesize_chirp_wav_bytes(cfg, duration_s=2.6)
                self._send_bytes(wav, "audio/wav", filename="gravwave-chirp.wav")
            else:
                self._send_bytes(b"Not Found", "text/plain", HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_bytes(json.dumps({"error": str(exc)}).encode("utf-8"), "application/json", HTTPStatus.BAD_REQUEST)


def create_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer serving the gravwave web studio."""
    return ThreadingHTTPServer((host, port), StudioHandler)


def run_studio(host: str = "127.0.0.1", port: int = 8765) -> None:
    """Run the interactive web studio until interrupted."""
    server = create_server(host=host, port=port)
    print(f"gravwave studio running at http://{host}:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
