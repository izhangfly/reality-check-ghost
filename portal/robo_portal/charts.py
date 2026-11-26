"""Server-side charts: inline SVG (styled by classes in app.css) and HTML helpers. No JS, no CDN.
Hover layer: every mark carries an SVG <title>, which browsers show as a tooltip."""
from __future__ import annotations

from datetime import datetime
from html import escape

from markupsafe import Markup


def pct(v, digits: int = 0) -> str:
    if v is None:
        return "–"
    return f"{100 * float(v):.{digits}f}%"


# ----------------------------------------------------------------------------- sequential colour (dark surface)
# One hue (blue), dark -> light on the dark surface: near-zero recedes toward the background.
_SEQ = [(0.0, (0x1f, 0x2a, 0x3a)), (0.25, (0x10, 0x42, 0x81)), (0.5, (0x25, 0x6a, 0xbf)),
        (0.75, (0x55, 0x98, 0xe7)), (1.0, (0xb7, 0xd3, 0xf6))]


def seq_color(v: float) -> tuple[str, str]:
    """(background, text colour) for a success rate in [0, 1]."""
    v = min(1.0, max(0.0, float(v)))
    for (a, ca), (b, cb) in zip(_SEQ, _SEQ[1:]):
        if v <= b:
            t = 0.0 if b == a else (v - a) / (b - a)
            rgb = tuple(round(x + (y - x) * t) for x, y in zip(ca, cb))
            break
    else:
        rgb = _SEQ[-1][1]
    text = "#0b0b0b" if v >= 0.62 else "#f0efec"
    return "#%02x%02x%02x" % rgb, text


# ----------------------------------------------------------------------------- flywheel line chart
def line_chart(points: list[tuple[str, float, str]], *, y_label: str = "success", empty: str = "No data yet") -> Markup:
    """points: [(x label, y in 0..1, tooltip)] plotted in order, single series."""
    if not points:
        return Markup(f'<div class="empty">{escape(empty)}</div>')
    W, H = 480, 240
    L, R, T, B = 40, 18, 16, 30
    pw, ph = W - L - R, H - T - B
    n = len(points)
    xs = [L + (pw * (i / (n - 1)) if n > 1 else pw / 2) for i in range(n)]
    y = lambda v: T + ph * (1 - v)  # noqa: E731
    out = [f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-label="{escape(y_label)} by round">']
    for g in (0, 0.25, 0.5, 0.75, 1.0):
        out.append(f'<line class="grid" x1="{L}" x2="{W - R}" y1="{y(g):.1f}" y2="{y(g):.1f}"/>')
        out.append(f'<text class="axis" x="{L - 6}" y="{y(g) + 4:.1f}" text-anchor="end">{int(g * 100)}%</text>')
    step = max(1, n // 8)
    for i, (lab, _, _) in enumerate(points):
        if i % step == 0 or i == n - 1:
            out.append(f'<text class="axis" x="{xs[i]:.1f}" y="{H - 10}" text-anchor="middle">{escape(lab)}</text>')
    if n > 1:
        d = " ".join(f"{'M' if i == 0 else 'L'}{xs[i]:.1f},{y(p[1]):.1f}" for i, p in enumerate(points))
        out.append(f'<path class="s1-line" d="{d}"/>')
    for i, (lab, v, tip) in enumerate(points):
        out.append(f'<g class="pt"><circle class="hit" cx="{xs[i]:.1f}" cy="{y(v):.1f}" r="12"/>'
                   f'<circle class="s1-dot" cx="{xs[i]:.1f}" cy="{y(v):.1f}" r="4.5"/>'
                   f'<title>{escape(tip)}</title></g>')
    lx, lv = xs[-1], points[-1][1]
    out.append(f'<text class="value" x="{lx - 8:.1f}" y="{y(lv) - 10:.1f}" text-anchor="end">{pct(lv)}</text>')
    out.append("</svg>")
    return Markup("".join(out))


# ----------------------------------------------------------------------------- forecast interval chart
def forecast_chart(rows: list[dict]) -> Markup:
    """rows: dicts with checkpoint, predicted_mean, lo80, hi80, sim_clean, sim_perturbed, actual_real, best(bool).
    The legend is HTML (FORECAST_LEGEND) so it never clips."""
    if not rows:
        return Markup('<div class="empty">No forecasts registered yet</div>')
    W = 600
    L, R, T = 210, 20, 12
    rh = 34
    H = T + rh * len(rows) + 26
    pw = W - L - R
    x = lambda v: L + pw * min(1.0, max(0.0, float(v)))  # noqa: E731
    out = [f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-label="Forecast real success per checkpoint">']
    for g in (0, 0.25, 0.5, 0.75, 1.0):
        out.append(f'<line class="grid" x1="{x(g):.1f}" x2="{x(g):.1f}" y1="{T - 4}" y2="{H - 22}"/>')
        out.append(f'<text class="axis" x="{x(g):.1f}" y="{H - 8}" text-anchor="middle">{int(g * 100)}%</text>')
    for i, r in enumerate(rows):
        cy = T + rh * i + rh / 2
        name = str(r.get("checkpoint") or "?")
        disp = name.removeprefix("hf://")
        short = disp if len(disp) <= 26 else "…" + disp[-25:]
        cls = "axis strong" if r.get("best") else "axis"
        out.append(f'<text class="{cls}" x="{L - 8}" y="{cy + 4:.1f}" text-anchor="end">{escape(short)}'
                   f'<title>{escape(name)}</title></text>')
        mean, lo, hi = r.get("predicted_mean"), r.get("lo80"), r.get("hi80")
        tip = (f"{name}\nforecast {pct(mean)} (80%: {pct(lo)}–{pct(hi)})\nsim clean {pct(r.get('sim_clean'))}"
               f" · sim perturbed {pct(r.get('sim_perturbed'))} · actual real {pct(r.get('actual_real'))}")
        out.append('<g class="pt">')
        out.append(f'<rect class="hit" x="{L}" y="{cy - rh / 2:.1f}" width="{pw}" height="{rh}"/>')
        if lo is not None and hi is not None:
            out.append(f'<rect class="s3-bar" x="{x(lo):.1f}" y="{cy - 5:.1f}" width="{max(2.0, x(hi) - x(lo)):.1f}" height="10"/>')
        if mean is not None:
            out.append(f'<line class="mean-tick" x1="{x(mean):.1f}" x2="{x(mean):.1f}" y1="{cy - 9:.1f}" y2="{cy + 9:.1f}"/>')
        if r.get("sim_clean") is not None:
            out.append(f'<circle class="s1-dot ring" cx="{x(r["sim_clean"]):.1f}" cy="{cy:.1f}" r="5"/>')
        if r.get("sim_perturbed") is not None:
            out.append(f'<circle class="s2-dot ring" cx="{x(r["sim_perturbed"]):.1f}" cy="{cy:.1f}" r="5"/>')
        if r.get("actual_real") is not None:
            ax = x(r["actual_real"])
            out.append(f'<path class="real-dot ring" d="M{ax:.1f},{cy - 7:.1f} L{ax + 7:.1f},{cy:.1f} L{ax:.1f},{cy + 7:.1f} L{ax - 7:.1f},{cy:.1f} Z"/>')
        out.append(f"<title>{escape(tip)}</title></g>")
    out.append("</svg>")
    return Markup("".join(out))


FORECAST_LEGEND = Markup(
    '<div class="legend"><span><i class="sw dot s1"></i>sim clean</span><span><i class="sw dot s2"></i>sim perturbed</span>'
    '<span><i class="sw bar s3"></i>forecast 80% interval</span><span><i class="sw tick"></i>forecast mean</span>'
    '<span><i class="sw diamond"></i>actual real</span></div>')


# ----------------------------------------------------------------------------- gates timeline (HTML, % positions)
def gate_positions(gates: list[dict], now: datetime, start: datetime, end: datetime) -> tuple[list[dict], float | None]:
    span = (end - start).total_seconds()
    out = []
    for g in gates:
        try:
            due = datetime.fromisoformat(str(g["due_at"]).replace("Z", "+00:00"))
        except ValueError:
            continue
        p = 100 * min(1.0, max(0.0, (due - start).total_seconds() / span))
        out.append({**g, "pos": round(p, 2)})
    now_pos = None
    if start <= now <= end:
        now_pos = round(100 * (now - start).total_seconds() / span, 2)
    return out, now_pos
