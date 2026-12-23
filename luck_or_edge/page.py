"""Self-contained HTML report. No outside files, fonts or scripts."""

import html
import json
import math

import numpy as np

from .report import FAIL, PASS, Report, show

_W, _H = 560, 270
_LEFT, _RIGHT, _TOP, _BOTTOM = 70, 20, 14, 56


def _ticks(low, high, count=5):
    """Round tick values covering low to high."""
    span = (high - low) or 1.0
    raw = span / count
    base = 10 ** math.floor(math.log10(raw))
    step = next(m * base for m in (1, 2, 2.5, 5, 10) if m * base >= raw)
    first = math.ceil(low / step - 1e-9)
    return [k * step for k in range(first, math.floor(high / step + 1e-9) + 1)]


def _label(value, ticks):
    step = ticks[1] - ticks[0] if len(ticks) > 1 else 1
    digits = max(0, -math.floor(math.log10(step) + 1e-9)) if step < 1 else (0 if step == int(step) else 1)
    return f"{value:,.{digits}f}".replace("-0", "0") if value == 0 else f"{value:,.{digits}f}"


class _Plot:
    def __init__(self, x_low, x_high, y_low, y_high):
        self.x_low, self.x_span = x_low, (x_high - x_low) or 1
        self.y_low, self.y_span = y_low, (y_high - y_low) or 1

    def x(self, v):
        return _LEFT + (v - self.x_low) / self.x_span * (_W - _LEFT - _RIGHT)

    def y(self, v):
        return _H - _BOTTOM - (v - self.y_low) / self.y_span * (_H - _TOP - _BOTTOM)

    def path(self, xs, ys):
        return "M" + "L".join(f"{self.x(a):.1f},{self.y(b):.1f}" for a, b in zip(xs, ys))


def _axes(plot, x_ticks, y_ticks, x_title):
    parts = []
    for t in y_ticks:
        y = plot.y(t)
        parts.append(f'<line class="grid" x1="{_LEFT}" x2="{_W - _RIGHT}" y1="{y:.1f}" y2="{y:.1f}"/>'
                     f'<text x="{_LEFT - 8}" y="{y + 4:.1f}" text-anchor="end">{_label(t, y_ticks)}</text>')
    for t in x_ticks:
        parts.append(f'<text x="{plot.x(t):.1f}" y="{_H - _BOTTOM + 22}" text-anchor="middle">{_label(t, x_ticks)}</text>')
    parts.append(f'<text x="{(_LEFT + _W - _RIGHT) / 2}" y="{_H - 6}" text-anchor="middle">{x_title}</text>')
    return "".join(parts)


def _equity(report):
    n = report.results.size
    keep = np.unique(np.linspace(0, n, min(n, 600) + 1).astype(int))
    equity = np.concatenate([[0.0], np.cumsum(report.results)])[keep]
    steps = np.concatenate([[0], report.outlook.steps])
    low, middle, high = (np.concatenate([[0.0], band]) for band in report.outlook.bands)
    bottom, top = min(equity.min(), low.min()), max(equity.max(), high.max())
    pad = 0.04 * (top - bottom)
    plot = _Plot(0, n, bottom - pad, top + pad)
    band = plot.path(steps, high) + "L" + plot.path(steps[::-1], low[::-1])[1:] + "Z"
    svg = (f'<svg id="equity" viewBox="0 0 {_W} {_H}" role="img" aria-label="Running total of the trades, '
           'with the range of outcomes if they were drawn again">'
           + _axes(plot, _ticks(0, n, 4), _ticks(bottom - pad, top + pad), "Trade number")
           + f'<path class="band" d="{band}"/><path class="line" d="{plot.path(keep, equity)}"/>'
           '<line id="cross" class="cross" visibility="hidden"/>'
           '<circle id="dot" class="dot" r="4.5" visibility="hidden"/>'
           f'<rect id="hit" x="{_LEFT}" y="{_TOP}" width="{_W - _LEFT - _RIGHT}" height="{_H - _TOP - _BOTTOM}" '
           'fill="transparent"/></svg>')
    data = {
        "n": keep.tolist(),
        "equity": np.round(equity, 4).tolist(),
        "low": np.round(np.interp(keep, steps, low), 4).tolist(),
        "high": np.round(np.interp(keep, steps, high), 4).tolist(),
        "px": [round(plot.x(v), 1) for v in keep], "py": [round(plot.y(v), 1) for v in equity],
        "top": _TOP, "bottom": _H - _BOTTOM,
    }
    rows = [(f"{s:,}", show(float(np.concatenate([[0.0], np.cumsum(report.results)])[s])),
             show(float(a)), show(float(b)), show(float(c)))
            for s, a, b, c in list(zip(steps, low, middle, high))[:: max(1, len(steps) // 12)]]
    return svg, data, rows


def _drawdowns(report):
    values = report.outlook.drawdowns
    observed = report.numbers["Worst drawdown so far"]
    limit = report.numbers["Drawdown to plan for (1 in 20)"]
    end = max(float(np.quantile(values, 0.995)), observed, limit) * 1.04
    counts, edges = np.histogram(np.minimum(values, end), bins=28, range=(0, end))
    share = counts / counts.sum()
    plot = _Plot(0, end, 0, share.max() * 1.3 * 100)
    bars, base = [], plot.y(0)
    for value, a, b in zip(share * 100, edges, edges[1:]):
        if value <= 0:
            continue
        x, width, y = plot.x(a) + 1, plot.x(b) - plot.x(a) - 2, plot.y(value)
        r = min(4, width / 2, base - y)
        bars.append(f'<path class="bar" d="M{x:.1f},{base:.1f}V{y + r:.1f}q0,{-r:.1f} {r:.1f},{-r:.1f}h{width - 2 * r:.1f}'
                    f'q{r:.1f},0 {r:.1f},{r:.1f}V{base:.1f}Z"><title>{show(a)} {"or more" if b >= end else "to " + show(b)}: {value:.1f}% of runs</title></path>')
    lines = []
    for value, text, row in ((observed, "Yours", 0), (limit, "1 in 20:", 1)):
        x, y = plot.x(value), _TOP + 12 + 22 * row
        flip = x > _W - 190
        lines.append(f'<line class="mark" x1="{x:.1f}" x2="{x:.1f}" y1="{y - 10}" y2="{base:.1f}"/>'
                     f'<text class="strong" x="{x + (-6 if flip else 6):.1f}" y="{y}" '
                     f'text-anchor="{"end" if flip else "start"}">{text} {show(value)}</text>')
    y_ticks = _ticks(0, share.max() * 100, 4)
    svg = (f'<svg viewBox="0 0 {_W} {_H}" role="img" aria-label="Spread of worst drawdowns across resampled runs">'
           + _axes(plot, _ticks(0, end, 4), y_ticks, "Worst drawdown") + "".join(bars) + "".join(lines) + "</svg>")
    rows = [(f"{q:.0%}", show(report.outlook.drawdown(q))) for q in (0.05, 0.25, 0.5, 0.75, 0.95, 0.99)]
    return svg, rows


def _table(head, rows):
    cells = "".join(f"<th>{html.escape(h)}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{cells}</tr></thead><tbody>{body}</tbody></table></div>'


_CSS = """
:root{--page:#f7f7f5;--card:#fff;--ink:#191919;--soft:#666;--grid:#e6e6e3;--series:#257de0;--good:#0aac23;--warn:#fbb315;--bad:#dc3c3d;color-scheme:light}
@media (prefers-color-scheme:dark){:root{--page:#111;--card:#191919;--ink:#efefef;--soft:#9c9c9c;--grid:#303030;--series:#338ced;color-scheme:dark}}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:16px/1.5 system-ui,sans-serif}
main{max-width:800px;margin:0 auto;padding:32px 16px 48px}h1{font-size:18px;font-weight:600;color:var(--soft);margin:0 0 4px;overflow-wrap:anywhere}
.verdict{font-size:36px;line-height:1.15;font-weight:700;margin:0 0 8px;letter-spacing:-.02em}.summary{margin:0 0 28px;max-width:60ch}
section{background:var(--card);border-radius:12px;padding:20px;margin:0 0 16px}h2{font-size:17px;margin:0 0 4px}.note{color:var(--soft);font-size:14px;margin:0 0 12px;max-width:70ch}
ul{list-style:none;margin:0;padding:0}li{display:grid;grid-template-columns:24px 1fr;gap:12px;padding:12px 0;border-top:1px solid var(--grid)}li:first-child{border:0;padding-top:0}li:last-child{padding-bottom:0}
li b{display:block}li span{color:var(--soft);font-size:15px}.icon{width:24px;height:24px}.key{display:flex;gap:20px;font-size:13px;color:var(--soft);margin:0 0 4px;flex-wrap:wrap}
.key i{display:inline-block;width:16px;height:2px;background:var(--series);vertical-align:middle;margin-right:6px}.key i.b{height:10px;opacity:.2;border-radius:2px}
svg{display:block;width:100%;height:auto}svg text{font-size:10px;fill:var(--soft)}svg text.strong{paint-order:stroke;stroke:var(--card);stroke-width:4px;fill:var(--ink);font-weight:600}.icon *{stroke-linecap:round;stroke-linejoin:round}
.grid{stroke:var(--grid)}.band{fill:var(--series);opacity:.13}.line{fill:none;stroke:var(--series);stroke-width:2;stroke-linejoin:round}.bar{fill:var(--series)}.bar:hover{opacity:.75}
.mark{stroke:var(--soft);stroke-width:1.5;stroke-dasharray:6 4}.cross{stroke:var(--soft)}.dot{fill:var(--series);stroke:var(--card);stroke-width:2}
.chart{position:relative}#tip{position:absolute;top:8px;pointer-events:none;background:var(--card);border:1px solid var(--grid);border-radius:8px;padding:8px 10px;font-size:13px;line-height:1.45;white-space:nowrap;visibility:hidden}
details{margin-top:12px;font-size:14px}summary{cursor:pointer;color:var(--soft)}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;margin-top:8px}
th,td{text-align:right;padding:6px 8px;border-top:1px solid var(--grid)}th:first-child,td:first-child{text-align:left}th{color:var(--soft);font-weight:500;border:0}
dl{display:grid;grid-template-columns:1fr auto;margin:0;font-variant-numeric:tabular-nums}dt,dd{margin:0;padding:7px 0;border-top:1px solid var(--grid)}dt{color:var(--soft);padding-right:16px}dd{text-align:right;overflow-wrap:anywhere}dl>:nth-child(-n+2){border:0}
@media (max-width:560px){svg text{font-size:18px}section{padding:16px}}
footer{color:var(--soft);font-size:13px;margin-top:20px}
"""

_JS = """
const W=560,d=JSON.parse(document.getElementById('data').textContent),s=document.getElementById('equity'),c=document.getElementById('cross'),
o=document.getElementById('dot'),t=document.getElementById('tip'),f=v=>v.toLocaleString(undefined,{maximumFractionDigits:2});
function move(e){const r=s.getBoundingClientRect(),x=(e.clientX-r.left)/r.width*W;let i=0;d.px.forEach((p,k)=>{if(Math.abs(p-x)<Math.abs(d.px[i]-x))i=k});
c.setAttribute('x1',d.px[i]);c.setAttribute('x2',d.px[i]);c.setAttribute('y1',d.top);c.setAttribute('y2',d.bottom);o.setAttribute('cx',d.px[i]);o.setAttribute('cy',d.py[i]);
t.textContent='';[['After trade '+d.n[i].toLocaleString()],['Your total: '+f(d.equity[i])],['Range if drawn again: '+f(d.low[i])+' to '+f(d.high[i])]].forEach(l=>{const p=document.createElement('div');p.textContent=l[0];t.append(p)});
const px=d.px[i]/W*r.width;t.style.left=(px+t.offsetWidth+16>r.width?Math.max(0,px-t.offsetWidth-12):px+12)+'px';[c,o,t].forEach(n=>n.style.visibility='visible')}
s.addEventListener('pointermove',move);s.addEventListener('pointerdown',move);s.addEventListener('pointerleave',()=>[c,o,t].forEach(n=>n.style.visibility='hidden'));
"""

_ICONS = {
    PASS: ("Pass", "var(--good)", '<path d="M7 12.5l3.5 3.5L17 9" fill="none" stroke="#fff" stroke-width="2.2"/>'),
    "warn": ("Warning", "var(--warn)", '<path d="M12 7v6M12 16.8v.1" fill="none" stroke="#191919" stroke-width="2.4"/>'),
    FAIL: ("Fail", "var(--bad)", '<path d="M8.5 8.5l7 7M15.5 8.5l-7 7" fill="none" stroke="#fff" stroke-width="2.2"/>'),
}


def to_html(report: Report) -> str:
    """Render a report as one HTML page."""
    esc = html.escape
    checks = ""
    for check in report.checks:
        name, color, shape = _ICONS[check.status]
        checks += (f'<li><svg class="icon" viewBox="0 0 24 24" role="img" aria-label="{name}">'
                   f'<circle cx="12" cy="12" r="11" fill="{color}"/>{shape}</svg>'
                   f"<div><b>{esc(check.name)}</b><span>{esc(check.detail)}</span></div></li>")
    numbers = "".join(f"<dt>{esc(k)}</dt><dd>{esc(show(v))}</dd>" for k, v in report.numbers.items())
    charts = script = ""
    if report.results is not None:
        equity, data, equity_rows = _equity(report)
        drawdown, drawdown_rows = _drawdowns(report)
        charts = (
            '<section><h2>Running total</h2><p class="note">The shaded range covers 90% of the outcomes when the same '
            'trades are drawn again in random blocks. It takes the '
            'backtest at face value, so it does not correct for how many versions you tried.</p>'
            '<div class="key"><span><i></i>Your trades</span><span><i class="b"></i>90% of redraws</span></div>'
            f'<div class="chart">{equity}<div id="tip"></div></div><details><summary>Show as a table</summary>'
            + _table(("After trade", "Your total", "Low (5%)", "Middle", "High (95%)"), equity_rows) + "</details></section>"
            '<section><h2>Drawdown you should be ready for</h2><p class="note">The worst fall from a peak in each redraw. '
            'The backtest shows only one of these. Bar height is '
            'the share of redraws, in percent. One redraw in 20 is worse than the second marker.</p>'
            f'{drawdown}<details><summary>Show as a table</summary>'
            + _table(("Share of redraws at or below", "Worst drawdown"), drawdown_rows) + "</details></section>")
        payload = json.dumps(data).replace("<", "\\u003c")
        script = f'<script type="application/json" id="data">{payload}</script><script>{_JS}</script>'
    title = esc(report.title)
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{title}</title><style>{_CSS}</style></head><body><main><h1>{title}</h1>"
        f'<p class="verdict">{esc(report.verdict)}</p><p class="summary">{esc(report.summary)}</p>'
        f"<section><ul>{checks}</ul></section>{charts}<section><h2>The numbers</h2><dl>{numbers}</dl></section>"
        "<footer>Made with luck-or-edge. For education only, not financial advice. "
        "These tests cannot spot a backtest that used future data, unrealistic fills or missing costs.</footer>"
        f"</main>{script}</body></html>")
