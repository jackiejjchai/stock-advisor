"""Render the static dashboard (site/index.html) from the stored state."""
import json
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

from advisor.pipeline import HORIZON
from advisor.signals import SIGNALS

SMALL_WEIGHT = 0.05  # below this a signal moves confidence by about 1 point: not meaningful

SIGNAL_INFO = {
    "trend": ("Trend", "price is above its 50- and 200-day averages"),
    "momentum": ("Momentum", "price rose over the last 3–12 months"),
    "reversal": ("Pullback", "price fell over the last month (bounce candidate)"),
    "rel_strength": ("Beating the market", "6-month return is ahead of the index"),
    "low_vol": ("Calm price", "small daily price swings"),
    "drawdown": ("Near its high", "close to its 52-week high"),
    "rsi": ("Oversold", "recent selling looks overdone (RSI)"),
}


# ---------------------------------------------------------------- numbers

def scoreboard(preds: pd.DataFrame, live_since: str | None = None) -> dict:
    g = preds[preds["label"].notna()].copy()
    out = {"n_graded": int(len(g)), "hit_rate_invest": None, "hit_rate_all": None,
           "n_invest": 0, "invest_vs_spy": None, "recent_hit_rate_invest": None,
           "n_recent_invest": 0, "calibration": [], "cumulative": [], "skill": None,
           "top3_hit": None, "top3_typical": None, "n_live_graded": 0,
           "live_top3_hit": None}
    if g.empty:
        return out
    # Skill vs a coin flip: 1 - (model log-loss / log-loss of always saying 50%). 0 = no skill.
    pr = g["proba"].clip(1e-6, 1 - 1e-6)
    logloss = -(g["label"] * np.log(pr) + (1 - g["label"]) * np.log(1 - pr)).mean()
    out["skill"] = float(1 - logloss / np.log(2))
    inv = g[g["call"] == "Invest"]
    out["hit_rate_all"] = float(g["label"].mean())
    out["n_invest"] = int(len(inv))
    if len(inv):
        out["hit_rate_invest"] = float(inv["label"].mean())
        out["invest_vs_spy"] = float(inv["fwd_rel_return"].mean())
        dates = sorted(g["date"].unique())
        recent = inv[inv["date"] >= dates[max(0, len(dates) - 63)]]
        out["n_recent_invest"] = int(len(recent))
        out["recent_hit_rate_invest"] = float(recent["label"].mean()) if len(recent) else None

    edges = np.arange(0, 1.0001, 0.1)
    bucket = np.clip(np.digitize(g["proba"], edges) - 1, 0, 9)
    for b in sorted(set(bucket)):
        sel = g[bucket == b]
        out["calibration"].append({"bucket": f"{b * 10}–{b * 10 + 10}%", "n": int(len(sel)),
                                   "predicted": float(sel["proba"].mean()),
                                   "actual": float(sel["label"].mean())})

    # The model's 3 highest-ranked stocks each day, before any risk rule. This shows
    # whether its rankings carry any edge even on days it recommends nothing.
    top3 = (g.sort_values(["date", "proba"], ascending=[True, False], kind="stable")
            .groupby("date").head(3))
    out["top3_hit"] = float(top3["label"].mean())
    cohort = top3.groupby("date")["fwd_rel_return"].mean()  # one month's extra return per start day
    out["top3_typical"] = float(cohort.median())

    if live_since is not None:
        live = g[g["date"] > pd.Timestamp(live_since)]
        out["n_live_graded"] = int(len(live))
        lt = top3[top3["date"] > pd.Timestamp(live_since)]
        out["live_top3_hit"] = float(lt["label"].mean()) if len(lt) else None

    # Money split into HORIZON equal slices, each rebalanced into the top 3 once a month on a
    # different day, so the result does not hinge on which start day was picked.
    # Each slice compounds its months; the curve is the average slice, marked at month start.
    days = list(cohort.index)
    levels = np.ones(HORIZON)
    series = []
    for k, d in enumerate(days):
        levels[k % HORIZON] *= 1 + cohort[d]
        series.append({"date": pd.Timestamp(d).date().isoformat(), "value": float(levels.mean() - 1),
                       "picks": list(top3.loc[top3["date"] == d, "ticker"])})
    out["cumulative"] = series
    return out


# ---------------------------------------------------------------- svg helpers

def _pct(x, signed=False, digits=0):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return f"{x * 100:{'+' if signed else ''}.{digits}f}%"


def _sparkline(values: np.ndarray) -> str:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return ""
    w, h, pad = 120, 32, 4
    lo, hi = v.min(), v.max()
    span = hi - lo or 1
    xs = np.linspace(pad, w - pad, len(v))
    ys = h - pad - (v - lo) / span * (h - 2 * pad)
    d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    change = v[-1] / v[0] - 1
    return (f'<svg class="spark" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
            f'aria-label="6-month price, {_pct(change, True)}">'
            f'<path d="{d}" fill="none" stroke="var(--muted-line)" stroke-width="2" '
            f'stroke-linejoin="round" stroke-linecap="round"/>'
            f'<circle cx="{xs[-1]:.1f}" cy="{ys[-1]:.1f}" r="3" fill="var(--series-1)"/></svg>')


def _line_chart(points: list[tuple[str, float]], *, title: str, fmt: str, height=220,
                width=640, zero=True, extra_tip=None) -> str:
    """Single-series line chart with a crosshair tooltip (see SCRIPT)."""
    if len(points) < 2:
        return '<p class="empty">Not enough graded history yet.</p>'
    vals = np.array([p[1] for p in points], dtype=float)
    lo, hi = min(vals.min(), 0 if zero else vals.min()), max(vals.max(), 0 if zero else vals.max())
    span = hi - lo or 1
    lo, hi = lo - span * 0.08, hi + span * 0.08
    l, r, t, b = 52, 12, 12, 28
    pw, ph = width - l - r, height - t - b
    xs = l + np.linspace(0, pw, len(vals))
    y = lambda v: t + (hi - v) / (hi - lo) * ph  # noqa: E731
    d = "M" + " L".join(f"{x:.1f},{y(v):.1f}" for x, v in zip(xs, vals))
    ticks = np.linspace(lo, hi, 4)
    grid = "".join(
        f'<line x1="{l}" x2="{width - r}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="grid"/>'
        f'<text x="{l - 6}" y="{y(v) + 4:.1f}" class="tick" text-anchor="end">'
        f'{_fmt(v, fmt)}</text>' for v in ticks)
    if zero and lo < 0 < hi:
        grid += f'<line x1="{l}" x2="{width - r}" y1="{y(0):.1f}" y2="{y(0):.1f}" class="zero"/>'
    xl = "".join(f'<text x="{xs[i]:.1f}" y="{height - 8}" class="tick" text-anchor="{a}">'
                 f'{escape(points[i][0][:7])}</text>'
                 for i, a in ((0, "start"), (len(points) - 1, "end")))
    tips = [{"x": round(float(x), 1), "y": round(float(y(v)), 1),
             "t": f"{p[0]} · {_fmt(v, fmt)}" + (f" · {extra_tip[i]}" if extra_tip else "")}
            for i, (x, v, p) in enumerate(zip(xs, vals, points))]
    return (f'<div class="chart"><svg viewBox="0 0 {width} {height}" role="img" '
            f'aria-label="{escape(title)}" data-tips=\'{escape(json.dumps(tips))}\'>'
            f'{grid}{xl}<path d="{d}" fill="none" stroke="var(--series-1)" stroke-width="2" '
            f'stroke-linejoin="round"/>'
            f'<line class="xhair" y1="{t}" y2="{t + ph}" x1="0" x2="0"/>'
            f'<circle class="xdot" r="4" cx="0" cy="0"/>'
            f'<rect class="hit" x="{l}" y="{t}" width="{pw}" height="{ph}"/></svg>'
            f'<div class="tip" hidden></div></div>')


def _fmt(v, fmt):
    return {"pct": f"{v * 100:+.0f}%", "w": f"{v:+.2f}"}[fmt]


def _weight_bars(weights: dict) -> str:
    vals = np.array(list(weights.values()))
    m = max(np.abs(vals).max(), 0.25)  # fixed floor so tiny weights draw as tiny bars
    rows = []
    for s, w in sorted(weights.items(), key=lambda kv: -kv[1]):
        name, desc = SIGNAL_INFO[s]
        pct = abs(w) / m * 50
        side = "pos" if w >= 0 else "neg"
        style = f"left:50%;width:{pct:.1f}%" if w >= 0 else f"left:{50 - pct:.1f}%;width:{pct:.1f}%"
        verdict = ("too small to matter" if abs(w) < SMALL_WEIGHT
                   else "helps" if w > 0 else "hurts")
        rows.append(
            f'<div class="wrow" title="{escape(desc)}"><div class="wname">{escape(name)}'
            f'<span class="sub">{escape(desc)}</span></div>'
            f'<div class="wtrack"><div class="wmid"></div><div class="wbar {side}" '
            f'style="{style}"></div></div><div class="wval">{w:+.2f}<span class="sub">'
            f'{verdict}</span></div></div>')
    return "".join(rows)


# ---------------------------------------------------------------- page

def render(cfg: dict, prices: pd.DataFrame, state_dir: Path, out_path: Path) -> None:
    state_dir, out_path = Path(state_dir), Path(out_path)
    preds = pd.read_csv(state_dir / "predictions.csv", parse_dates=["date"])
    latest = json.loads((state_dir / "latest.json").read_text())
    model = json.loads((state_dir / "model.json").read_text())
    whist = pd.read_csv(state_dir / "weights_history.csv")
    weights = dict(zip(SIGNALS, model["weights"]))
    sb = scoreboard(preds, latest.get("live_since"))
    risk, capital = cfg["risk"], cfg["capital"]

    today = preds[preds["date"] == preds["date"].max()].sort_values("proba", ascending=False)
    picks = today[today["call"] == "Invest"]
    alloc = latest["allocation"]
    asof = latest["date"]

    # headline
    if len(picks):
        head = f'{len(picks)} pick{"s" if len(picks) > 1 else ""} today'
        sub = ("These stocks look most likely to beat the index over the next month. "
               "Most of your money still goes to the index fund.")
    else:
        head = "No picks today — keep 100% in the index"
        sub = ("No stock cleared the bar for your risk level. "
               "Holding the index fund is the sensible default.")

    # allocation
    idx_amt = alloc["index"]
    pick_amt = sum(alloc["picks"].values())
    idx_share = idx_amt / capital if capital else 1
    seg = (f'<div class="segbar" role="img" aria-label="Index fund {_pct(idx_share)}, '
           f'picks {_pct(1 - idx_share)}">'
           f'<div class="part p1" style="flex:{idx_share:.4f}">{_pct(idx_share)}</div>')
    if pick_amt > 0:
        seg += f'<div class="part p2" style="flex:{1 - idx_share:.4f}">{_pct(1 - idx_share)}</div>'
    seg += "</div>"
    alloc_rows = (f'<li><span class="key k1"></span>Index fund ({escape(cfg["benchmark"])})'
                  f'<b>${idx_amt:,.0f}</b></li>')
    if pick_amt > 0:
        alloc_rows += (f'<li><span class="key k2"></span>Your picks, split evenly'
                       f'<b>${pick_amt:,.0f}</b></li>')
        alloc_rows += "".join(f'<li class="indent">{escape(t)}<b>${a:,.0f}</b></li>'
                              for t, a in alloc["picks"].items())

    # stock table
    six_months = prices.loc[:pd.Timestamp(asof)].iloc[-126:]
    trs = []
    for _, r in today.iterrows():
        contrib = {s: weights[s] * r[s] for s in SIGNALS}
        top = sorted(contrib.items(), key=lambda kv: -abs(kv[1]))[:3]
        drivers = '<span class="why">no strong signal</span>' if max(
            abs(c) for _, c in top) < SMALL_WEIGHT else " ".join(
            f'<span class="drv {"up" if c > 0 else "down"}" title="{escape(SIGNAL_INFO[s][1])}">'
            f'{"▲" if c > 0 else "▼"} {escape(SIGNAL_INFO[s][0])}</span>' for s, c in top)
        badge = ('<span class="badge inv">✓ Invest</span>' if r["call"] == "Invest"
                 else '<span class="badge hold">– Hold off</span>')
        spark = _sparkline(six_months[r["ticker"]].to_numpy()) if r["ticker"] in six_months else ""
        trs.append(f'<tr><th scope="row">{escape(r["ticker"])}</th><td>{badge}</td>'
                   f'<td class="num">{r["proba"] * 100:.0f}%</td><td>{drivers}</td>'
                   f'<td class="why">{escape(str(r["reason"]))}</td><td>{spark}</td></tr>')

    # track record
    def tile(label, value, note):
        return (f'<div class="tile"><div class="tlabel">{label}</div>'
                f'<div class="tvalue">{value}</div><div class="tnote">{note}</div></div>')

    cum = sb["cumulative"]
    skill = sb["skill"]
    verdict = "–" if skill is None else "No" if skill <= 0 else "Barely" if skill < 0.01 else "Yes"
    tiles = "".join([
        tile("Better than a coin flip?", verdict,
             f'skill score {_pct(skill, True, 2)} (0% = coin flip)'),
        tile("Invest calls that beat the index", _pct(sb["hit_rate_invest"]),
             f'{sb["n_invest"]:,} graded calls · a random stock: {_pct(sb["hit_rate_all"])}'),
        tile("Model's top 3 each day beat the index", _pct(sb["top3_hit"]),
             f'typical month {_pct(sb["top3_typical"], True, 1)} vs the index, before risk rules'),
        tile("Top 3 vs index, all months so far", _pct(cum[-1]["value"], True) if cum else "–",
             "averaged over every possible rebalancing day"),
        tile("Live calls (not replay)", f'{sb["n_live_graded"]:,}',
             (f'graded so far · top 3 beat the index {_pct(sb["live_top3_hit"])}'
              if sb["n_live_graded"] else "graded so far — the first arrive a month after launch")),
    ])
    cum = cum[::5] + ([cum[-1]] if cum and len(cum) % 5 != 1 else [])
    cum_chart = _line_chart([(c["date"], c["value"]) for c in cum],
                            title="Cumulative extra return of the model's monthly top 3 vs the index",
                            fmt="pct", extra_tip=[", ".join(c["picks"]) for c in cum])
    cal_rows = "".join(
        f'<tr><td>{c["bucket"]}</td><td class="num">{c["n"]:,}</td>'
        f'<td class="num">{c["predicted"] * 100:.0f}%</td><td class="num">{c["actual"] * 100:.0f}%</td>'
        f'<td>{"too few to judge" if c["n"] < 30 else ("✓ honest" if abs(c["predicted"] - c["actual"]) <= 0.05 else "✗ off by " + f"{abs(c['predicted'] - c['actual']) * 100:.0f} pts")}</td></tr>'
        for c in sb["calibration"])

    # weights over time: small multiples
    multiples = ""
    if len(whist) >= 2:
        step = max(1, len(whist) // 150)
        wh = whist.iloc[::step]
        for s in SIGNALS:
            multiples += (f'<div class="mult"><h4>{escape(SIGNAL_INFO[s][0])}</h4>'
                          + _line_chart(list(zip(wh["date"].astype(str), wh[s])),
                                        title=f"{SIGNAL_INFO[s][0]} weight over time",
                                        fmt="w", height=120, width=300) + "</div>")

    html = PAGE.format(
        asof=escape(asof), head=escape(head), sub=escape(sub), seg=seg, alloc_rows=alloc_rows,
        capital=f"${capital:,.0f}", risk=escape(risk["level"]),
        threshold=f"{risk['threshold']:.0%}", max_picks=risk["max_picks"],
        index_share=f"{risk['index_share']:.0%}",
        vol_note=" and leaves out the most volatile third of stocks" if risk["vol_filter"] else "",
        rows="".join(trs), tiles=tiles, cum_chart=cum_chart, cal_rows=cal_rows,
        weights=_weight_bars(weights), multiples=multiples, n_graded=f"{sb['n_graded']:,}",
        benchmark=escape(cfg["benchmark"]), css=CSS, script=SCRIPT)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")


CSS = """
:root{color-scheme:light;--surface:#fff;--surface-2:#f6f6f4;--text:#191919;--text-2:#666;
--border:#e4e4e0;--grid:#ececec;--series-1:#257de0;--series-2:#f47230;--muted-line:#9c9c9c;
--good-text:#006c10;--good-bg:#e5f5e8;--neg:#ec4647;--pos:#257de0;--track:#efefef}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--surface:#191919;--surface-2:#222;
--text:#efefef;--text-2:#9c9c9c;--border:#333;--grid:#2a2a2a;--series-1:#338ced;--series-2:#e76624;
--muted-line:#666;--good-text:#4fd065;--good-bg:#173a1d;--neg:#eb6263;--pos:#338ced;--track:#383838}}
*{box-sizing:border-box}body{margin:0;font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;
background:var(--surface-2);color:var(--text)}main{max-width:1000px;margin:0 auto;padding:24px 16px 64px}
section{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:20px;margin:16px 0}
h1{font-size:13px;font-weight:600;color:var(--text-2);margin:0;text-transform:uppercase;letter-spacing:.04em}
.hero{font-size:44px;font-weight:650;line-height:1.1;margin:8px 0}h2{font-size:18px;margin:0 0 4px}
h4{font-size:13px;margin:0;color:var(--text-2);font-weight:600}
.sub,.lead,.tnote,.tick,.why,.empty{color:var(--text-2)}.lead{margin:0 0 16px}.sub{display:block;font-size:12px}
.segbar{display:flex;gap:2px;height:28px;margin:16px 0 8px}.part{border-radius:4px;color:#fff;
font-size:13px;font-weight:600;padding:4px 8px;white-space:nowrap;overflow:hidden}
.p1{background:var(--series-1)}.p2{background:var(--series-2);color:#191919}
.alloc{list-style:none;padding:0;margin:0}.alloc li{display:flex;align-items:center;gap:8px;padding:4px 0}
.alloc b{margin-left:auto;font-variant-numeric:tabular-nums}.alloc .indent{padding-left:22px;color:var(--text-2)}
.key{width:12px;height:12px;border-radius:3px}.k1{background:var(--series-1)}.k2{background:var(--series-2)}
.tablewrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px}
th,td{text-align:left;padding:8px;border-bottom:1px solid var(--border);vertical-align:middle}
thead th{font-size:12px;color:var(--text-2);font-weight:600}.num{text-align:right;font-variant-numeric:tabular-nums}
.badge{font-size:12px;font-weight:600;padding:2px 8px;border-radius:99px;white-space:nowrap}
.inv{background:var(--good-bg);color:var(--good-text)}.hold{background:var(--track);color:var(--text-2)}
.drv{font-size:12px;white-space:nowrap;margin-right:8px}.why{font-size:12px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:12px 0 20px}
.tile{border:1px solid var(--border);border-radius:10px;padding:12px}.tlabel{font-size:13px;color:var(--text-2)}
.tvalue{font-size:28px;font-weight:600}.tnote{font-size:12px}
.chart{position:relative}.chart svg{width:100%;height:auto;display:block;overflow:visible}
.grid{stroke:var(--grid)}.zero{stroke:var(--muted-line);stroke-dasharray:3 3}.tick{font-size:11px;fill:var(--text-2)}
.xhair{stroke:var(--muted-line);visibility:hidden}.xdot{fill:var(--series-1);stroke:var(--surface);stroke-width:2;visibility:hidden}
.hit{fill:transparent}.tip{position:absolute;top:0;pointer-events:none;background:var(--text);color:var(--surface);
font-size:12px;padding:4px 8px;border-radius:6px;white-space:nowrap;transform:translateX(-50%)}
.wrow{display:grid;grid-template-columns:minmax(140px,220px) 1fr 90px;gap:12px;align-items:center;padding:6px 0}
.wtrack{position:relative;height:12px}.wmid{position:absolute;left:50%;top:-4px;bottom:-4px;width:1px;background:var(--muted-line)}
.wbar{position:absolute;top:0;height:12px}.wbar.pos{background:var(--pos);border-radius:0 4px 4px 0}
.wbar.neg{background:var(--neg);border-radius:4px 0 0 4px}.wval{font-variant-numeric:tabular-nums;font-weight:600}
.mults{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:16px;margin-top:16px}
details{margin-top:12px}summary{cursor:pointer;color:var(--text-2)}footer{font-size:13px;color:var(--text-2)}
"""

SCRIPT = """
document.querySelectorAll('.chart').forEach(function(c){
  var svg=c.querySelector('svg'); if(!svg) return;
  var tips=JSON.parse(svg.dataset.tips), tip=c.querySelector('.tip'),
      xh=svg.querySelector('.xhair'), dot=svg.querySelector('.xdot'), vb=svg.viewBox.baseVal;
  function show(e){
    var r=svg.getBoundingClientRect(), x=(e.clientX-r.left)/r.width*vb.width, best=tips[0];
    tips.forEach(function(p){ if(Math.abs(p.x-x)<Math.abs(best.x-x)) best=p; });
    xh.setAttribute('x1',best.x); xh.setAttribute('x2',best.x); xh.style.visibility='visible';
    dot.setAttribute('cx',best.x); dot.setAttribute('cy',best.y); dot.style.visibility='visible';
    tip.textContent=best.t; tip.hidden=false; tip.style.left=(best.x/vb.width*r.width)+'px';
    tip.style.top=Math.max(0,best.y/vb.height*r.height-36)+'px';
  }
  function hide(){ xh.style.visibility='hidden'; dot.style.visibility='hidden'; tip.hidden=true; }
  svg.addEventListener('pointermove',show); svg.addEventListener('pointerleave',hide);
});
"""

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Stock advisor — {asof}</title><style>{css}</style></head>
<body><main>
<section>
  <h1>Updated after market close · {asof}</h1>
  <div class="hero">{head}</div>
  <p class="lead">{sub}</p>
  <h2>How to split {capital}</h2>
  {seg}
  <ul class="alloc">{alloc_rows}</ul>
  <p class="sub">Risk level <b>{risk}</b>: a stock needs at least {threshold} confidence, at most
  {max_picks} picks, {index_share} always stays in the index fund{vol_note}.
  Change it in <code>config.yaml</code>.</p>
</section>

<section>
  <h2>Every stock, today</h2>
  <p class="lead">Confidence = the model's estimated chance the stock beats the index ({benchmark})
  over the next month (20 trading days). Top reasons are the three signals that moved it most:
  ▲ pushed it toward Invest, ▼ pushed it away.</p>
  <div class="tablewrap"><table>
    <thead><tr><th>Stock</th><th>Call</th><th class="num">Confidence</th><th>Top reasons</th>
    <th>Why this call</th><th>Last 6 months</th></tr></thead>
    <tbody>{rows}</tbody></table></div>
</section>

<section>
  <h2>Track record</h2>
  <p class="lead">Every call is checked one month later against what really happened.
  These numbers come from {n_graded} graded calls, including a replay of the past 3 years
  where the model only saw data available on each day. Caution: the replay uses today's 30
  large companies, which we already know did well, so replay numbers look better than real life
  would have. Trust the live numbers more as they build up.</p>
  <div class="tiles">{tiles}</div>
  <h4>If you had bought the model's top 3 each month (ignoring your risk rules): extra return
  versus just holding the index</h4>
  {cum_chart}
  <details><summary>Is the confidence honest? (calibration)</summary>
  <p class="sub">If the model says 60%, about 60% of those calls should come true.</p>
  <div class="tablewrap"><table><thead><tr><th>Model said</th><th class="num">Calls</th>
  <th class="num">Average said</th><th class="num">Actually beat index</th><th>Verdict</th></tr></thead>
  <tbody>{cal_rows}</tbody></table></div></details>
</section>

<section>
  <h2>What the model has learned</h2>
  <p class="lead">Each signal's weight is how much the model currently trusts it. Positive = when the
  signal is strong, the stock tended to beat the index. It is adjusted every day as calls are graded.</p>
  {weights}
  <details><summary>How the weights changed over time</summary>
  <div class="mults">{multiples}</div></details>
</section>

<footer><p><b>This is not financial advice.</b> It is an experiment that grades itself in public.
Past results don't guarantee future ones; short-term stock moves are mostly noise, so expect modest
confidence. Never invest money you may need soon.</p></footer>
</main><script>{script}</script></body></html>
"""
