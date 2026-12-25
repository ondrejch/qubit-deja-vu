#!/usr/bin/env python3
"""Generate notes/cloud_run_results.html, the shareable summary of the October 2026 runs
and the 19 November 2026 ibm_fez eigenstate runs (with the 20 November reanalysis and the 25 December corrections), from the run reports in data/cloudrun/ (numbers are read, not retyped).

  python scripts/make_cloud_results_page.py
"""
import json
import math
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(REPO, "data", "cloudrun") + os.sep
main = json.load(open(ROOT + "2026-10-15_main/report.json"))
fol = json.load(open(ROOT + "2026-10-15_followup/report.json"))
jobs = {name: json.load(open(ROOT + f"2026-10-15_{name}/job.json")) for name in ("pilot", "main", "followup")}
layout = fol["layout"]


def fmt(x, digits=1):
    """1.23e-3 style with a real minus and superscript exponent, for HTML."""
    if x == 0:
        return "0"
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10 ** e
    sign = "−" if m < 0 else ""
    exp = str(e).replace("-", "\u2212")
    return f"{sign}{abs(m):.{digits}f}\u00d710<sup>{exp}</sup>"


def num(x, d=4):
    s = f"{x:+.{d}f}"
    return s.replace("-", "−")


qlim = {g: main["conditions"][l]["pooled"]["Q_fix_upper_5sigma"] for g, l in (("1.44", "A0"), ("5.44", "A1"), ("41.4", "A2"))}
b0 = main["conditions"]["B0"]["pooled"]
wq2 = b0["order2"]["w_Q"][0] + 5 * b0["order2"]["w_Q"][1]
wd4 = b0["order4"]["w_D"][0] + 5 * b0["order4"]["w_D"][1]
t0 = fol["conditions"]["T0"]["per_qubit"]
s2 = [(pq["D_fix_clean"][0], pq["D_fix_clean"][1]) for pq in t0]
lim21 = s2[0][0] + 5 * s2[0][1]
lim89 = s2[5][0] + 5 * s2[5][1]
cross_all = [pq["all"]["cross_block"] for pq in t0]
cross_clean = [pq["clean"]["cross_block"] for pq in t0]
charged_main = sum(j["metrics"]["usage"]["qpu_charge_time_seconds"] for j in jobs["main"]["jobs"])
charged_fol = sum(j["metrics"]["usage"]["qpu_charge_time_seconds"] for j in jobs["followup"]["jobs"])
# 19 November 2026 eigenstate run (E0) on ibm_fez, notes/CLOUD_RUN_RESULTS.md Section 10.
eig = json.load(open(ROOT + "2026-11-19_eig/report.json"))
eig_job = json.load(open(ROOT + "2026-11-19_eig/job.json"))
eig_layout = eig["layout"]
eig_null = eig["conditions"]["E0"]["per_qubit_null"]
eig_dev = [(n["reading"]["clean"]["contrast"]["deviation"], n["reading"]["clean"]["contrast"]["se"],
            n["reading"]["clean_next"]["contrast"]["z"], n["reading"]["contrast_reading"]) for n in eig_null]
eig_blag = [pq["clean"]["B_lag1"] for pq in eig["conditions"]["E0"]["per_qubit"]]
EIG_CONTROLS = (124, 144, 6)
# 20 November 2026 reanalysis of E0 and E0R (notes/CLOUD_RUN_RESULTS.md Section 13): memoryless-instrument fit.
inst = {run: json.load(open(ROOT + f"2026-11-19_{run}/instrument_reading.json"))["qubits"] for run in ("eig", "eigrepeat")}
derv = {run: json.load(open(ROOT + f"2026-11-19_{run}/instrument_derived.json"))["qubits"] for run in ("eig", "eigrepeat")}
rep_r = json.load(open(ROOT + "2026-11-19_eigrepeat/report.json"))
blag = {"eig": eig_blag, "eigrepeat": [pq["clean"]["B_lag1"] for pq in rep_r["conditions"]["E0"]["per_qubit"]]}
pn = {run: {q: inst[run][str(q)]["prev_next"] for q in eig_layout} for run in inst}
m_max = max(abs(pn[r][q][k]["value"]) for r in pn for q in eig_layout for k in ("m0", "m1"))
ul_max = max(v["prev_next"]["upper_limit_3sigma"][k] for r in derv for v in derv[r].values() for k in ("m0", "m1"))
off = [pn[r][q]["first_readout_offset_e1"]["in_chain_minus_AS"] for r in pn for q in eig_layout]
assert m_max < 3e-4 and ul_max < 5.5e-4, (m_max, ul_max)   # the statistical limits the page states
# 25 December 2026 corrections (notes/CLOUD_RUN_RESULTS.md Section 14): step error, limits with systematics, repetition code.
step = json.load(open(os.path.join(REPO, "analysis", "cloud_run_step_angle.json")))
syst = json.load(open(os.path.join(REPO, "analysis", "cloud_run_eig_systematics.json")))
qec = json.load(open(os.path.join(REPO, "analysis", "qec_memory_impact.json")))
slope = step["B0_harmonics"]["cos2_against_minus_half_D"]["slope"]
lim_sys = {k: 1e-5 * max(v["limits"][k]["final"] for run in syst["systematics"]["runs"].values() for v in run.values()) for k in ("m0", "m1")}
leak7 = qec["cases"]["table"]["leakage episodes"]["7"]["ratio_to_scaled"][0]
assert 1.35e-3 < lim_sys["m0"] < 1.45e-3 and 8.5e-4 < lim_sys["m1"] < 9.5e-4 and 7.35 < leak7 < 7.45, (lim_sys, leak7)
repl_job = json.load(open(ROOT + "2026-11-19_eigrepeat/job.json"))
repl_charged = sum(j["metrics"]["usage"]["qpu_charge_time_seconds"] for j in repl_job["jobs"])

# ------------------------------------------------------------------ charts
def bar_chart_memory():
    W, H, L, R, T, B = 640, 300, 64, 16, 16, 44
    lo, hi = -0.011, 0.009
    def y(v):
        return T + (hi - v) / (hi - lo) * (H - T - B)
    n = len(layout)
    slot = (W - L - R) / n
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-labelledby="fig1t">',
           '<title id="fig1t">Clean neighbor covariance per qubit at a 1.44 microsecond spacing</title>']
    for t in (-0.010, -0.005, 0.0, 0.005):
        yy = y(t)
        out.append(f'<line class="{"axis" if t == 0 else "grid"}" x1="{L}" x2="{W - R}" y1="{yy:.1f}" y2="{yy:.1f}"/>')
        out.append(f'<text class="tick" x="{L - 8}" y="{yy + 4:.1f}" text-anchor="end">{num(t, 3)}</text>')
    for i, (v, se) in enumerate(s2):
        cx = L + slot * (i + 0.5)
        flagged = abs(v) > 5 * se
        top, bot = y(max(v, 0)), y(min(v, 0))
        out.append(f'<rect class="{"bar-flag" if flagged else "bar-ok"}" x="{cx - slot * 0.28:.1f}" y="{top:.1f}" '
                   f'width="{slot * 0.56:.1f}" height="{max(bot - top, 1):.1f}"/>')
        y1, y2 = y(v + 5 * se), y(v - 5 * se)
        out.append(f'<line class="whisker" x1="{cx:.1f}" x2="{cx:.1f}" y1="{y1:.1f}" y2="{y2:.1f}"/>')
        for yy in (y1, y2):
            out.append(f'<line class="whisker" x1="{cx - 6:.1f}" x2="{cx + 6:.1f}" y1="{yy:.1f}" y2="{yy:.1f}"/>')
        label_y = y(v + 5 * se) - 6 if v >= 0 else y(v - 5 * se) + 14
        out.append(f'<text class="val" x="{cx:.1f}" y="{label_y:.1f}" text-anchor="middle">{num(v, 4)}</text>')
        out.append(f'<text class="cat" x="{cx:.1f}" y="{H - B + 20:.1f}" text-anchor="middle">{layout[i]}</text>')
    out.append(f'<text class="axis-title" x="{(L + W - R) / 2:.0f}" y="{H - 6}" text-anchor="middle">physical qubit</text>')
    out.append("</svg>")
    return "\n".join(out)


def bar_chart_cross():
    W, H, L, R, T, B = 640, 280, 64, 16, 16, 44
    lo, hi = -0.001, 0.007
    def y(v):
        return T + (hi - v) / (hi - lo) * (H - T - B)
    n = len(layout)
    slot = (W - L - R) / n
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-labelledby="fig2t">',
           '<title id="fig2t">Shot-wide covariance before and after removing leak-tagged blocks</title>']
    for t in (0.0, 0.002, 0.004, 0.006):
        yy = y(t)
        out.append(f'<line class="{"axis" if t == 0 else "grid"}" x1="{L}" x2="{W - R}" y1="{yy:.1f}" y2="{yy:.1f}"/>')
        out.append(f'<text class="tick" x="{L - 8}" y="{yy + 4:.1f}" text-anchor="end">{num(t, 3) if t else "0"}</text>')
    for i in range(n):
        cx = L + slot * (i + 0.5)
        for j, (series, cls) in enumerate(((cross_all, "bar-raw"), (cross_clean, "bar-ok"))):
            v, se = series[i]
            x0 = cx - slot * 0.32 + j * slot * 0.32
            top, bot = y(max(v, 0)), y(min(v, 0))
            out.append(f'<rect class="{cls}" x="{x0:.1f}" y="{top:.1f}" width="{slot * 0.3:.1f}" height="{max(bot - top, 1):.1f}"/>')
            mid = x0 + slot * 0.15
            out.append(f'<line class="whisker" x1="{mid:.1f}" x2="{mid:.1f}" y1="{y(v + se):.1f}" y2="{y(v - se):.1f}"/>')
        out.append(f'<text class="cat" x="{cx:.1f}" y="{H - B + 20:.1f}" text-anchor="middle">{layout[i]}</text>')
    out.append(f'<text class="axis-title" x="{(L + W - R) / 2:.0f}" y="{H - 6}" text-anchor="middle">physical qubit</text>')
    out.append("</svg>")
    return "\n".join(out)


def bar_chart_eig():
    """Per qubit (E0): 2D, the eigenstate repeat bias a repeating readout would give, against the measured m0 - m1."""
    W, H, L, R, T, B = 640, 300, 64, 16, 16, 44
    lo, hi = -0.004, 0.013
    def y(v):
        return T + (hi - v) / (hi - lo) * (H - T - B)
    n = len(eig_layout)
    slot = (W - L - R) / n
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-labelledby="fig3t">',
           '<title id="fig3t">Equator covariance against eigenstate repeat bias per qubit, ibm_fez, 19 November 2026</title>']
    for t in (-0.003, 0.0, 0.003, 0.006, 0.009, 0.012):
        yy = y(t)
        out.append(f'<line class="{"axis" if t == 0 else "grid"}" x1="{L}" x2="{W - R}" y1="{yy:.1f}" y2="{yy:.1f}"/>')
        out.append(f'<text class="tick" x="{L - 8}" y="{yy + 4:.1f}" text-anchor="end">{num(t, 3) if t else "0"}</text>')
    for i, q in enumerate(eig_layout):
        cx = L + slot * (i + 0.5)
        d2 = 2 * eig_blag[i][0]
        r = pn["eig"][q]
        mb = r["m0"]["value"] - r["m1"]["value"]
        mse = (r["m0"]["se"] ** 2 + r["m1"]["se"] ** 2) ** 0.5
        for v, cls, dx in ((d2, "bar-raw", -0.16), (mb, "bar-ok", 0.16)):
            top, bot = y(max(v, 0)), y(min(v, 0))
            out.append(f'<rect class="{cls}" x="{cx + slot * dx - slot * 0.14:.1f}" y="{top:.1f}" '
                       f'width="{slot * 0.28:.1f}" height="{max(bot - top, 1):.1f}"/>')
        x2 = cx + slot * 0.16
        y1, y2 = y(mb + 3 * mse), y(mb - 3 * mse)
        out.append(f'<line class="whisker" x1="{x2:.1f}" x2="{x2:.1f}" y1="{y1:.1f}" y2="{y2:.1f}"/>')
        tag = "*" if q in EIG_CONTROLS else ""
        out.append(f'<text class="cat" x="{cx:.1f}" y="{H - B + 20:.1f}" text-anchor="middle">{q}{tag}</text>')
    out.append(f'<text class="axis-title" x="{(L + W - R) / 2:.0f}" y="{H - 6}" text-anchor="middle">physical qubit (* October control)</text>')
    out.append("</svg>")
    return "\n".join(out)


def rnd(v, scale, d, sign=True):
    """Round half away from zero from the saved decimal value, as in the paper's tables; signed, '0' unsigned."""
    from decimal import Decimal, ROUND_HALF_UP
    x = (Decimal(str(v)) * Decimal(str(scale))).quantize(Decimal(1).scaleb(-d), ROUND_HALF_UP)
    if x == 0:
        return f"{abs(x)}"
    return (f"+{x}" if x > 0 else f"−{abs(x)}") if sign else f"{abs(x)}"


def pm(r, k, scale=10000, d=1):
    # the value from the unrounded fit parameter, so that it is rounded once
    return f"{rnd(r['params'][k], scale, d)} ± {rnd(r[k]['se'], scale, d, sign=False)}"


rows_eig = "\n".join(
    f"<tr><td>{q}{'*' if q in EIG_CONTROLS else ''}</td><td>{lab}</td><td>{rnd(blag[run][i][0], 1, 4)}</td>"
    f"<td>{pm(pn[run][q], 'm1')}</td><td>{pm(pn[run][q], 'm0')}</td>"
    f"<td>{rnd(pn[run][q]['first_readout_offset_e1']['in_chain_minus_AS'], 100, 2)}</td></tr>"
    for i, q in enumerate(eig_layout) for run, lab in (("eig", "E0"), ("eigrepeat", "E0R")))
eig_charged = sum(j["metrics"]["usage"]["qpu_charge_time_seconds"] for j in eig_job["jobs"])

rows_s2 = "\n".join(
    f"<tr><td>{layout[i]}</td><td>{num(v, 4)} ± {se:.4f}</td><td>"
    + ("pulse-step error" if abs(v) > 5 * se
       # a limit assumes no negative conventional covariance, which such a qubit contradicts
       else f"no limit: negative at {abs(v) / se:.1f}σ" if v < -3 * se
       else f"w<sub>D</sub> &lt; {fmt(v + 5 * se)}")
    + "</td></tr>"
    for i, (v, se) in enumerate(s2))

html = f"""<title>IBM Readout Memory Tests</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,500;6..72,600&family=Public+Sans:wght@400;600&family=JetBrains+Mono:wght@400;500&display=swap">
<style>
/* Layout: one reading column; three result cards, two to-scale figures, compact tables. */
:root {{
  --bg: #f4f6f7; --surface: #ffffff; --ink: #18232c; --muted: #55636e; --rule: #d6dde2;
  --accent: #0b6772; --flag: #a65d00; --raw: #9aa8b2;
  --display: "Newsreader", Georgia, "Times New Roman", serif;
  --body: "Public Sans", system-ui, -apple-system, "Segoe UI", sans-serif;
  --mono: "JetBrains Mono", ui-monospace, "SFMono-Regular", Menlo, monospace;
}}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{
  --bg: #11171c; --surface: #172028; --ink: #e3e9ed; --muted: #9aa9b4; --rule: #2c3944;
  --accent: #4cc0c9; --flag: #e7a14a; --raw: #5d6d79; color-scheme: dark; }} }}
:root[data-theme="dark"] {{
  --bg: #11171c; --surface: #172028; --ink: #e3e9ed; --muted: #9aa9b4; --rule: #2c3944;
  --accent: #4cc0c9; --flag: #e7a14a; --raw: #5d6d79; color-scheme: dark; }}
body {{ background: var(--bg); color: var(--ink); font: 16px/1.6 var(--body); padding: 40px 16px 64px; }}
main {{ max-width: 46rem; margin: 0 auto; display: grid; gap: 2.2rem; }}
header {{ display: grid; gap: .6rem; }}
.eyebrow {{ font: 500 .75rem/1.2 var(--mono); letter-spacing: .08em; text-transform: uppercase; color: var(--accent); }}
h1 {{ font: 600 clamp(2rem, 5vw, 2.8rem)/1.1 var(--display); margin: 0; text-wrap: balance; }}
h2 {{ font: 600 1.45rem/1.25 var(--display); margin: 0 0 .5rem; text-wrap: balance; }}
p {{ margin: 0; max-width: 65ch; }}
.lede {{ color: var(--muted); font-size: 1.05rem; }}
section {{ display: grid; gap: .8rem; min-width: 0; }}
.cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(13rem, 1fr)); gap: 1rem; }}
.card {{ background: var(--surface); border: 1px solid var(--rule); border-radius: 6px; padding: 1rem 1.1rem; display: grid; gap: .4rem; align-content: start; min-width: 0; }}
.card .k {{ font: 500 .72rem/1.2 var(--mono); letter-spacing: .06em; text-transform: uppercase; color: var(--muted); }}
.card .v {{ font: 600 1.35rem/1.25 var(--display); }}
.card p {{ font-size: .92rem; color: var(--muted); }}
figure {{ margin: 0; background: var(--surface); border: 1px solid var(--rule); border-radius: 6px; padding: 1rem; display: grid; gap: .6rem; min-width: 0; }}
figure .scroll {{ overflow-x: auto; }}
svg {{ width: 100%; min-width: 30rem; height: auto; display: block; }}
figcaption {{ font-size: .88rem; color: var(--muted); max-width: 65ch; }}
.grid {{ stroke: var(--rule); stroke-width: 1; }}
.axis {{ stroke: var(--muted); stroke-width: 1.2; }}
.tick, .cat, .axis-title, .val {{ font-family: var(--mono); font-size: 11px; fill: var(--muted); }}
.cat {{ fill: var(--ink); font-size: 12px; }}
.val {{ fill: var(--ink); }}
.bar-ok {{ fill: var(--accent); }}
.bar-flag {{ fill: var(--flag); }}
.bar-raw {{ fill: var(--raw); }}
.whisker {{ stroke: var(--ink); stroke-width: 1.2; }}
.legend {{ display: flex; flex-wrap: wrap; gap: 1rem; font: .8rem var(--mono); color: var(--muted); }}
.sw {{ display: inline-block; width: .8rem; height: .8rem; border-radius: 2px; vertical-align: -1px; margin-right: .35rem; }}
.table-wrap {{ overflow-x: auto; }}
table {{ border-collapse: collapse; width: 100%; font-size: .92rem; font-variant-numeric: tabular-nums; }}
th, td {{ text-align: left; padding: .45rem .6rem; border-bottom: 1px solid var(--rule); }}
th {{ font: 500 .72rem/1.2 var(--mono); letter-spacing: .05em; text-transform: uppercase; color: var(--muted); }}
td:first-child {{ font-family: var(--mono); }}
ul {{ margin: 0; padding-left: 1.2rem; display: grid; gap: .4rem; max-width: 65ch; }}
code {{ font: .85em var(--mono); background: var(--bg); padding: .1em .3em; border-radius: 3px; overflow-wrap: anywhere; }}
.note {{ font-size: .88rem; color: var(--muted); border-top: 1px solid var(--rule); padding-top: 1rem; }}
</style>
<main>
<header>
  <div class="eyebrow">IBM Quantum cloud runs · October and November 2026</div>
  <h1>IBM Readout Memory Tests</h1>
  <p class="lede">Six qubits of IBM's ibm_kingston processor were read out thousands of times in a row to look for a hidden variable that persists between measurements, in two models built for this project. Neither model shows a signal. The runs uncovered two ordinary effects: leakage, which matters for error correction, and an error of the two pulses before each readout, which looks like readout memory when qubits are read in superposition. In November, two runs on ibm_fez read qubits at |0⟩ or |1⟩, as an error-correction syndrome qubit is read, and found no memory there.</p>
  <p class="note"><b>Corrected 25 December 2026.</b> Earlier versions of this page called the correlation of superposition readouts readout memory. A closer look at the same records shows that it follows the relative phase of the two pulses, in a way that readout memory cannot. The measured values stand; their interpretation, the eigenstate limits and the error-correction estimate have changed.</p>
</header>

<section aria-label="Main results">
  <div class="cards">
    <div class="card"><div class="k">Qubit-anchored model</div><div class="v">w<sub>1</sub>w<sub>2</sub> &lt; {fmt(qlim['1.44'])}</div>
      <p>Five-sigma limit at a 1.44 µs readout spacing; {fmt(qlim['5.44'])} at 5.44 µs and {fmt(qlim['41.4'])} at 41.4 µs. The shape fit agrees: w<sub>Q</sub> &lt; {fmt(wq2)}.</p></div>
    <div class="card"><div class="k">Detector-anchored model</div><div class="v">w<sub>D</sub> &lt; {fmt(wd4)}</div>
      <p>No cusp in the angle scan. With leaked blocks removed, qubits 21 and 89 give {fmt(lim21)} and {fmt(lim89)}, assuming ordinary effects never push the correlation negative.</p></div>
    <div class="card"><div class="k">What the hardware showed</div><div class="v">Leakage and a pulse error</div>
      <p>Leakage episodes lasting tens of microseconds, not entering during readouts alone, plus an error of the two-pulse step, of either sign, on superposition states. Eigenstate readouts show no memory.</p></div>
  </div>
</section>

<section>
  <h2>What was tested</h2>
  <p>Donadi and Hossenfelder's 2022 toy model picks each measurement outcome by comparing a hidden random number with the Born probability, but it says nothing about how that number changes between measurements. A draft theory note in this project adds two minimal completions: the hidden variable belongs either to the detector or to the qubit, and survives from one readout to the next with probability w. Both keep every single readout at its Born value, so the only signature is a correlation between successive outcomes.</p>
  <p>These completions are constructions made for this project, not proposals by Donadi or Hossenfelder. The runs bound these two models on this processor and readout. They do not test superdeterminism in general or Hossenfelder's 2025 collapse model.</p>
</section>

<section>
  <h2>How the runs worked</h2>
  <ul>
    <li>Each qubit ran a chain of 16 to 66 readouts per shot with no resets in between. Every setting was a frame phase on the same two π/2 pulses, so ordinary physics can only produce smooth, low-order dependence on the preparation angle.</li>
    <li>Random relabeling of each readout separates detector-carried effects from qubit-carried ones, and a scan of the preparation angle looks for the cusp that a threshold hidden variable produces.</li>
    <li>The design and the analysis code were committed before any data existed, for the main run and again for the follow-up. One part of the analysis changed after the data: in December 2026 the pooled angle fit was corrected to give each qubit its own background, which moved the w<sub>D</sub> limit from 5.6×10<sup>−3</sup> to 5.0×10<sup>−3</sup> and the w<sub>Q</sub> limit from 2.2×10<sup>−3</sup> to 1.9×10<sup>−3</sup>.</li>
    <li>QPU time charged: 12 s for the pilot, 2 s for a first main-run attempt that IBM rejected before running, {charged_main} s for the main run and {charged_fol} s for the leak-tagged follow-up. That is 580 s of the free plan's 600 s per 28 days.</li>
  </ul>
</section>

<section>
  <h2>Leakage explains the shot-wide correlation</h2>
  <p>In the main run, neighboring readouts were correlated on every qubit, and the correlation stayed nearly as strong two to eight readouts apart. A hidden variable that persists from readout to readout cannot produce that pattern. The follow-up placed two flip pulses after every four readouts: a qubit that has leaked out of its two levels reads "1" three times in a row instead of alternating, which tags the block.</p>
  <figure>
    <div class="legend"><span><span class="sw" style="background:var(--raw)"></span>all blocks</span><span><span class="sw" style="background:var(--accent)"></span>leak-tagged blocks removed</span></div>
    <div class="scroll">{bar_chart_cross()}</div>
    <figcaption><b>Figure 1.</b> Covariance between readouts in consecutive six-readout blocks, about 8.7 µs apart, per qubit, at a 1.44 µs readout spacing (follow-up condition T0, 173,600 shots per qubit). Grey: every block; teal: only blocks whose own check and the previous block's check alternate normally. Whiskers show ±1 standard error. Removing tagged blocks takes the covariance from 0.0011 to 0.0065 per qubit to a pooled {num(fol['conditions']['T0']['pooled']['cross_block_clean'][0], 4)} ± {fol['conditions']['T0']['pooled']['cross_block_clean'][1]:.4f}.</figcaption>
  </figure>
  <p>When the readout rate dropped by a factor of 3.8, the leaked fraction changed by factors of 0.59 to 1.28, between what leakage caused only by readouts (0.35 to 0.59) and leakage that only builds up with time (1.3 to 2.2) would give once the buildup within each shot is counted (exploratory). Some flags are false, from decay or a misread. With those removed, leak onsets rise with idle time on eight of the twelve qubits tested on the two processors in October, by factors of up to 3.4 (exploratory). Lifetimes from the tags are 9 to 124 µs; these are lower limits.</p>
</section>

<section>
  <h2>What remains: an error of the pulse step</h2>
  <figure>
    <div class="legend"><span><span class="sw" style="background:var(--accent)"></span>within five standard errors of zero</span><span><span class="sw" style="background:var(--flag)"></span>beyond five standard errors</span></div>
    <div class="scroll">{bar_chart_memory()}</div>
    <figcaption><b>Figure 2.</b> Covariance of neighboring readouts after leak-tagged blocks are removed, per qubit, at a 1.44 µs spacing (follow-up condition T0), with the pulse-amplitude term subtracted. Whiskers span ±5 standard errors. A persisting detector variable can only add a positive value. The negative values on qubits 154, 11 and 149 show that an ordinary effect of either sign is present on this device.</figcaption>
  </figure>
  <div class="table-wrap"><table>
    <thead><tr><th>Qubit</th><th>Clean neighbor covariance</th><th>Reading</th></tr></thead>
    <tbody>
{rows_s2}
    </tbody>
  </table></div>
  <p>The October angle scan traces this to the two pulses before each readout. If each pulse acts in one fixed way, the outcome can depend on the relative phase φ of the pulses only through cos φ and sin φ, whatever the readout remembers. The scan contains a cos 2φ term as well. Across the six qubits it follows −D/2 from the separate follow-up run with a slope of {slope[0]:.2f} ± {slope[1]:.2f}, as an error of the form D sin²φ requires. Such an error is largest for superpositions and vanishes for flips and repeats. This analysis was chosen after the data. Why the pulses err is not established: interference between closely spaced pulses is the leading candidate, and a scan of the gap between the two pulses would test it.</p>
  <p>On qubit 109 the value at a 41.4 µs spacing is {num(fol['conditions']['T2']['per_qubit'][4]['D_fix_clean'][0], 4)}, twice the short-spacing value. The main run does not confirm this rise. Because negative contributions occur on this device, the limits from single qubits rest on an assumption. The shape-fit limit in the second card does not.</p>
</section>

<section>
  <h2>19 November: eigenstate readouts show no memory</h2>
  <p>A syndrome qubit in error correction is read out at a definite state, |0⟩ or |1⟩, rather than on the equator as in October. On 19 November 2026 two runs on eight ibm_fez qubits (E0, {eig_charged} s of QPU time, and its repeat E0R, {repl_charged} s) added a repeat step and a flip step after each leak check: the three October fez qubits with positive equator covariance as controls, and five fresh qubits. The equator readouts and the eigenstate readouts of each qubit come from the same shots.</p>
  <p>The eigenstate readouts were analyzed on 20 November with a readout model that has no memory but allows decay during the readout, fitted to the outcome patterns of each block, with memory added as a free parameter. The model and its synthetic tests were committed before it was applied to the records. Memory on eigenstate readouts stays below 3 × 10<sup>−4</sup> on every qubit in both runs (statistical 3σ limits below 5.5 × 10<sup>−4</sup>). Including the spread among model variants, by a rule chosen after the data, the 3σ limits are {fmt(lim_sys['m0'])} for |0⟩ and {fmt(lim_sys['m1'])} for |1⟩. The equator covariance of the same shots repeats the October values on the controls. On ibm_fez a part of it, up to 41% on qubit 6, also appears in the flips and repeats and is not fully explained.</p>
  <figure>
    <div class="legend"><span><span class="sw" style="background:var(--raw)"></span>2D: what a readout repeating its report would give</span><span><span class="sw" style="background:var(--accent)"></span>measured eigenstate repeat bias m<sub>0</sub> − m<sub>1</sub></span></div>
    <div class="scroll">{bar_chart_eig()}</div>
    <figcaption><b>Figure 3.</b> Per qubit, ibm_fez, E0 (19 November 2026, 2572 sets × 400 shots, 1.39 µs record period). Grey: twice the clean equator covariance D of the balanced readouts, which is the eigenstate repeat bias a readout that tends to repeat its previous report would show. Teal: the measured eigenstate repeat bias from the instrument fit (blocks whose neighboring leak checks are normal), with whiskers at ±3 standard errors. The equator covariance has no counterpart in the eigenstate readouts.</figcaption>
  </figure>
  <div class="table-wrap"><table>
    <thead><tr><th>Qubit</th><th>Run</th><th>Equator D</th><th>m<sub>1</sub> (10<sup>−4</sup>)</th><th>m<sub>0</sub> (10<sup>−4</sup>)</th><th>In-chain minus first-readout e<sub>1</sub> (points)</th></tr></thead>
    <tbody>
{rows_eig}
    </tbody>
  </table></div>
  <p>Inside the chain, a freshly flipped |1⟩ is misread within {max(abs(v) for v in off) * 100:.2f} percentage points of the first-readout calibration of the same run, with either sign. On four of the eight qubits nearly every misread |1⟩ leaves the qubit in |0⟩, through decay during the readout or a failed flip.</p>
  <p class="note"><b>Withdrawn readings.</b> This page earlier reported eigenstate memory of 0.1 to 0.4 points on seven of eight qubits and a first-readout offset on every qubit, replicated in E0R. Those readings came from a null model that treated decay during the readout as a misread that leaves the qubit in |1⟩; on simulated chains without memory it reports the same signal. A null built from the separately measured first-readout calibration, which drifts by up to 0.9 points within hours, gave the pre-registered E0 reading, which did not repeat. Both are withdrawn (results note, Section 13).</p>
</section>

<section>
  <h2>Why it matters beyond the models</h2>
  <p>Leakage that lasts for many readout rounds is the kind of correlated measurement error that degrades surface-code memory in simulations by Kam and colleagues (Quantum Sci. Technol., 2025); in a repetition-code simulation, leakage at a reference rate raises the logical error rate at distance 7 by a factor of {leak7:.1f} over independent errors at the same misread rate (8.5 on earlier versions of this page, from a decoder error now corrected). A decoder that knows the leakage rates removes most of that penalty. The equator correlations come from the pulses and have no counterpart in eigenstate readouts, so a memory screen that uses superpositions measures the pulses as well as the readout. Seeing either took about 10<sup>7</sup> readout pairs per qubit, well within a free cloud allowance.</p>
</section>

<p class="note">Archived on Zenodo, <a href="https://doi.org/10.5281/zenodo.24379286">doi:10.5281/zenodo.24379286</a>. Records, run reports and code are in the project repository: run data under <code>data/cloudrun/</code>, the design notes <code>notes/CLOUD_RUN_DESIGN.md</code> and <code>notes/CLOUD_RUN_FOLLOWUP_DESIGN.md</code>, the results <code>notes/CLOUD_RUN_RESULTS.md</code>, and the analysis in <code>analysis/cloud_run_*.py</code>. The leakage model, the angle analysis and the eigenstate limits with systematics are exploratory. This is independent work using a personal IBM Quantum account; no lab or institution has endorsed it.</p>
</main>
"""
out = os.path.join(REPO, "notes", "cloud_run_results.html")
open(out, "w", encoding="utf-8").write(html)
print(out, len(html), "bytes; main", charged_main, "followup", charged_fol)
