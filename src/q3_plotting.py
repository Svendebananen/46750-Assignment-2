"""Question 3: figures for uncertainty analysis, validation, and saved stochastic runs.

    python -m src.q3_plotting                                      # results/base/q3/runs -> results/base/q3/
    python -m src.q3_plotting --runs-dir results/base/q3/runs_benchR --tag benchR

Figure 2  q3_models.png      Do the models deliver what they promise? Realised cost, manager surplus and IR violation
                             on the out-of-sample scenarios (box 25-75 %, whiskers 5-95 %, o: mean) against what each
                             model promises in-sample (diamond).
Figure 3  q3_epsilon.png     The chance constraint: deficit share targeted (epsilon), reached in-sample and achieved
                             out-of-sample, and who carries the risk (mean deficit against mean IR violation).
Figure 4  q3_scenarios_N.png How many scenarios? Optimism gap, out-of-sample deficit and IR violation, and MIP gap
                             against N.

All Q3 figures share one style (see the constants below): drawn at the width they are printed (6.5 in, the text
width), no text below 8 pt, one colour per model family and per stakeholder, the reference model in grey, labels next
to the data instead of legends, and the observation in the report caption instead of a title above the figure.
Every figure is saved as .png (300 dpi) and .pdf.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .q3_stochastic import risk_metrics

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
MODELS_FIG2 = ["DP_BB_IR", "SDPx_N5", "SDPcvar_N5", "SDPeps0_N5", "SDPeps20_N5", "SDPeps40_N5"]
EPS_RUNS = {0.0: "SDPeps0_N5", 0.2: "SDPeps20_N5", 0.4: "SDPeps40_N5"}

# --- one visual encoding for every Q3 figure (colour-blind-safe, Okabe-Ito based) ------------------------------------
WIDTH = 6.5                     # in, \textwidth of the report: figures are included at width=\textwidth, not scaled
GREY = "#8C8C8C"                # reference model (DP, DP^BB,IR) and reference lines
INK = "#222222"
EXPECTATION = "#0072B2"         # risk-neutral / risk-averse objective models: SDP^x (all N), SDP^CVaR
EPS_SHADES = {0.0: "#00573F", 0.2: "#009E73", 0.4: "#7FCFB9"}   # chance-constrained models, darker = stricter
MANAGER = "#D55E00"             # the manager's deficit
MEMBERS = "#CC79A7"             # the members' IR violation
MODEL_COLOUR = {"DP_BB": GREY, "DP_BB_IR": GREY, "SDPcvar_N5": EXPECTATION,
                **{n: c for n, c in (("SDPeps0_N5", EPS_SHADES[0.0]), ("SDPeps20_N5", EPS_SHADES[0.2]),
                                     ("SDPeps40_N5", EPS_SHADES[0.4]))}}
PROMISED = dict(marker="D", color=INK, markersize=4.5, linestyle="none", zorder=5)      # in-sample mean
REALISED = dict(marker="o", markerfacecolor="white", markeredgecolor=INK, markersize=4.5, linestyle="none",
                zorder=6)                                                                 # out-of-sample mean
REPORT_STYLE = {
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.titlelocation": "left", "axes.titlepad": 6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#555555", "axes.linewidth": 0.7,
    "xtick.color": "#555555", "ytick.color": "#555555", "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#E3E3E3", "grid.linewidth": 0.6,
    "lines.linewidth": 1.5, "lines.markersize": 4.5, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "mathtext.fontset": "dejavusans",
}


REDS = matplotlib.colors.LinearSegmentedColormap.from_list("q3_reds", plt.cm.Reds(np.linspace(0.12, 1.0, 256)))


def _colour(name: str) -> str:
    return MODEL_COLOUR.get(name, EXPECTATION if name.startswith("SDPx") else GREY)


def _save(fig, path: Path) -> Path:
    """Save as .png (for the report as it is) and .pdf (vector, if the report switches to it)."""
    fig.savefig(path.with_suffix(".png"))
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    return path.with_suffix(".png")


def _label_end(ax, x, y, text, colour, dx=4, dy=0, **kw):
    """Direct label just right of the last point of a line."""
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", va="center", ha="left", color=colour,
                fontsize=8, **kw)


def _short(label: str) -> str:
    return label.replace(", N=5", "")


def load_run(folder: Path) -> dict | None:
    """Everything a figure needs from one run folder, or None if it has not been evaluated out of sample."""
    if not (folder / "q3_oos_scenarios.csv").exists():
        return None
    meta = json.loads((folder / "q3_meta.json").read_text(encoding="utf-8"))
    run = {"meta": meta, "label": meta["label"], "N": meta["config"]["n"]}
    for part in ("in_sample", "oos"):
        scen = pd.read_csv(folder / f"q3_{part}_scenarios.csv")
        mem = pd.read_csv(folder / f"q3_{part}_members.csv")
        ir = mem.groupby("scenario")["ir_violation"].sum().reindex(scen["scenario"]).to_numpy()
        scen = scen.assign(ir_violation=ir)
        run[part] = scen
        run[f"{part}_metrics"] = risk_metrics(scen, mem)
    return run


def load_runs(runs_dir: Path) -> dict[str, dict]:
    runs = {}
    for folder in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        r = load_run(folder)
        if r is not None:
            runs[folder.name] = r
    return runs


def _mean(df: pd.DataFrame, col: str) -> float:
    w = df["probability"].to_numpy() / df["probability"].sum()
    return float(w @ df[col].to_numpy())


# ----------------------------------------------------------------------------------------------------------------------
# Figure 2: the models side by side, model names once on a shared vertical axis
# ----------------------------------------------------------------------------------------------------------------------
@matplotlib.rc_context(REPORT_STYLE)
def fig_models(runs: dict, out: Path, tag: str = "") -> Path | None:
    names = [n for n in MODELS_FIG2 if n in runs]
    if not names:
        return None
    # top to bottom: reference, expectation models, then the chance-constrained models after a small gap
    ypos, y = [], 0.0
    for k, n in enumerate(names):
        if k and n.startswith("SDPeps") and not names[k - 1].startswith("SDPeps"):
            y += 0.6
        ypos.append(y)
        y += 1.0
    ypos = np.array(ypos)
    panels = [("cost", "(a) Community cost"), ("surplus", "(b) Manager surplus"), ("ir_violation", "(c) IR violation")]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 0.36 * len(names) + 1.05), sharey=True,
                             gridspec_kw={"width_ratios": [1.15, 1.15, 1], "wspace": 0.12})
    for ax, (col, title) in zip(axes, panels):
        data = [runs[n]["oos"][col].to_numpy() for n in names]
        bp = ax.boxplot(data, positions=ypos, orientation="horizontal", widths=0.55, whis=(5, 95), patch_artist=True,
                        showfliers=True, flierprops=dict(marker="o", markersize=1.6, markerfacecolor=GREY,
                                                         markeredgewidth=0, alpha=0.7),
                        medianprops=dict(color=INK, linewidth=1.0), whiskerprops=dict(color=GREY, linewidth=0.8),
                        capprops=dict(color=GREY, linewidth=0.8))
        for patch, n in zip(bp["boxes"], names):
            patch.set(facecolor=_colour(n), alpha=0.35, edgecolor=_colour(n), linewidth=0.8)
        ax.plot([_mean(runs[n]["in_sample"], col) for n in names], ypos, **PROMISED)
        ax.plot([_mean(runs[n]["oos"], col) for n in names], ypos, **REALISED)
        ax.set_title(title)
        ax.set_xlabel("DKK/day")
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    lo = min(float(runs[n]["oos"]["surplus"].min()) for n in names)
    axes[1].axvspan(min(lo, -1.0) * 1.08, 0, color=MANAGER, alpha=0.07, linewidth=0, zorder=0)
    axes[1].axvline(0, color=MANAGER, linewidth=0.8, zorder=1)
    axes[1].text(0.03, 0.02, "deficit", color=MANAGER, ha="left", va="bottom", fontsize=8, transform=axes[1].transAxes)
    axes[2].set_xlim(left=0)
    axes[0].set_yticks(ypos, [_short(runs[n]["label"]) for n in names])
    axes[0].invert_yaxis()
    for lab, n in zip(axes[0].get_yticklabels(), names):
        lab.set_color(_colour(n) if _colour(n) != GREY else INK)
    handles = [plt.Line2D([], [], **PROMISED, label="promised (in-sample mean)"),
               plt.Line2D([], [], **REALISED, label="realised (out-of-sample mean)"),
               plt.Rectangle((0, 0), 1, 1, facecolor=GREY, alpha=0.35, edgecolor=GREY,
                             label="out-of-sample: box 25-75 %, line median, whiskers 5-95 %")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1), handletextpad=0.3,
               columnspacing=1.2, handlelength=1.2)
    return _save(fig, out / f"q3_models{'_' + tag if tag else ''}.png")


# ----------------------------------------------------------------------------------------------------------------------
# Figure 3: the chance constraint
# ----------------------------------------------------------------------------------------------------------------------
@matplotlib.rc_context(REPORT_STYLE)
def fig_epsilon(runs: dict, out: Path, tag: str = "") -> Path | None:
    eps = [e for e, n in EPS_RUNS.items() if n in runs]
    if len(eps) < 2:
        return None
    R = [runs[EPS_RUNS[e]] for e in eps]
    x = np.array(eps)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(WIDTH, 2.45), gridspec_kw={"wspace": 0.45})

    p_in = 100 * np.array([r["in_sample_metrics"]["P_deficit"] for r in R])
    p_out = 100 * np.array([r["oos_metrics"]["P_deficit"] for r in R])
    ax1.plot(x, 100 * x, color=GREY, linestyle="--", linewidth=1.0)
    ax1.plot(x, p_in, color=MANAGER, linestyle=":", marker="o", markerfacecolor="white")
    ax1.plot(x, p_out, color=MANAGER, marker="o")
    ax1.text(0.08, 14, r"target $\varepsilon$", color=GREY, fontsize=8, ha="center", va="bottom")
    ax1.text(0.125, 2, "in-sample", color=MANAGER, fontsize=8, ha="center", va="bottom")
    ax1.text(-0.045, 37, "out-of-sample", color=MANAGER, fontsize=8, ha="left", va="bottom")
    for xi, v in zip(x, p_out):
        ax1.annotate(f"{v:.0f} %", (xi, v), xytext=(-2, 10) if xi == x[0] else (0, 6), textcoords="offset points",
                     ha="center", color=MANAGER, fontsize=8)
    ax1.set(xticks=x, xlim=(-0.06, x[-1] + 0.03), ylim=(-3, 60), xlabel=r"allowed deficit share $\varepsilon$")
    ax1.set_title("(a) Scenarios with a deficit (%)")

    deficit = [r["oos_metrics"]["E_deficit"] for r in R]
    irv = [r["oos_metrics"]["E_ir_violation"] for r in R]
    ax2.plot(x, irv, color=MEMBERS, marker="s")
    ax2.plot(x, deficit, color=MANAGER, marker="o")
    ax2.text(0.3, (irv[1] + irv[2]) / 2 + 0.22 * max(irv), "members: IR violation", color=MEMBERS, fontsize=8,
             ha="center", va="bottom")
    ax2.text(0.3, (deficit[1] + deficit[2]) / 2 + 0.2 * max(irv), "manager: deficit", color=MANAGER, fontsize=8,
             ha="center", va="bottom")
    for xi, a, b in zip(x, irv, deficit):
        ax2.annotate(f"{a:.1f}", (xi, a), xytext=(0, 6), textcoords="offset points", ha="center", color=MEMBERS,
                     fontsize=8)
        ax2.annotate(f"{b:.1f}", (xi, b), xytext=(0, 6), textcoords="offset points", ha="center", color=MANAGER,
                     fontsize=8)
    ax2.set(xticks=x, xlim=(-0.03, x[-1] + 0.03), ylim=(0, 1.15 * max(irv)), xlabel=r"allowed deficit share $\varepsilon$")
    ax2.set_title("(b) Out-of-sample mean (DKK/day)")
    return _save(fig, out / f"q3_epsilon{'_' + tag if tag else ''}.png")


# ----------------------------------------------------------------------------------------------------------------------
# Figure 4: the number of scenarios
# ----------------------------------------------------------------------------------------------------------------------
@matplotlib.rc_context(REPORT_STYLE)
def fig_scenarios_N(runs: dict, out: Path, tag: str = "") -> Path | None:
    sdpx = sorted((r["N"], name) for name, r in runs.items() if name.startswith("SDPx_N"))
    if len(sdpx) < 2:
        return None
    Ns = np.array([n for n, _ in sdpx])
    R = [runs[name] for _, name in sdpx]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(WIDTH, 2.35), gridspec_kw={"wspace": 0.55})
    xlim = (Ns[0] - 0.8, Ns[-1] + 0.8)

    gap = np.array([r["oos_metrics"]["E_cost"] - r["in_sample_metrics"]["E_cost"] for r in R])
    ax1.axhline(0, color=GREY, linewidth=0.9)
    ax1.text(xlim[0] + 0.1, -0.7, "promise kept", color=GREY, ha="left", va="top", fontsize=8)
    ax1.plot(Ns, gap, color=EXPECTATION, marker="o")
    for n, g in zip(Ns, gap):
        ax1.annotate(f"{g:+.1f}", (n, g), xytext=(6, 3), textcoords="offset points", ha="left", va="bottom",
                     color=EXPECTATION, fontsize=8)
    ax1.set(xticks=Ns, xlim=xlim, ylim=(min(-5.0, gap.min() - 3), gap.max() + 4), xlabel="in-sample scenarios $N$")
    ax1.set_title("(a) Realised $-$ promised cost")
    ax1.set_ylabel("DKK/day")

    deficit = [r["oos_metrics"]["E_deficit"] for r in R]
    irv = [r["oos_metrics"]["E_ir_violation"] for r in R]
    share = [r["oos_metrics"]["P_deficit"] for r in R]
    ax2.plot(Ns, deficit, color=MANAGER, marker="o")
    ax2.plot(Ns, irv, color=MEMBERS, marker="s")
    for n, d, p in zip(Ns, deficit, share):
        ax2.annotate(f"{100 * p:.0f} %", (n, d), xytext=(5, 4), textcoords="offset points", ha="left",
                     color=MANAGER, fontsize=7.5)
    ax2.text(Ns[0], deficit[0] + 1.3, "deficit (% of scenarios)", color=MANAGER, fontsize=8, ha="left", va="bottom")
    ax2.text(Ns[0], irv[0] - 1.4, "IR violation", color=MEMBERS, fontsize=8, ha="left", va="top")
    ax2.set(xticks=Ns, xlim=xlim, ylim=(min(deficit + irv) - 1.5, max(deficit + irv) + 3),
            xlabel="in-sample scenarios $N$", ylabel="DKK/day")
    ax2.set_title("(b) Out-of-sample mean")

    mip = [100 * r["meta"]["mip_gap"] for r in R]
    pairs = [r["meta"]["size"]["complementarity_pairs"] for r in R]
    ax3.plot(Ns, mip, color=EXPECTATION, marker="o")
    for n, g in zip(Ns, mip):
        ax3.annotate(f"{g:.1f}", (n, g), xytext=(0, 6), textcoords="offset points", ha="center",
                     color=EXPECTATION, fontsize=8)
    ax3.set_xticks(Ns, [f"{n}\n{p / 1000:.0f}k" for n, p in zip(Ns, pairs)])
    ax3.set(xlim=xlim, ylim=(0, 1.3 * max(mip)), xlabel="$N$ / complementarity pairs")
    limit = {round(r["meta"]["runtime_s"], -2) for r in R}
    ax3.set_title(f"(c) MIP gap at {'/'.join(f'{t:.0f}' for t in sorted(limit))} s")
    ax3.set_ylabel("%")
    return _save(fig, out / f"q3_scenarios_N{'_' + tag if tag else ''}.png")


# ----------------------------------------------------------------------------------------------------------------------
# Appendix: validation of SDP^x
# ----------------------------------------------------------------------------------------------------------------------
def _hourly(y):
    """Hourly values as a step drawn over [t, t+1)."""
    y = np.asarray(y, dtype=float)
    return np.arange(len(y) + 1), np.append(y, y[-1])


@matplotlib.rc_context(REPORT_STYLE)
def plot_q3_validation(scenarios, base_members, cap, in_model_cost, evaluator_cost, dp_cost: float,
                       output_dir: Path | str, tag: str = "q3_validation") -> Path:
    """Net demand per scenario against the cap, and the in-model cost against the evaluator's cost per scenario."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tag = tag if tag.startswith("q3_") else f"q3_{tag or 'validation'}"

    def net_demand(members):
        return sum(np.asarray(m.reference_load) - (np.asarray(m.pv_available) if m.has_pv else 0.0) for m in members)

    nets = np.array([net_demand(s.members) for s in scenarios])
    base = net_demand(base_members)
    cap = np.broadcast_to(np.asarray(cap, dtype=float), base.shape)
    fig = plt.figure(figsize=(WIDTH, 2.7))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.55, 1], height_ratios=[2.4, 1], wspace=0.28, hspace=0.12)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1d = fig.add_subplot(gs[1, 0], sharex=ax1)
    ax2 = fig.add_subplot(gs[:, 1])

    t, b = _hourly(base)
    _, c = _hourly(cap)
    ax1.fill_between(t, c, np.maximum(b, c), step="post", color=MANAGER, alpha=0.12, linewidth=0)
    ax1.step(t, b, where="post", color=INK, linewidth=1.4)
    ax1.step(t, c, where="post", color=MANAGER, linestyle="--", linewidth=1.1)
    ax1.axhline(0, color=GREY, linewidth=0.6)
    peak = int(np.argmax(base))
    ax1.text(peak + 1.3, base[peak] - 1, r"expected ($\theta=1$)", color=INK, fontsize=8, va="top")
    ax1.text(23.8, cap[-1] + 0.8, "import cap", color=MANAGER, fontsize=8, ha="right", va="bottom")
    ax1.text(peak + 0.5, cap[peak] + 0.3 * (base[peak] - cap[peak]), "above\ncap", color=MANAGER, fontsize=7.5, ha="center",
             va="center")
    ax1.set_title("(a) Net reference demand, load $-$ PV (kW)")
    ax1.tick_params(labelbottom=False)

    for n in nets:
        ax1d.step(*_hourly(n - base), where="post", color=EXPECTATION, linewidth=0.9, alpha=0.8)
    ax1d.axhline(0, color=GREY, linewidth=0.6)
    span = max(float(np.abs(nets - base).max()), 0.1)
    ax1d.set(ylim=(-1.25 * span, 1.25 * span), xlim=(0, len(base)), xticks=range(0, len(base) + 1, 6),
             xlabel="hour")
    ax1d.set_ylabel("kW", fontsize=8)
    ax1d.text(0.2, 0.92 * span, f"each of the {len(nets)} in-sample scenarios $-$ expected", color=EXPECTATION,
              fontsize=7.5, ha="left", va="center")

    s = np.arange(len(in_model_cost))
    ax2.axhline(dp_cost, color=GREY, linestyle="--", linewidth=1.0)
    ax2.text(s[-1] + 0.45, dp_cost, r"$\mathcal{DP}$", color=GREY, va="bottom", ha="right", fontsize=8)
    ax2.plot(s, in_model_cost, "o", color=EXPECTATION, markersize=6, label=r"$\mathcal{SDP}^x$, in the model")
    ax2.plot(s, evaluator_cost, "x", color=INK, markersize=5, markeredgewidth=1.2, label="evaluator")
    diff = float(np.max(np.abs(np.asarray(evaluator_cost) - np.asarray(in_model_cost))))
    lo = min(np.min(in_model_cost), dp_cost)
    hi = max(np.max(in_model_cost), dp_cost)
    ax2.set(xticks=s, xlim=(-0.5, s[-1] + 0.5), ylim=(lo - 3, hi + 0.35 * (hi - lo) + 3),
            xlabel="in-sample scenario")
    ax2.set_title(f"(b) Community cost (DKK/day)")
    ax2.legend(loc="upper left", handletextpad=0.2, borderaxespad=0.2)
    ax2.text(0.98, 0.02, f"largest difference {diff:.3f}", transform=ax2.transAxes, ha="right", va="bottom",
             fontsize=7.5, color=INK)
    return _save(fig, output_dir / f"{tag}.png")


# ----------------------------------------------------------------------------------------------------------------------
# Figure 1: the deterministic prices under uncertainty
# ----------------------------------------------------------------------------------------------------------------------
@matplotlib.rc_context(REPORT_STYLE)
def plot_q3_uncertainty_impact(ev, predicted_cost: float, predicted_surplus: float, output_dir: Path | str,
                               label: str = "DP", tag: str = "q3_uncertainty_impact") -> Path:
    """Realised cost and manager surplus of one price vector against the members' extra energy need."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tag = tag if tag.startswith("q3_") else f"q3_{tag or 'uncertainty_impact'}"
    name = r"$\mathcal{DP}$" if label == "DP" else label
    dE, exc = ev["dE"].to_numpy(), ev["exceedance_kWh"].to_numpy()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(WIDTH, 2.55), gridspec_kw={"wspace": 0.3})
    vmax = max(float(exc.max()), 1e-3)
    for ax, col, pred, title in ((ax1, "cost", predicted_cost, "(a) Community cost (DKK/day)"),
                                 (ax2, "surplus", predicted_surplus, "(b) Manager surplus (DKK/day)")):
        y = ev[col].to_numpy()
        order = np.argsort(exc)
        sc = ax.scatter(dE[order], y[order], c=exc[order], cmap=REDS, vmin=0, vmax=vmax, s=13,
                        edgecolor=GREY, linewidth=0.3, zorder=3)
        ax.axhline(pred, color=EXPECTATION, linestyle="--", linewidth=1.0, zorder=2)
        ax.axhline(y.mean(), color=INK, linewidth=0.9, zorder=2)
        ax.set_title(title)
        ax.set_xlabel("reference energy $-$ expected (kWh/day)")
        ax.grid(axis="x")
    x0, x1 = float(dE.min()), float(dE.max())
    ax1.text(x1, predicted_cost - 9, f"promised by {name}: {predicted_cost:.1f}", color=EXPECTATION, fontsize=8,
             va="top", ha="right")
    ax1.text(x0, ev["cost"].mean() + 1.5, f"mean: {ev['cost'].mean():.1f}", color=INK,
             fontsize=8, va="bottom", ha="left")
    ax2.axhline(0, color=MANAGER, linewidth=0.9)
    ax2.text(x0, -4, f"deficit below: {int((ev['surplus'] < 0).sum())} of {len(ev)} scenarios", color=MANAGER,
             fontsize=8, va="top")
    ax2.text(x0, predicted_surplus + 4, f"promised by {name}: {predicted_surplus:.1f}", color=EXPECTATION, fontsize=8,
             va="bottom", ha="left")
    ax2.text(x0, ev["surplus"].mean() - 6, f"mean: {ev['surplus'].mean():.1f}", color=INK, fontsize=8, va="top",
             ha="left")
    ax2.set_ylim(-22, predicted_surplus + 25)
    cb = fig.colorbar(sc, ax=(ax1, ax2), pad=0.015, fraction=0.025, aspect=30)
    cb.set_label("energy above the cap (kWh/day)", fontsize=8)
    cb.ax.tick_params(labelsize=7.5)
    cb.outline.set_visible(False)
    return _save(fig, output_dir / f"{tag}.png")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--community", default="base")
    ap.add_argument("--runs-dir", default=None, help="default results/<community>/q3/runs")
    ap.add_argument("--out", default=None, help="default results/<community>/q3")
    ap.add_argument("--tag", default="", help="suffix of the file names, e.g. benchR")
    args = ap.parse_args(argv)
    base = RESULTS_DIR / args.community / "q3"
    runs_dir = Path(args.runs_dir) if args.runs_dir else base / "runs"
    out = Path(args.out) if args.out else base
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(runs_dir)
    print(f"{len(runs)} evaluated runs in {runs_dir}: {', '.join(runs)}")
    for f in (fig_models, fig_epsilon, fig_scenarios_N):
        path = f(runs, out, args.tag)
        print(f"  {f.__name__}: {path or 'skipped (runs missing)'}")


if __name__ == "__main__":
    main()
