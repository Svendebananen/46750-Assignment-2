"""Question 3: numerical experiments.

    python -m src.q3_analysis --step1               # DP's prices replayed on the out-of-sample scenarios (figure 1)
    python -m src.q3_analysis --runs                # solve every model of RUNS (about 4 h), skipping finished ones
    python -m src.q3_analysis --evaluate            # every finished run on the out-of-sample set + comparison table
    python -m src.q3_analysis --runs --evaluate     # both (the overnight command)
    python -m src.q3_analysis --list                # the runs and whether they are finished

Seeds (report them): in-sample scenarios seed 1 (N = 3, 5, 7, 10; nested: the first N of a larger set are the
smaller set),
out-of-sample scenarios seed 1000 (100 scenarios), the same out-of-sample set for every model (common random numbers).
IR benchmark: min(C^R_is, C^I_is) per member and scenario, the member's better option without the community (R or
the individual contract I), as in Question 2. Price regularization towards C's internal prices lambda^C (weight 1e-3).

Step 1 (suggested step of the assignment): how do different draws of the profiles change the members' response at the
prices of the deterministic model DP (expected parameters), and in turn the manager's cost, budget and the members'
individual rationality? Writes to results/<community>/q3/:
    q3_step1_dp_oos_scenarios.csv   one row per out-of-sample scenario (cost components, surplus, exceedance)
    q3_step1_dp_oos_members.csv     one row per (scenario, member): cost, IR benchmark, IR violation
    q3_step1_dp_oos_metrics.csv     distribution metrics (mean, quantiles, CVaR, frequencies)
    q3_uncertainty_impact.png    figure 1

Runs (--runs): each one is solved once and saved to results/<community>/q3/runs/<name>/ (prices, in-sample scenario and
member tables, q3_meta.json with status, gap, bound, time, size and the settings of the run); a run whose folder is
complete is skipped, so the command can be restarted after an interruption. A finished run solved with other settings
(battery end-of-day rule, kappa^IR, IR benchmark) stops the command instead of being reused. Each run is warm-started from the prices of the run it names in
"start" (see StochasticDynamicPricingModel.warm_start); the chain makes every start satisfy the run's requirements.

Evaluation (--evaluate): every finished run's prices on the 100 out-of-sample scenarios, written next to the run
(q3_oos_scenarios.csv, q3_oos_members.csv), and q3_comparison.csv / .tex: in-sample (targeted) and out-of-sample (achieved)
metrics side by side for every model.
"""
from __future__ import annotations

import argparse
import inspect
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import q3_scenario_data as sd
from .data_loader import load_community
from .model import CommunityContractCommunityModel, DynamicPricingCommunityModel, internal_price_of_C
from .q3_plotting import plot_q3_uncertainty_impact
from .q3_stochastic import StochasticDynamicPricingModel, benchmark_costs, evaluate_prices, risk_metrics

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
SEED_IN, SEED_OUT, N_OUT = 1, 1000, 100
IR_RULE = "best"          # IR benchmark: "best" = min(R, I) per member and scenario (as in Question 2); "R"; "I"
FINAL_SOC = "initial"     # battery end-of-day charge = initial charge, as in Questions 1 and 2 (main.py --final-soc)


def set_final_soc(com, rule: str = FINAL_SOC):
    """Battery end-of-day state of charge of every member: "initial" = equal to its initial state (as in Questions 1
    and 2), "free" = no end condition (the stored energy is then worth nothing, the batteries end empty). Modifies and
    returns ``com``. Applied by every Question 3 entry point, so main.py --q3* and python -m src.q3_* use the same rule."""
    if rule not in ("initial", "free"):
        raise ValueError('final SOC rule must be "initial" or "free"')
    for m in com.members:
        if m.has_battery:
            m.battery_final_soc_kWh = m.battery_initial_soc_kWh if rule == "initial" else None
    return com

# name -> settings. n = 0: the expected scenario only (the deterministic models). Order matters: a run starts from
# the prices of an earlier one. box = how far the start may move the prices (DKK/kWh) to meet the run's requirements.
RUNS: dict[str, dict] = {
    "DP_BB": dict(label=r"$\mathcal{DP}^{BB}$", n=0, ir=False, time_limit=600),
    "DP_BB_IR": dict(label=r"$\mathcal{DP}^{BB,IR}$", n=0, ir=True, time_limit=1200, start="DP_BB"),
    "SDPx_N5": dict(label=r"$\mathcal{SDP}^{x}$, N=5", n=5, time_limit=1800, start="DP_BB_IR", box=0.05,
                    start_time_limit=300),
    # price start, as SDPx_N5: Gurobi rejected the completed core solution of SDPx_N5 (28/11), so the run ended at
    # 433.2 DKK above that start (390.8)
    "SDPcvar_N5": dict(label=r"$\mathcal{SDP}^{CVaR}$, N=5", n=5, objective="cvar", cvar_alpha=0.2, cvar_weight=0.5,
                       time_limit=1800, start="SDPx_N5", box=0.05, start_time_limit=300),
    "SDPeps0_N5": dict(label=r"$\mathcal{SDP}^{\varepsilon=0}$, N=5", n=5, constraints="chance", epsilon=0.0,
                       time_limit=1800, start="DP"),
    "SDPeps20_N5": dict(label=r"$\mathcal{SDP}^{\varepsilon=0.2}$, N=5", n=5, constraints="chance", epsilon=0.2,
                        time_limit=1800, start="SDPeps0_N5", start_core=True),
    "SDPeps40_N5": dict(label=r"$\mathcal{SDP}^{\varepsilon=0.4}$, N=5", n=5, constraints="chance", epsilon=0.4,
                        time_limit=1800, start="SDPeps20_N5", start_core=True),
    "SDPx_N3": dict(label=r"$\mathcal{SDP}^{x}$, N=3", n=3, time_limit=1800, start="SDPx_N5", box=0.1,
                    start_time_limit=900),
    "SDPx_N7": dict(label=r"$\mathcal{SDP}^{x}$, N=7", n=7, time_limit=1800, start="SDPx_N5", box=0.1,
                    start_time_limit=900),
    "SDPx_N10": dict(label=r"$\mathcal{SDP}^{x}$, N=10", n=10, time_limit=1800, start="SDPx_N5", box=0.2,
                     start_time_limit=1200),     # box 0.1 / 900 s found no feasible start (28/11)
}
# start: the run whose prices start this one ("DP": the cap-only DP, whose surplus of about +150 DKK meets budget
# balance >= 0 in every scenario); start_core: start from that run's whole solution (x, flows, multipliers), which
# needs the same in-sample scenarios and a run whose solution is feasible here (a stricter or equally strict one).
MODEL_KEYS = ("objective", "cvar_alpha", "cvar_weight", "constraints", "epsilon")


# ----------------------------------------------------------------------------------------------------------------------
# Step 1
# ----------------------------------------------------------------------------------------------------------------------
def deterministic_dp(com, time_limit: float | None = 600):
    """DP on the expected parameters, regularized towards C's internal prices (as in Question 2)."""
    lam = c_prices(com)
    r = DynamicPricingCommunityModel(com, method="SOS1", reg_weight=1e-3, reg_reference=lam,
                                     time_limit=time_limit).build().solve()
    return r, lam


def c_prices(com) -> list[float]:
    C = CommunityContractCommunityModel(com).build()
    C.solve()
    return internal_price_of_C(C)


def step1(com, out: Path, n_out: int = N_OUT, seed_out: int = SEED_OUT, final_soc: str = FINAL_SOC) -> pd.DataFrame:
    set_final_soc(com, final_soc)
    r, _ = deterministic_dp(com)
    x = r.hourly["posted_price"].to_numpy()
    oos = sd.draw_scenarios(com, n=n_out, seed=seed_out)
    sd.check_scenarios(com, oos)
    bench = benchmark_costs(com, oos, IR_RULE)
    ev, mem = evaluate_prices(com, x, oos, benchmark=bench, label="DP")
    ev["dE"] = ev["reference_energy_kWh"] - sum(m.reference_load.sum() for m in com.members)
    metrics = pd.DataFrame([{"model": "DP", "predicted_cost": r.meta["welfare_cost"],
                             "predicted_surplus": r.meta["manager_surplus"], **risk_metrics(ev, mem)}])
    ev.to_csv(out / "q3_step1_dp_oos_scenarios.csv", index=False)
    mem.to_csv(out / "q3_step1_dp_oos_members.csv", index=False)
    metrics.to_csv(out / "q3_step1_dp_oos_metrics.csv", index=False)
    fig = plot_q3_uncertainty_impact(ev, r.meta["welfare_cost"], r.meta["manager_surplus"], out)
    print(metrics.T.round(3).to_string(header=False))
    print(f"figure: {fig}")
    return metrics


# ----------------------------------------------------------------------------------------------------------------------
# Runs
# ----------------------------------------------------------------------------------------------------------------------
def in_sample(com, n: int, seed: int = SEED_IN) -> list[sd.Scenario]:
    return [sd.expected_scenario(com)] if n == 0 else sd.draw_scenarios(com, n=n, seed=seed)


def run_done(folder: Path) -> bool:
    return (folder / "q3_meta.json").exists() and (folder / "q3_prices.csv").exists()


def final_soc_rule(com) -> str:
    """Battery end-of-day rule of the loaded community: "initial", "free" or "mixed" (see set_final_soc)."""
    rules = {"initial" if m.battery_final_soc_kWh == m.battery_initial_soc_kWh
             else "free" if m.battery_final_soc_kWh is None else "mixed" for m in com.members if m.has_battery}
    return rules.pop() if len(rules) == 1 else "mixed"


def run_settings(com, cfg: dict) -> dict:
    """The settings a run's results depend on beyond its RUNS entry; stored in q3_meta.json and checked on reuse."""
    default = inspect.signature(StochasticDynamicPricingModel).parameters["ir_penalty"].default
    return {"final_soc": final_soc_rule(com), "ir_rule": IR_RULE, "ir_penalty": cfg.get("ir_penalty", default)}


def check_settings(folder: Path, com, cfg: dict) -> None:
    """Stop if the finished run in ``folder`` was solved with other settings (runs from before this check pass)."""
    stored = json.loads((folder / "q3_meta.json").read_text(encoding="utf-8")).get("settings")
    now = run_settings(com, cfg)
    if stored is not None and stored != now:
        raise RuntimeError(f"{folder} was solved with {stored}, now {now}: move the folder away or use --force")


def load_prices(folder: Path) -> np.ndarray:
    return pd.read_csv(folder / "q3_prices.csv")["price"].to_numpy()


def solve_run(com, name: str, cfg: dict, runs_dir: Path, lam, scale: float = 1.0, threads: int = 0) -> None:
    folder = runs_dir / name
    scen = in_sample(com, cfg["n"])
    bench = benchmark_costs(com, scen, IR_RULE) if cfg.get("ir", True) else None
    start, core = None, None
    if cfg.get("start") == "DP":
        r_dp, _ = deterministic_dp(com)
        start = r_dp.hourly["posted_price"].to_numpy()
    elif cfg.get("start"):
        start_dir = runs_dir / cfg["start"]
        if not run_done(start_dir):
            raise RuntimeError(f"{name} starts from {cfg['start']}, which has not been solved")
        start = load_prices(start_dir)
        if cfg.get("start_core"):
            core = np.load(start_dir / "q3_core_solution.npy")
    tl = cfg["time_limit"] * scale
    model = StochasticDynamicPricingModel(
        com, scen, name=name, budget_balance=True, ir_benchmark=bench, reg_reference=lam, time_limit=tl,
        mip_focus=1, start_prices=start, start_box=cfg.get("box", 0.0),
        start_time_limit=cfg.get("start_time_limit", 120) * min(scale, 1.0), start_solution=core, threads=threads,
        **{k: cfg[k] for k in MODEL_KEYS if k in cfg}).build()
    folder.mkdir(parents=True, exist_ok=True)
    model.m.Params.OutputFlag = 1                      # log to the file only (verbose=False turns logging off)
    model.m.Params.LogToConsole = 0
    model.m.Params.LogFile = str(folder / "q3_gurobi.log")
    t0 = time.time()
    r = model.solve()
    pd.DataFrame({"hour": list(model.T), "price": r.prices}).to_csv(folder / "q3_prices.csv", index=False)
    np.save(folder / "q3_core_solution.npy", model.core_solution())
    r.scenarios.to_csv(folder / "q3_in_sample_scenarios.csv", index=False)
    r.members.to_csv(folder / "q3_in_sample_members.csv", index=False)
    meta = {"name": name, "label": cfg["label"], "config": cfg, "status": r.status, "objective": r.objective,
            "wall_time_s": time.time() - t0, "seed_in": SEED_IN, "ir_rule": IR_RULE,
            "settings": run_settings(com, cfg), **r.meta}
    (folder / "q3_meta.json").write_text(json.dumps(meta, indent=1, default=lambda o: o.tolist()
                                                 if hasattr(o, "tolist") else str(o)), encoding="utf-8")
    ws = r.meta.get("warm_start") or {}
    print(f"[{name}] {r.summary()} | start found {ws.get('found')}, used {ws.get('start_used')}", flush=True)


def run_all(com, out: Path, only=None, force: bool = False, scale: float = 1.0, threads: int = 0,
            final_soc: str = FINAL_SOC) -> None:
    set_final_soc(com, final_soc)
    runs_dir = out / "runs"
    lam = c_prices(com)
    failures = []
    for name, cfg in RUNS.items():
        if only and name not in only:
            continue
        if run_done(runs_dir / name) and not force:
            check_settings(runs_dir / name, com, cfg)
            print(f"[{name}] already solved, skipped", flush=True)
            continue
        print(f"[{name}] solving (time limit {cfg['time_limit'] * scale:.0f} s) ...", flush=True)
        try:
            solve_run(com, name, cfg, runs_dir, lam, scale, threads)
        except Exception as err:                       # keep going: later runs may not depend on this one
            print(f"[{name}] FAILED: {err}", flush=True)
            failures.append(f"{name}: {err}")
    if failures:
        raise RuntimeError("Question 3 runs failed:\n" + "\n".join(failures))


# ----------------------------------------------------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------------------------------------------------
def evaluate_all(com, out: Path, n_out: int = N_OUT, seed_out: int = SEED_OUT,
                 final_soc: str = FINAL_SOC) -> pd.DataFrame:
    set_final_soc(com, final_soc)
    runs_dir = out / "runs"
    oos = sd.draw_scenarios(com, n=n_out, seed=seed_out)
    bench = benchmark_costs(com, oos, IR_RULE)
    rows = []
    for name in RUNS:
        folder = runs_dir / name
        if not run_done(folder):
            continue
        check_settings(folder, com, RUNS[name])
        meta = json.loads((folder / "q3_meta.json").read_text(encoding="utf-8"))
        ev, mem = evaluate_prices(com, load_prices(folder), oos, benchmark=bench, label=name)
        ev.to_csv(folder / "q3_oos_scenarios.csv", index=False)
        mem.to_csv(folder / "q3_oos_members.csv", index=False)
        ins = risk_metrics(pd.read_csv(folder / "q3_in_sample_scenarios.csv"), pd.read_csv(folder / "q3_in_sample_members.csv"))
        oo = risk_metrics(ev, mem)
        size = meta.get("size", {})
        rows.append({"model": name, "label": meta["label"], "N": meta["config"]["n"], "status": meta["status"],
                     "gap": meta["mip_gap"], "time_s": meta["runtime_s"], "binaries": size.get("binaries"),
                     "sos": size.get("sos"),
                     **{f"in_{k}": v for k, v in ins.items()}, **{f"oos_{k}": v for k, v in oo.items()}})
        print(f"[{name}] evaluated: E[cost] in {ins['E_cost']:.2f} -> out {oo['E_cost']:.2f} DKK, "
              f"P(deficit) in {ins['P_deficit']:.2f} -> out {oo['P_deficit']:.2f}", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(out / "q3_comparison.csv", index=False)
    write_comparison_tex(table, out / "q3_comparison.tex")
    print(f"comparison: {out / 'q3_comparison.csv'}")
    return table


def write_comparison_tex(table: pd.DataFrame, path: Path) -> None:
    """In-sample (targeted) and out-of-sample (achieved) metrics side by side, one row per model."""
    cols = [("E_cost", "E[cost]", 1), ("CVaR20_cost", r"CVaR$_{20}$", 1), ("P_deficit", "P(deficit)", 2),
            ("E_deficit", "E[deficit]", 2), ("P_ir_violation", "P(IR viol.)", 2), ("E_ir_violation", "E[IR viol.]", 2),
            ("P_exceedance", "P(exceed.)", 2)]
    head = " & ".join([r"Model", "gap", "time (s)"] + [f"{h} in / out" for _, h, _ in cols])
    lines = [r"\begin{table}[ht]", r"\centering", r"\scriptsize",
             r"\caption{Question 3: in-sample (targeted) / out-of-sample (achieved, 100 scenarios, seed 1000) "
             r"metrics. Costs and violations in DKK/day.}", r"\label{tab:q3_comparison}",
             r"\begin{tabular}{l" + "r" * (2 + len(cols)) + "}", r"\toprule", head + r" \\", r"\midrule"]
    for _, r in table.iterrows():
        cells = [r["label"], f"{r['gap'] * 100:.1f}\\%", f"{r['time_s']:.0f}"]
        for key, _, d in cols:
            a, b = r.get(f"in_{key}", np.nan), r.get(f"oos_{key}", np.nan)
            cells.append("--" if pd.isna(a) else f"{a:.{d}f} / {b:.{d}f}")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--community", default="base")
    ap.add_argument("--final-soc", choices=("initial", "free"), default="initial",
                    help="battery end-of-day state of charge: equal to the initial state (as in Q1 and Q2) or free")
    ap.add_argument("--step1", action="store_true", help="DP's prices on the out-of-sample scenarios (figure 1)")
    ap.add_argument("--runs", action="store_true", help="solve the models of RUNS that are not solved yet")
    ap.add_argument("--evaluate", action="store_true", help="evaluate every solved run out of sample")
    ap.add_argument("--list", action="store_true", help="list the runs and their state")
    ap.add_argument("--only", nargs="*", default=None, help="restrict --runs to these run names")
    ap.add_argument("--force", action="store_true", help="re-solve runs that are already solved")
    ap.add_argument("--time-scale", type=float, default=1.0,
                    help="multiply every time limit (e.g. 0.05 for a quick test of the whole chain)")
    ap.add_argument("--out", default=None, help="output folder (default results/<community>/q3)")
    ap.add_argument("--threads", type=int, default=0, help="Gurobi threads per run (0 = all cores; on HPC: the cores of the job)")
    ap.add_argument("--n-out", type=int, default=N_OUT)
    ap.add_argument("--seed-out", type=int, default=SEED_OUT)
    args = ap.parse_args()
    com = set_final_soc(load_community(args.community), args.final_soc)
    out = Path(args.out) if args.out else RESULTS_DIR / args.community / "q3"
    out.mkdir(parents=True, exist_ok=True)
    if args.list:
        for name, cfg in RUNS.items():
            state = "solved" if run_done(out / "runs" / name) else "not solved"
            print(f"  {name:12s} {state:10s} time limit {cfg['time_limit']:5d} s, start from {cfg.get('start', '-')}")
        total = sum(c["time_limit"] for c in RUNS.values())
        print(f"  total time limits: {total / 3600:.1f} h (plus warm starts)")
    if args.step1:
        step1(com, out, args.n_out, args.seed_out, final_soc=args.final_soc)
    if args.runs:
        t0 = time.time()
        run_all(com, out, args.only, args.force, args.time_scale, args.threads, final_soc=args.final_soc)
        print(f"runs finished in {(time.time() - t0) / 3600:.2f} h", flush=True)
    if args.evaluate:
        evaluate_all(com, out, args.n_out, args.seed_out, final_soc=args.final_soc)


if __name__ == "__main__":
    main()
