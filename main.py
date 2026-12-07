"""Generate the MAB and DP reports from the supplied CSV datasets."""
import argparse
import hashlib
import os
import platform
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (Image, LongTable, PageBreak, Paragraph,
                                Preformatted, SimpleDocTemplate, Spacer, TableStyle)

import dp
import mab


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output" / "pdf"
GROUP_ID = 110
RANDOM_SEED = GROUP_ID
AMOUNT_CLUSTERS = 4
PRODUCT_COUNT = GROUP_ID % 3 + 2
INK = "#182733"
TEAL = "#006C71"
STYLES = getSampleStyleSheet()
STYLES["Title"].textColor = colors.HexColor(INK)
STYLES["Heading2"].textColor = colors.HexColor(TEAL)
STYLES["BodyText"].leading = 13
STYLES["Code"].fontSize = 7
STYLES["Code"].leading = 9
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .22, "figure.dpi": 130})


class Report:
    def __init__(self, title, metadata):
        self.title = title
        self.story = [Paragraph(title, STYLES["Title"])]
        self.paragraph(metadata)

    def heading(self, title):
        self.story.append(Paragraph(escape(title), STYLES["Heading2"]))

    def paragraph(self, text):
        self.story.extend([Paragraph(escape(str(text)), STYLES["BodyText"]), Spacer(1, 5)])

    def table(self, header, rows, widths=None):
        formatted = [[Paragraph(escape(str(cell)), STYLES["BodyText"]) for cell in row]
                     for row in [header, *list(rows)]]
        table = LongTable(formatted, colWidths=widths, repeatRows=1, hAlign="LEFT")
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DAEEEE")),
            ("LINEBELOW", (0, 0), (-1, 0), .7, colors.HexColor(TEAL)),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F0F5F7")]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 3.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ]))
        self.story.extend([table, Spacer(1, 8)])

    def image(self, path, width=490):
        item = Image(str(path))
        ratio = min(width / item.imageWidth, 510 / item.imageHeight)
        item.drawWidth, item.drawHeight = item.imageWidth * ratio, item.imageHeight * ratio
        self.story.extend([item, Spacer(1, 7)])

    def finish(self, name, source, screenshots):
        if screenshots:
            self.story.append(PageBreak())
            self.heading("Prayogshala execution evidence")
            for screenshot in screenshots:
                self.paragraph(Path(screenshot).name)
                self.image(screenshot)
        self.story.append(PageBreak())
        self.heading("Commented Python source")
        lines = (ROOT / source).read_text(encoding="utf-8").splitlines()
        for start in range(0, len(lines), 40):
            block = lines[start:start + 40]
            self.story.append(Preformatted("\n".join(
                f"{number:3}  {line}" for number, line in enumerate(block, start + 1)
            ), STYLES["Code"]))
        OUTPUT.mkdir(parents=True, exist_ok=True)

        def footer(canvas, doc):
            canvas.setFont("Helvetica", 8)
            canvas.setFillColor(colors.HexColor(TEAL))
            canvas.drawString(42, 23, name + "  /  Reinforcement learning")
            canvas.drawRightString(A4[0] - 42, 23, str(doc.page))

        path = OUTPUT / f"{name}.pdf"
        SimpleDocTemplate(str(path), pagesize=A4, topMargin=38, bottomMargin=37,
                          leftMargin=42, rightMargin=42, title=self.title).build(
                              self.story, onFirstPage=footer, onLaterPages=footer)
        print(f"Report saved to {path}")
        return path


def save_plot(fig, path):
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def metadata(path, lab, timestamp, vm_id):
    run = "Prayogshala" if lab else "Execution"
    fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
    return (f"{run} | {timestamp} | VM ID {vm_id}. "
            f"Python {platform.python_version()}, NumPy {np.__version__}, "
            f"pandas {pd.__version__}, {platform.system()} {platform.release()}. "
            f"Input {path.name}, SHA-256 {fingerprint}.")


def mab_report(path, context, screenshots=()):
    rows, edges, categories, arms, results = mab.experiment(path, RANDOM_SEED, AMOUNT_CLUSTERS)
    report = Report("Adaptive credit card fraud investigation", metadata(path, *context))
    report.heading("Formulation and data preparation")
    report.paragraph(
        "An action schedules one investigation in an amount and merchant segment. Its reward is "
        "the sampled transaction's fraud label (1 for fraud, 0 otherwise). Sampling uniformly with "
        "replacement preserves each arm's reward distribution. Pulls do not change the next "
        "decision environment, so there is no evolving state to model. The fixed budget is 50,000 investigations."
    )
    report.paragraph(
        f"L = {len(edges)-1}, M = {len(categories)}, valid arms = {len(arms)} "
        f"of {(len(edges)-1)*len(categories)}. The CSV reader loads amt, category and is_fraud only. "
        "Categories are ordered lexicographically and coded from zero. Arm index equals "
        "cluster index times M plus category code. Empty combinations are excluded without renumbering. "
        "Empirical fraud probability is fraud count divided by transaction count and is reserved for evaluation."
    )
    report.table(["Cluster", "Amount range"], [
        [index, f"{'[' if not index else '('}{left:.10g}, {right:.10g}]"]
        for index, (left, right) in enumerate(zip(edges, edges[1:]))])
    report.heading("First ten processed rows")
    report.table(list(rows.columns.str.replace("_", " ")), rows.itertuples(index=False, name=None),
                 [100, 86, 142, 65, 65])
    report.heading("All valid arms")
    report.table(["Arm", "Cluster", "Merchant category", "Transactions", "Frauds", "Fraud probability"], [
        [arm, row.cluster, row.category, row.rows, row.frauds, f"{row.mu:.7f}"]
        for arm, row in arms.iterrows()], [40, 53, 146, 81, 54, 90])
    report.heading("Policies and random streams")
    report.paragraph(
        "Random samples uniformly on every round. The other configurations pull each valid arm once "
        "in a random order within the budget. Greedy maximizes the current estimate. Epsilon-Greedy "
        "draws a uniform arm with probability epsilon and otherwise acts greedily. UCB maximizes "
        "Q(k) + c sqrt(ln(t) / N(k)) at one-based round t using counts before the pull. Each run starts "
        "with zero estimates and counts, and maximizer ties are broken uniformly. After a pull, "
        "increment the selected count and add (reward - estimate) / count to its estimate."
    )
    report.paragraph(
        f"Both legacy generators are seeded with {RANDOM_SEED}. Five runs per configuration use "
        "NumPy default_rng seed sequences (seed, configuration index, run index, stream), with "
        "zero-based indices in table order and stream 0 for environment and 1 for actions. "
        "Reward is the sum of fraud labels. Pseudo-regret sums the difference between the best "
        "empirical arm probability and the selected arm probability on every pull."
    )
    report.heading("Final outcomes averaged across five runs")
    final = [[label, f"{curves[0,-1]:.1f}", f"{curves[1,-1]:.2f}", f"{curves[2,-1]:.2f}"]
             for label, (curves, _, _) in results.items()]
    report.table(["Configuration", "Frauds discovered", "Pseudo-regret", "Optimal pulls (%)"], final)
    report.heading("Representative iteration outputs")
    report.table(["Configuration", "Round", "Mean reward", "Mean regret"], [
        [label, step, f"{curves[0,step-1]:.1f}", f"{curves[1,step-1]:.2f}"]
        for label, (curves, _, _) in results.items() for step in (len(arms), 1000, 10000)])
    winners = [max(results, key=lambda key: results[key][0][0,-1]),
               min(results, key=lambda key: results[key][0][1,-1]),
               max(results, key=lambda key: results[key][0][2,-1])]
    optimal = arms[arms.mu == arms.mu.max()]
    report.heading("Comparative analysis")
    report.paragraph(
        f"Optimal arms are {', '.join(map(str, optimal.index))} at probability {optimal.mu.iloc[0]:.5f}. "
        f"{winners[0]} discovered the most frauds in these runs. {winners[1]} had the lowest "
        f"pseudo-regret, and {winners[2]} allocated the largest share of investigations to optimal "
        "segments. The reward ranking can differ from the regret ranking because rewards are sampled."
    )
    report.paragraph(
        "The best empirical rates may come from small segments. "
        + "; ".join(f"Arm {arm} has {row.frauds} frauds among {row.rows} rows"
                    for arm, row in optimal.iterrows())
        + ". The results describe investigations sampled from this file."
    )
    epsilon = [f"{label} {results[label][0][2,-1]:.2f}%"
               for label, strategy, _ in mab.CONFIGS if strategy == "epsilon"]
    report.paragraph(
        "The optimal-pull shares across epsilon settings were " + ", ".join(epsilon) + ". "
        "More uniform exploration helps recover from unlucky early pulls but continues spending budget "
        "across all segments. Rare fraud makes a single zero reward weak evidence. Greedy can lock onto "
        "an arm that happens to produce an early positive reward while other estimates stay at zero."
    )
    report.paragraph(
        f"UCB with c=2 incurred {results['UCB c=2'][0][1,-1]:.2f} mean regret versus "
        f"{results['UCB c=0.5'][0][1,-1]:.2f} for c=0.5. A larger bonus encourages investigations "
        "of arms with fewer observations. Under changing fraud rates, Random keeps sampling every arm, "
        "Greedy may remain locked in, Epsilon-Greedy still samples alternatives, and UCB's large "
        "historical counts may inhibit revisits. Cumulative sample averages react slowly for both "
        "estimation-based exploration methods, so recency weighting or restarts could improve adaptation."
    )
    with TemporaryDirectory() as temporary:
        chart = Path(temporary) / "mab.png"
        fig, axes = plt.subplots(2, 1, figsize=(8.0, 6.7), sharex=True, layout="constrained")
        rounds = np.arange(1, mab.ROUNDS + 1)
        for label, (curves, _, _) in results.items():
            for index, ax in enumerate(axes):
                ax.plot(rounds, curves[index], label=label, linewidth=1.5)
        axes[0].set(ylabel="Mean cumulative reward", title="Fraud discoveries")
        axes[1].set(xlabel="Investigation round", ylabel="Mean cumulative pseudo-regret",
                    title="Opportunity cost")
        axes[0].legend(ncol=2, fontsize=8)
        save_plot(fig, chart)
        report.story.append(PageBreak())
        report.heading("Learning curves")
        report.image(chart)
        print(rows.to_string(index=False))
        print(arms.to_string())
        print(pd.DataFrame(final, columns=["Configuration", "Reward", "Regret", "Optimal %"]).to_string(index=False))
        return report.finish("MAB", "mab.py", screenshots)


def dp_report(path, context, screenshots=()):
    report = Report("Optimal inventory management", metadata(path, *context))
    report.heading("Demand history and finite-horizon model")
    report.paragraph(
        "The CSV fields ProductName, OrderItemQuantity and PerUnitPrice supply product, demand "
        "and unit cost. OrderDate supplies the calendar month. All available historical rows are "
        "pooled by calendar month across years to construct a seasonal 12-month planning profile. "
        "Demand is the sum of order quantities and cost is the unweighted mean of row-level unit "
        "prices. Months without a product record receive zero demand and the product's historical "
        "mean price, with the file-wide mean as fallback. "
        f"Group ID {GROUP_ID} sets the product count to ({GROUP_ID} mod 3) + 2 = {PRODUCT_COUNT}. "
        "The products are sampled from the sorted catalog using the group ID as the random seed. "
        "Capacities and budgets are independent."
    )
    report.paragraph(
        "State (month, opening stock) uses months 1 to 12 and stock 0 to capacity in steps of delta. "
        "A feasible order is a grid multiple from zero to the smaller of the order limit and "
        "unused capacity. The order arrives before demand is drawn. The next stock is the positive "
        "part of available stock minus demand. The positive part of the opposite difference is lost "
        "demand. The reward is the negative sum of purchase cost, holding cost at 5% of the unit "
        "price, and shortage cost at twice the unit price. Month 13 is terminal with zero value "
        "for every stock level. Gamma equals one and leftover stock has zero salvage value."
    )
    report.paragraph(
        "Capacity starts at twice maximum monthly demand, and the order limit at the ceiling of "
        "75% of mean monthly demand. Both are floored to grid multiples. Delta starts at 10 units "
        "and is reduced when needed to keep both bounds positive. Initial stock is 50% of mean "
        "demand rounded to the nearest grid point. Demand is rounded the same way, with half ties "
        "rounded up. Outcomes use 0.8, 1.0 and 1.2 times grid nominal demand with probabilities "
        "0.2, 0.6 and 0.2. Duplicate demands are pooled. Duplicate successor states use combined "
        "probabilities and conditional expected rewards."
    )
    report.heading("Hand-worked transition checks")
    report.paragraph(
        "At unit price 100, holding cost is 5 and shortage cost is 200. For opening stock 50 "
        "and order 80, the first three rows have probabilities 0.2, 0.6 and 0.2. The expected "
        "immediate reward is -8460. The final row verifies the zero-order, zero-demand case. "
        "The outcome routine matches all four hand calculations."
    )
    report.table(["Opening", "Order", "Demand", "Next stock", "Unmet", "Cost"], dp.verify_examples())
    report.heading("Bellman updates and comparison metrics")
    report.paragraph(
        "Each VI sweep computes max over feasible orders of the expected immediate reward plus "
        "next-month value. PI begins with zero orders everywhere and alternates synchronous policy "
        "evaluation and greedy improvement. Every synchronous sweep uses preceding-sweep values. "
        "VI starts at zero, PI carries the evaluated value function into each new evaluation, and "
        "both retain zero terminal values. Sweeps stop when maximum change is below 0.001. PI "
        "stops when improvement changes zero states. Both choose the smallest order on numerical "
        "ties. Runtime covers solvers with existing model arrays. Action backups count each feasible "
        "state-action expectation in optimization and improvement, and only policy actions in evaluation."
    )
    report.paragraph(
        f"Both legacy random generators use {RANDOM_SEED}. For zero-based product index j, "
        f"environment seed is (seed, j, 0) and evaluation seed is (seed, j, 1). The same "
        f"{dp.TRAJECTORIES} demand paths are used for both policies. Fulfillment divides total units "
        "fulfilled by total demand across paths and is N/A for zero demand."
    )
    configs = dp.prepare(path, RANDOM_SEED, PRODUCT_COUNT)
    with TemporaryDirectory() as temporary:
        for index, (product, (demand, prices, missing)) in enumerate(configs.items()):
            env = dp.Inventory(demand, prices, (RANDOM_SEED, index, 0))
            model = dp.compile_model(env)
            results = {method: dp.solve(model, method) for method in ("VI", "PI")}
            vi, pi = results["VI"], results["PI"]
            reference = np.zeros_like(vi["values"])
            for month in range(dp.MONTHS, 0, -1):
                for opening in env.grid:
                    state = month, opening
                    reference[month - 1, opening // env.delta] = max(
                        sum(prob * (reward + reference[target[0] - 1, target[1] // env.delta])
                            for target, prob, reward in env.model(state, action))
                        for action in env.get_valid_actions(state))
            for result in results.values():
                np.testing.assert_allclose(result["values"], reference, atol=dp.THETA, rtol=0)
            paths = dp.trajectories(env, (RANDOM_SEED, index, 1))
            evaluation = {name: dp.evaluate(env, result["policy"], paths)
                          for name, result in results.items()}
            initial = env.initial // env.delta
            report.story.append(PageBreak())
            report.heading(product)
            report.paragraph(
                f"Raw capacity {2 * max(demand)}, initial stock {np.mean(demand)/2:.2f}, "
                f"raw order limit {int(np.ceil(.75*np.mean(demand)))}. Grid capacity {env.capacity}, "
                f"initial stock {env.initial}, maximum order {env.limit}, delta {env.delta}, "
                f"{len(env.grid)} inventory levels and {12*len(env.grid)} nonterminal states."
            )
            report.table(["Month", "Raw demand", "Grid demand", "Cost/unit", "Demand distribution"], [
                [month, raw, nominal, f"{price:.2f}" + (" (filled)" if fill else ""),
                 ", ".join(f"{size} ({p:g})" for size, p in dist.items())]
                for month, (raw, nominal, price, fill, dist) in enumerate(zip(
                    demand, env.nominal, prices, missing, env.distributions), 1)])
            print(product, "C", env.capacity, "initial", env.initial,
                  "limit", env.limit, "delta", env.delta)
            print("Month | Demand | Grid demand | Unit price | Scenarios")
            for month in range(dp.MONTHS):
                print(month + 1, demand[month], env.nominal[month],
                      round(prices[month], 2), env.distributions[month])
            stats = []
            for method, result in results.items():
                stats.append([method, len(result["changes"]), len(result["improvements"]) or "-",
                              result["backups"], f"{result['seconds']*1000:.3f}",
                              f"{result['changes'][-1]:.4g}", f"{result['values'][0,initial]:,.2f}"])
            report.heading("Solver metrics and paired 12-month simulation")
            report.table(["Method", "Sweeps", "PI rounds", "Backups", "Solver ms",
                          "Final change", "Initial value"], stats)
            report.table(["Method", "Purchase", "Holding", "Shortage", "Total", "Unmet", "Fill %"], [
                [method, *[f"{value:,.2f}" if value is not None else "N/A" for value in metrics]]
                for method, metrics in evaluation.items()])
            print("Method | Sweeps | PI rounds | Backups | Solver ms | Final change | Initial value")
            for row in stats:
                print(*row, sep=" | ")
            for method, metrics in evaluation.items():
                print(method, "purchase, holding, shortage, total, unmet, fill %", metrics)
            report.heading("Representative iteration outputs")
            report.table(["Method", "Sweep", "Maximum value change", "Orders changed"], [
                ["VI", i+1, f"{vi['changes'][i]:.4f}", "-"]
                for i in sorted({0, 1, len(vi["changes"])-1})] + [
                ["PI", sweep, f"{pi['changes'][sweep-1]:.4f}", count]
                for sweep, count in pi["improvements"]])
            value_error = np.max(np.abs(vi["values"] - pi["values"]))
            differing = int(np.count_nonzero(vi["policy"] != pi["policy"]))
            faster = min(results, key=lambda name: results[name]["seconds"])
            cheaper = min(results, key=lambda name: results[name]["backups"])
            report.paragraph(
                f"VI and PI agree with independent backward induction within 0.001. Their maximum "
                f"value difference is {value_error:.3g}, with {differing} differing actions. "
                f"{faster} ran faster in this timing and {cheaper} used fewer action backups. "
                f"The first-month order at initial stock is {env.delta*vi['policy'][0,initial]}. "
                "Positive orders in quiet months can build stock ahead of demand peaks when the "
                "order limit constrains replenishment. Higher opening stock usually reduces necessary "
                "orders. Terminal-month decisions consider immediate costs and end-of-month holding."
            )
            report.heading("Optimal values and orders")
            chart = Path(temporary) / f"policy-{index}.png"
            fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.5), layout="constrained", sharex=True)
            for row_index, (method, result) in enumerate(results.items()):
                for column, matrix in enumerate((env.delta*result["policy"], result["values"][:-1])):
                    ax = axes[row_index, column]
                    rendered = ax.imshow(matrix.T, origin="lower", aspect="auto",
                                         extent=(.5, 12.5, -env.delta/2, env.capacity+env.delta/2),
                                         cmap=("cividis", "viridis")[column])
                    ax.grid(False)
                    ax.set(title=f"{method} {'order quantity' if column == 0 else 'state value'}",
                           ylabel="Opening inventory", xticks=range(1, 13))
                    if row_index == 1:
                        ax.set_xlabel("Month")
                    fig.colorbar(rendered, ax=ax, shrink=.85)
            save_plot(fig, chart)
            report.image(chart)
            report.table(["Month", "VI order at fixed stock", "PI order at fixed stock", "Optimal value"], [
                [month+1, env.delta*vi["policy"][month,initial], env.delta*pi["policy"][month,initial],
                 f"{vi['values'][month,initial]:,.2f}"] for month in range(dp.MONTHS)])
            convergence = Path(temporary) / f"convergence-{index}.png"
            fig, ax = plt.subplots(figsize=(8, 3.1), layout="constrained")
            for method, result in results.items():
                ax.plot(np.arange(1, len(result["changes"])+1), result["changes"], marker=".",
                        label=method)
            for sweep, _ in pi["improvements"]:
                ax.axvline(sweep, color="#DD8452", alpha=.25)
            ax.axhline(dp.THETA, linestyle="--", color="#333", label="Tolerance")
            ax.set(yscale="symlog", xlabel="Cumulative Bellman sweeps",
                   ylabel="Maximum absolute change", title="Convergence across Bellman sweeps")
            ax.legend()
            save_plot(fig, convergence)
            report.image(convergence)
            if index == 0:
                stressed = dp.Inventory(demand, prices, (RANDOM_SEED, index, 0), penalty=5)
                stress = dp.solve(dp.compile_model(stressed), "VI")
                difference = stressed.delta * (stress["policy"] - vi["policy"])
                stress_metrics = dp.evaluate(stressed, stress["policy"], paths)
                baseline_stress = dp.evaluate(stressed, vi["policy"], paths)
                report.heading("Sensitivity to a fivefold unit-price shortage penalty")
                report.paragraph(
                    f"Across the state grid, the new policy raises orders in {(difference>0).sum()} "
                    f"states, lowers them in {(difference<0).sum()} and preserves them in "
                    f"{(difference==0).sum()}. On the same paths, mean unmet demand moves from "
                    f"{evaluation['VI'][4]:.2f} to {stress_metrics[4]:.2f}. Under the higher "
                    f"penalty, the baseline policy costs {baseline_stress[3]:,.2f} per trajectory "
                    f"on average and the revised policy costs {stress_metrics[3]:,.2f}. "
                    "The revised solution trades extra purchasing and holding for lower expected "
                    "shortage costs where allowed by inventory and order bounds."
                )
        report.heading("Scalability and interpretation")
        report.paragraph(
            "Distinct orders can tie in expected value. An optimal policy may choose any maximizing "
            "order in each state. Reducing delta increases inventory levels roughly in proportion to "
            "C/delta and candidate orders to Xmax/delta. Holding raw bounds fixed, an all-action "
            "sweep grows roughly quadratically in 1/delta, while fixed-policy evaluation grows roughly "
            "linearly with inventory levels. The finite time dimension limits propagation to 12 months."
        )
        report.paragraph(
            "Shared warehouse capacity or a purchasing budget would couple product decisions. "
            "The joint state would need a stock level per product and possibly a remaining budget. "
            "An action would be a feasible vector of orders and transitions could enumerate joint "
            "demand scenarios. The resulting product of grid sizes and scenario combinations creates "
            "the curse of dimensionality. Dynamic programming needs transition probabilities and "
            "rewards to compute the expectations in its Bellman backups."
        )
        return report.finish("DP", "dp.py", screenshots)


def execution_context(lab=False):
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    try:
        machine_id = Path("/etc/machine-id").read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        if platform.system() != "Windows":
            raise
        machine_id = "Unavailable"
    print(f"Execution timestamp: {timestamp}\nVirtual Machine ID: {machine_id}", flush=True)
    return lab, timestamp, machine_id


def run_assignment(data_dir=ROOT, lab=False, *, mab_screenshots=(), dp_screenshots=()):
    context = execution_context(lab)
    data_dir = Path(data_dir)
    return (mab_report(data_dir / "fraudDataset.csv", context, mab_screenshots),
            dp_report(data_dir / "InventoryDataset.csv", context, dp_screenshots))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", action="store_true")
    parser.add_argument("--mab-screenshot", action="append", default=[])
    parser.add_argument("--dp-screenshot", action="append", default=[])
    args = parser.parse_args()
    run_assignment(lab=args.lab, mab_screenshots=args.mab_screenshot,
                   dp_screenshots=args.dp_screenshot)
