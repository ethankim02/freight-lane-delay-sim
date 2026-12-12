"""README figures, drawn only from the CSVs in results/ (so they can be redrawn without the raw data)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# fixed categorical order (validated: adjacent-pair CVD separation, light surface)
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
CAUSE_COLORS = {"carrier": BLUE, "seller": ORANGE, "promise": AQUA, "approval": YELLOW}
CAUSE_NAMES = {"carrier": "Carrier slower than lane norm", "seller": "Seller handed off late",
               "promise": "Promise tighter than plan", "approval": "Slow payment approval"}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "figure.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False,
})


def _save(fig, out: Path, name: str) -> None:
    fig.savefig(out / name)
    plt.close(fig)


def late_days_by_lane(res: Path, out: Path, top: int = 12) -> None:
    d = pd.read_csv(res / "late_days_by_cause_lane.csv").query("shipments >= 1000")
    d = d.nlargest(top, "late_days_per_100").iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    left = pd.Series(0.0, index=d.index)
    d = d.assign(other=d["promise"] + d["approval"])
    for c, color, name in (("carrier", BLUE, CAUSE_NAMES["carrier"]), ("seller", ORANGE, CAUSE_NAMES["seller"]),
                           ("other", AQUA, "Other: tight promise, slow approval")):
        w = d[c] * d["late_days_per_100"]
        ax.barh(d["lane"], w, left=left, color=color, label=name, height=0.7, edgecolor="white", linewidth=1)
        left += w
    for y, (v, r) in enumerate(zip(d["late_days_per_100"], d["late_rate"])):
        ax.text(v + 2, y, f"{v:.0f}  ({r:.0%} late)", va="center", fontsize=8.5, color=INK)
    ax.set_xlabel("Late days per 100 shipments")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, left.max() * 1.25)
    ax.set_title("Late days per 100 shipments, lanes with 1,000+ shipments (benchmark: lane median transit)")
    ax.legend(loc="lower right", fontsize=8.5)
    _save(fig, out, "late_days_by_lane.png")


def transit_index(res: Path, out: Path) -> None:
    d = pd.read_csv(res / "transit_index.csv")
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.axhline(1, color=INK2, linewidth=1, linestyle=(0, (2, 2)))
    ax.plot(d["month"], d["index_vs_2017"], color=BLUE, linewidth=2, marker="o", markersize=4)
    for m, label, dy in (("2017-11", "Black Friday (Nov)", 12), ("2018-03", "Feb-Mar slowdown", 9)):
        if m in set(d["month"]):
            v = d.loc[d["month"] == m, "index_vs_2017"].iloc[0]
            ax.annotate(label, (m, v), xytext=(0, dy), textcoords="offset points", ha="right",
                        fontsize=8.5, color=INK, arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8})
    ax.set_ylim(top=d["index_vs_2017"].max() * 1.15)
    ax.set_ylabel("Transit time vs avg 2017 month")
    ax.set_title("Mix-adjusted carrier transit index (same lane, distance, weight, weekday)")
    ax.tick_params(axis="x", rotation=60, labelsize=8)
    ax.grid(axis="x", visible=False)
    _save(fig, out, "transit_index.png")


def promise(res: Path, out: Path) -> None:
    f = pd.read_csv(res / "promise_frontier.csv")
    m = pd.read_csv(res / "promise_monthly.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
    for rule, color in (("static lane quantile", BLUE), ("rolling lane quantile", ORANGE)):
        g = f[f["rule"] == rule]
        a.plot(g["mean_promise_d"], 100 * g["on_time"], color=color, marker="o", markersize=4,
               linewidth=2, label=rule.replace("lane quantile", "lane quantile rule"))
    o = f[f["rule"] == "Olist actual"].iloc[0]
    a.scatter([o["mean_promise_d"]], [100 * o["on_time"]], color=INK, s=50, zorder=5, label="Olist's promise")
    a.set_xlabel("Average promise (days)")
    a.set_ylabel("Delivered by promise (%)")
    a.set_title("2018 test frontier (hindsight)")
    a.legend(fontsize=8.5, loc="lower right")
    for col, color, name in (("olist_on_time", INK, "Olist"), ("static_on_time", BLUE, "static rule"),
                             ("rolling_on_time", ORANGE, "rolling rule")):
        b.plot(m["month"], 100 * m[col], color=color, marker="o", markersize=4, linewidth=2, label=name)
    b.set_ylabel("Delivered by promise (%)")
    b.set_title("By month, q chosen on 2017 validation")
    b.legend(fontsize=8.5, loc="lower left")
    b.grid(axis="x", visible=False)
    fig.tight_layout()
    _save(fig, out, "promise_tradeoff.png")


def reviews(res: Path, out: Path) -> None:
    d = pd.read_csv(res / "reviews_by_lateness.csv")
    buckets = list(dict.fromkeys(d["bucket"]))
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    w = 0.38
    for off, after, color, name in ((-w / 2, True, BLUE, "Review written after delivery"),
                                    (w / 2, False, ORANGE, "Review written before delivery")):
        g = d[(d["reviewed_after_delivery"] == after) & (d["shipments"] >= 30)].set_index("bucket")
        xs = [i + off for i, b in enumerate(buckets) if b in g.index]
        vals = [g.loc[b, "avg_review"] for b in buckets if b in g.index]
        ns = [g.loc[b, "shipments"] for b in buckets if b in g.index]
        ax.bar(xs, vals, width=w, color=color, label=name, edgecolor="white", linewidth=1)
        for x, v, n in zip(xs, vals, ns):
            ax.text(x, v + 0.07, f"{v:.1f}", ha="center", fontsize=8.5, color=INK)
            ax.text(x, 0.1, f"{n:,}", ha="center", fontsize=6.5, color="white", rotation=90, va="bottom")
    ax.set_xticks(range(len(buckets)), buckets, fontsize=8.5)
    ax.set_ylim(0, 5)
    ax.set_ylabel("Average review (1-5)")
    ax.set_title("Review score by delivery vs promise date (groups under 30 reviews hidden)")
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(axis="x", visible=False)
    _save(fig, out, "reviews_by_lateness.png")


def sourcing(res: Path, out: Path) -> None:
    d = pd.read_csv(res / "sourcing_options.csv")
    dests = d.groupby("dest").size().sort_values(ascending=False).index
    widths = d.groupby("dest").size().reindex(dests).clip(lower=2).tolist()
    fig, axes = plt.subplots(1, len(dests), figsize=(2.6 + 0.62 * sum(widths), 3.8), sharey=True,
                             gridspec_kw={"width_ratios": widths})
    parts = (("freight", BLUE, "Freight"), ("safety_stock", ORANGE, "Safety stock"),
             ("in_transit", AQUA, "In-transit stock"), ("cycle_stock", YELLOW, "Cycle stock"))
    for ax, dest in zip(axes, dests):
        g = d[d["dest"] == dest].sort_values("cost_per_unit")
        annual = 365 * g["item_daily_demand"]
        bottom = pd.Series(0.0, index=g.index)
        for k, color, name in parts:
            v = g[f"cost_{k}"] / annual
            ax.bar(g["origin"], v, bottom=bottom, color=color, label=name, width=0.65,
                   edgecolor="white", linewidth=1)
            bottom += v
        ax.scatter(g["origin"], g["cost_per_unit_hindsight"], marker="_", s=260, color=INK, linewidth=2,
                   zorder=4, label="Total with stock that held 95% in 2018 (hindsight)")
        ax.set_title(f"Buyer in {dest}")
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("Source from")
    axes[0].set_ylabel("Landed logistics cost per unit (R$)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=8, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.02), frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    _save(fig, out, "sourcing_cost.png")


def safety_stock_check(res: Path, out: Path) -> None:
    d = pd.read_csv(res / "sourcing_options.csv")
    d["option"] = d["origin"] + ">" + d["dest"]
    d = d.sort_values("lead_time_mean_d")
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    y = range(len(d))
    ax.axvline(100 * d["item_csl"].iloc[0], color=INK2, linestyle=(0, (2, 2)), linewidth=1)
    cols = d[["cycle_service_normal", "cycle_service_empirical", "cycle_service_recent"]]
    ax.hlines(y, 100 * cols.min(axis=1), 100 * cols.max(axis=1), color=GRID, linewidth=2)
    for col, color, name in (("normal", ORANGE, "Normal formula, Jan-Nov 2017"), ("empirical", BLUE, "Empirical quantile, Jan-Nov 2017"),
                             ("recent", AQUA, "Empirical, Jul-Nov 2017 only")):
        ax.scatter(100 * d[f"cycle_service_{col}"], y, color=color, s=36, zorder=3, label=name,
                   edgecolor="white", linewidth=1)
    ax.set_yticks(list(y), d["option"] + "  (" + d["lead_time_mean_d"].round(0).astype(int).astype(str) + " d)")
    ax.set_xlabel("Order cycles with no stockout, replayed on Jan-Jun 2018 lead times (%)")
    ax.set_title("Did a 95% safety stock set on Jan-Nov 2017 hold in Jan-Jun 2018?")
    ax.legend(fontsize=8.5, loc="upper left", bbox_to_anchor=(0, -0.12), ncol=3)
    ax.grid(axis="y", visible=False)
    ax.text(0.01, 0.01, "Each lane sees about 26 weekly orders in the replay,\nso one lane's rate can move several points by chance.",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=7.5, color=INK2)
    _save(fig, out, "safety_stock_check.png")


def make_figures(res: Path, out: Path) -> None:
    out.mkdir(exist_ok=True)
    for f in (late_days_by_lane, transit_index, promise, reviews, sourcing, safety_stock_check):
        f(res, out)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    make_figures(root / "results", root / "figures")
