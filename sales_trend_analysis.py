"""Project 03: Customer Churn & Sales Trend Analysis — InternCircle Data Science & AI.

Generates a realistic simulated 2025 e-commerce order dataset (with clearly
documented assumptions), engineers calendar and customer retention features,
computes monthly MoM growth, category groupby summaries, month-by-category
pivot tables, Pareto (80/20) customer concentration, and churn-risk segments,
and saves five clean single-message charts at 150 dpi.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns


PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "ecommerce_orders.csv"
OUTPUT_DIR = PROJECT_DIR / "outputs"

# Colorblind-safe Okabe-Ito-inspired palette
BLUE = "#0072B2"
SKY = "#56B4E9"
ORANGE = "#E69F00"
VERMILION = "#D55E00"
PURPLE = "#CC79A7"
DARK_SLATE = "#1F2937"

WEEKDAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]


def configure_style() -> None:
    """Apply clean, readable, colorblind-safe chart defaults."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "text.parse_math": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CCCCCC",
            "axes.titleweight": "bold",
            "axes.titlesize": 12.5,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "grid.color": "#EAEAEA",
            "grid.linewidth": 0.7,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#DDDDDD",
        }
    )


def generate_ecommerce_orders(seed: int = 2025, n_orders: int = 2500, n_customers: int = 350) -> pd.DataFrame:
    """Create a realistic simulated 2025 e-commerce order table.

    Simulation assumptions:
    - 350 customers split into VIP (12%), Regular (58%), and Occasional/At-Risk (30%) tiers.
    - VIP customers place orders more frequently and spend ~1.9x more per order,
      producing a realistic Pareto revenue concentration.
    - A subset of Occasional/Regular customers cease ordering before Q4, creating
      observable recency-based churn risk by year-end (2025-12-31).
    - Monthly order probabilities include a post-holiday Q1 dip (Jan-Feb) and Q4
      holiday surge (Nov-Dec), with mild weekend order volume lift.
    """
    rng = np.random.default_rng(seed)

    customer_ids = np.array([f"CUST-{i:04d}" for i in range(1, n_customers + 1)])
    tiers = rng.choice(["VIP", "Regular", "Occasional"], size=n_customers, p=[0.12, 0.58, 0.30])

    # Assign per-customer order propensity & spend multiplier
    tier_freq = {"VIP": 5.2, "Regular": 1.4, "Occasional": 0.55}
    tier_spend_mult = {"VIP": 1.85, "Regular": 1.00, "Occasional": 0.75}
    cust_weights = np.array([tier_freq[t] for t in tiers], dtype=float)
    cust_weights /= cust_weights.sum()

    # Some Occasional and a few Regular customers churn earlier in the year (active cutoff)
    cust_max_day = np.full(n_customers, 365, dtype=int)
    for idx, t in enumerate(tiers):
        if t == "Occasional" and rng.random() < 0.55:
            cust_max_day[idx] = int(rng.integers(120, 260))
        elif t == "Regular" and rng.random() < 0.22:
            cust_max_day[idx] = int(rng.integers(150, 275))

    # Daily weights across 2025 (365 days): seasonal curve + weekend lift
    dates_2025 = pd.date_range("2025-01-01", "2025-12-31", freq="D")
    month_seasonality = {
        1: 0.72, 2: 0.66, 3: 0.85, 4: 0.90,
        5: 0.96, 6: 0.98, 7: 0.94, 8: 1.02,
        9: 1.06, 10: 1.14, 11: 1.42, 12: 1.55,
    }
    day_weights = np.array(
        [
            month_seasonality[d.month] * (1.14 if d.dayofweek >= 4 else 0.95)
            for d in dates_2025
        ],
        dtype=float,
    )

    categories = ["Electronics", "Home & Kitchen", "Fashion", "Sports & Fitness", "Books"]
    cat_probs = [0.22, 0.21, 0.29, 0.14, 0.14]
    cat_gamma_params = {
        "Electronics": (2.6, 68.0),
        "Home & Kitchen": (2.3, 48.0),
        "Sports & Fitness": (2.2, 42.0),
        "Fashion": (2.0, 36.0),
        "Books": (1.9, 16.5),
    }

    chosen_cust_idx = rng.choice(n_customers, size=n_orders, p=cust_weights)
    order_dates = []
    chosen_cats = []
    amounts = []

    for c_idx in chosen_cust_idx:
        max_d = cust_max_day[c_idx]
        valid_w = day_weights[:max_d]
        valid_w = valid_w / valid_w.sum()
        day_offset = int(rng.choice(max_d, p=valid_w))
        dt = dates_2025[day_offset]
        order_dates.append(dt)

        cat = str(rng.choice(categories, p=cat_probs))
        chosen_cats.append(cat)

        shape_k, scale_theta = cat_gamma_params[cat]
        # Slight Q4 ticket bump (+8%) and customer tier multiplier
        q4_mult = 1.08 if dt.month in (11, 12) else 1.0
        amt = float(rng.gamma(shape_k, scale_theta) * tier_spend_mult[tiers[c_idx]] * q4_mult)
        amounts.append(round(max(8.50, amt), 2))

    df = pd.DataFrame(
        {
            "order_id": [f"ORD-{10001 + i}" for i in range(n_orders)],
            "order_date": pd.to_datetime(order_dates),
            "customer_id": customer_ids[chosen_cust_idx],
            "category": chosen_cats,
            "amount": amounts,
        }
    )
    df = df.sort_values("order_date").reset_index(drop=True)
    df["order_id"] = [f"ORD-{10001 + i}" for i in range(n_orders)]
    return df


def load_or_create_data() -> pd.DataFrame:
    """Load local CSV if present; otherwise generate and persist it."""
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
    else:
        df = generate_ecommerce_orders()
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(DATA_PATH, index=False)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Convert order_date and extract month, weekday, and quarter columns."""
    out = df.copy()
    out["order_date"] = pd.to_datetime(out["order_date"])
    out["month"] = out["order_date"].dt.to_period("M")
    out["month_label"] = out["order_date"].dt.strftime("%b")
    out["weekday"] = pd.Categorical(
        out["order_date"].dt.day_name(),
        categories=WEEKDAY_ORDER,
        ordered=True,
    )
    out["quarter"] = out["order_date"].dt.to_period("Q").astype(str)
    return out


def compute_analysis_tables(df: pd.DataFrame) -> dict:
    """Compute monthly trends, category aggregations, pivot table, Pareto, and churn risk."""
    monthly = df.groupby("month", observed=True)["amount"].agg(
        revenue="sum",
        orders="count",
        avg_order_value="mean",
    )
    monthly["mom_growth_pct"] = monthly["revenue"].pct_change() * 100

    by_category = (
        df.groupby("category", observed=True)["amount"]
        .agg(total_revenue="sum", avg_order_value="mean", order_count="count")
        .sort_values("total_revenue", ascending=False)
    )
    by_category["revenue_share_pct"] = by_category["total_revenue"] / by_category["total_revenue"].sum() * 100

    month_cat_pivot = pd.pivot_table(
        df,
        values="amount",
        index="month",
        columns="category",
        aggfunc="sum",
        fill_value=0.0,
    )
    # Order columns by total category revenue descending
    month_cat_pivot = month_cat_pivot[by_category.index.tolist()]

    by_weekday = df.groupby("weekday", observed=True)["amount"].agg(
        total_revenue="sum",
        order_count="count",
        avg_order_value="mean",
    )

    reference_date = df["order_date"].max()
    customer_summary = (
        df.groupby("customer_id", observed=True)
        .agg(
            total_spend=("amount", "sum"),
            order_count=("order_id", "count"),
            avg_order_value=("amount", "mean"),
            last_order_date=("order_date", "max"),
        )
        .sort_values("total_spend", ascending=False)
    )
    customer_summary["recency_days"] = (reference_date - customer_summary["last_order_date"]).dt.days
    customer_summary["cum_revenue_pct"] = (
        customer_summary["total_spend"].cumsum() / customer_summary["total_spend"].sum() * 100
    )
    customer_summary["cum_customer_pct"] = (
        np.arange(1, len(customer_summary) + 1) / len(customer_summary) * 100
    )

    def classify_churn_risk(days: int) -> str:
        if days <= 60:
            return "Active (0-60d)"
        if days <= 120:
            return "At-Risk (61-120d)"
        return "Churned (>120d)"

    customer_summary["retention_segment"] = customer_summary["recency_days"].apply(classify_churn_risk)
    segment_order = ["Active (0-60d)", "At-Risk (61-120d)", "Churned (>120d)"]
    churn_summary = (
        customer_summary.groupby("retention_segment", observed=True)
        .agg(
            customers=("total_spend", "count"),
            total_revenue=("total_spend", "sum"),
            avg_spend=("total_spend", "mean"),
            avg_orders=("order_count", "mean"),
        )
        .reindex(segment_order)
    )
    churn_summary["customer_share_pct"] = churn_summary["customers"] / churn_summary["customers"].sum() * 100
    churn_summary["revenue_share_pct"] = churn_summary["total_revenue"] / churn_summary["total_revenue"].sum() * 100

    n_cust = len(customer_summary)
    top_10_n = max(1, round(n_cust * 0.10))
    top_20_n = max(1, round(n_cust * 0.20))
    top_10_share = customer_summary.head(top_10_n)["total_spend"].sum() / customer_summary["total_spend"].sum() * 100
    top_20_share = customer_summary.head(top_20_n)["total_spend"].sum() / customer_summary["total_spend"].sum() * 100

    # High-value churn/at-risk customers (top 25% by spend who are At-Risk or Churned)
    high_value_cutoff = customer_summary["total_spend"].quantile(0.75)
    hv_inactive = customer_summary[
        (customer_summary["total_spend"] >= high_value_cutoff)
        & (customer_summary["retention_segment"] != "Active (0-60d)")
    ]

    return {
        "monthly": monthly,
        "by_category": by_category,
        "month_cat_pivot": month_cat_pivot,
        "by_weekday": by_weekday,
        "customer_summary": customer_summary,
        "churn_summary": churn_summary,
        "top_10_n": top_10_n,
        "top_20_n": top_20_n,
        "top_10_share": top_10_share,
        "top_20_share": top_20_share,
        "hv_inactive": hv_inactive,
        "high_value_cutoff": high_value_cutoff,
    }


def plot_monthly_revenue(monthly: pd.DataFrame, out_path: Path) -> None:
    """Line chart of monthly revenue highlighting best and worst months."""
    fig, ax = plt.subplots(figsize=(9.5, 5))
    x_labels = [p.strftime("%b") for p in monthly.index]
    y_vals = monthly["revenue"].values

    ax.plot(x_labels, y_vals, color=BLUE, marker="o", linewidth=2.4, markersize=7, zorder=3)
    ax.fill_between(range(len(x_labels)), y_vals, color=SKY, alpha=0.16, zorder=2)

    best_idx = int(np.argmax(y_vals))
    worst_idx = int(np.argmin(y_vals))

    ax.scatter([best_idx], [y_vals[best_idx]], color=BLUE, s=130, zorder=5, edgecolor="white", linewidth=1.8)
    ax.scatter([worst_idx], [y_vals[worst_idx]], color=VERMILION, s=130, zorder=5, edgecolor="white", linewidth=1.8)

    ax.annotate(
        f"Best: {x_labels[best_idx]}\n${y_vals[best_idx]:,.0f}",
        xy=(best_idx, y_vals[best_idx]),
        xytext=(best_idx - 1.6, y_vals[best_idx] * 0.96),
        arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 1.3},
        fontsize=9.5,
        fontweight="bold",
        color=BLUE,
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": BLUE, "alpha": 0.92},
    )
    ax.annotate(
        f"Worst: {x_labels[worst_idx]}\n${y_vals[worst_idx]:,.0f}",
        xy=(worst_idx, y_vals[worst_idx]),
        xytext=(worst_idx + 0.6, y_vals[worst_idx] * 0.72),
        arrowprops={"arrowstyle": "->", "color": VERMILION, "lw": 1.3},
        fontsize=9.5,
        fontweight="bold",
        color=VERMILION,
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": VERMILION, "alpha": 0.92},
    )

    ax.set_ylim(0, max(y_vals) * 1.15)
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax.set(
        title=f"Monthly Revenue Peaked in {x_labels[best_idx]} (${y_vals[best_idx]:,.0f}) After a {x_labels[worst_idx]} Low (${y_vals[worst_idx]:,.0f})",
        xlabel="Month (2025)",
        ylabel="Total Revenue (USD)",
    )
    sns.despine(ax=ax)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_category_revenue(by_category: pd.DataFrame, out_path: Path) -> None:
    """Zero-anchored horizontal bar chart comparing category revenue."""
    fig, ax = plt.subplots(figsize=(9, 4.8))
    cats = by_category.index.tolist()[::-1]
    revs = by_category["total_revenue"].values[::-1]
    counts = by_category["order_count"].values[::-1]
    aovs = by_category["avg_order_value"].values[::-1]

    colors = [SKY, SKY, SKY, ORANGE, BLUE]
    bars = ax.barh(cats, revs, color=colors, edgecolor="white", height=0.62)

    for bar, cnt, aov in zip(bars, counts, aovs):
        w = bar.get_width()
        ax.text(
            w + max(revs) * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"${w:,.0f}  ({cnt} orders, ${aov:.0f} avg)",
            va="center",
            fontsize=9,
            color=DARK_SLATE,
        )

    ax.set_xlim(0, max(revs) * 1.36)
    ax.axvline(0, color="#444444", linewidth=1.0)
    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    top_cat = by_category.index[0]
    top_share = by_category["revenue_share_pct"].iloc[0]
    ax.set(
        title=f"{top_cat} Leads All Categories, Generating {top_share:.1f}% of Total Revenue",
        xlabel="Total Revenue (USD)",
        ylabel="Product Category",
    )
    sns.despine(ax=ax)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_month_category_heatmap(pivot: pd.DataFrame, out_path: Path) -> None:
    """Annotated heatmap of the month-by-category revenue pivot table."""
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    display_pivot = pivot.copy()
    display_pivot.index = [p.strftime("%b %Y") for p in display_pivot.index]

    sns.heatmap(
        display_pivot / 1000.0,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        linewidths=0.6,
        linecolor="white",
        cbar_kws={"label": "Revenue ($ Thousands USD)"},
        ax=ax,
    )
    ax.set_title("Q4 Surge Is Driven Primarily by Electronics and Home & Kitchen ($K)", pad=12)
    ax.set_xlabel("Category")
    ax.set_ylabel("Month")
    ax.tick_params(axis="x", rotation=15)
    ax.tick_params(axis="y", rotation=0)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_pareto_curve(tables: dict, out_path: Path) -> None:
    """Pareto concentration curve showing top 10% and top 20% customer revenue share."""
    cs = tables["customer_summary"]
    top_10_share = tables["top_10_share"]
    top_20_share = tables["top_20_share"]

    fig, ax = plt.subplots(figsize=(8.8, 5))
    x = np.concatenate([[0.0], cs["cum_customer_pct"].values])
    y = np.concatenate([[0.0], cs["cum_revenue_pct"].values])

    ax.plot(x, y, color=BLUE, linewidth=2.5, label="Cumulative Revenue Curve")
    ax.plot([0, 100], [0, 100], color="#999999", linestyle=":", linewidth=1.4, label="Equal Spend Baseline")

    ax.scatter([10, 20], [top_10_share, top_20_share], color=[VERMILION, ORANGE], s=85, zorder=5)
    ax.axvline(10, color=VERMILION, linestyle="--", linewidth=1.2, alpha=0.8)
    ax.axvline(20, color=ORANGE, linestyle="--", linewidth=1.2, alpha=0.8)

    ax.annotate(
        f"Top 10% customers\n= {top_10_share:.1f}% of revenue",
        xy=(10, top_10_share),
        xytext=(24, top_10_share - 12),
        arrowprops={"arrowstyle": "->", "color": VERMILION, "lw": 1.3},
        fontsize=9.5,
        fontweight="bold",
        color=VERMILION,
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": VERMILION},
    )
    ax.annotate(
        f"Top 20% customers\n= {top_20_share:.1f}% of revenue",
        xy=(20, top_20_share),
        xytext=(38, top_20_share - 8),
        arrowprops={"arrowstyle": "->", "color": ORANGE, "lw": 1.3},
        fontsize=9.5,
        fontweight="bold",
        color="#B45309",
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": ORANGE},
    )

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 105)
    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:.0f}%"))
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:.0f}%"))
    ax.set(
        title=f"Top 10% of Customers Generate {top_10_share:.1f}% of Revenue (Top 20% = {top_20_share:.1f}%)",
        xlabel="Cumulative Share of Customers (Sorted by Spend)",
        ylabel="Cumulative Share of Total Revenue",
    )
    ax.legend(loc="lower right")
    sns.despine(ax=ax)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_churn_segments(churn_summary: pd.DataFrame, out_path: Path) -> None:
    """Zero-anchored bar chart showing customer count and revenue across retention segments."""
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    segments = churn_summary.index.tolist()
    cust_counts = churn_summary["customers"].values
    rev_shares = churn_summary["revenue_share_pct"].values
    revs = churn_summary["total_revenue"].values

    colors = [BLUE, ORANGE, VERMILION]
    bars = ax.bar(segments, cust_counts, color=colors, width=0.52, edgecolor="white")

    for bar, cnt, r_val, r_sh in zip(bars, cust_counts, revs, rev_shares):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + max(cust_counts) * 0.025,
            f"{cnt} customers\n(${r_val:,.0f} | {r_sh:.1f}% rev)",
            ha="center",
            va="bottom",
            fontsize=9,
            color=DARK_SLATE,
        )

    ax.set_ylim(0, max(cust_counts) * 1.24)
    ax.axhline(0, color="#444444", linewidth=1.0)
    at_risk_plus_churned = cust_counts[1] + cust_counts[2]
    pct_inactive = (churn_summary["customer_share_pct"].iloc[1] + churn_summary["customer_share_pct"].iloc[2])
    ax.set(
        title=f"{at_risk_plus_churned} Customers ({pct_inactive:.1f}%) Are At-Risk or Churned (>60 Days Inactive)",
        xlabel="Retention Status (Recency Relative to Dec 31, 2025)",
        ylabel="Number of Customers",
    )
    sns.despine(ax=ax)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    configure_style()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    raw = load_or_create_data()
    print("=== DATA HYGIENE CHECK ===")
    print("Shape:", raw.shape)
    print("Missing values:", raw.isna().sum().to_dict())
    print("Duplicate rows:", int(raw.duplicated().sum()))
    print("Unique order_ids:", raw["order_id"].nunique(), "| Unique customers:", raw["customer_id"].nunique())

    orders = engineer_features(raw)
    tables = compute_analysis_tables(orders)

    total_rev = orders["amount"].sum()
    print(f"\nTotal 2025 Revenue: ${total_rev:,.2f} across {len(orders)} orders (AOV: ${orders['amount'].mean():.2f})")

    monthly = tables["monthly"]
    print("\n=== MONTHLY REVENUE & MoM GROWTH (%) ===")
    print(monthly.round({"revenue": 2, "avg_order_value": 2, "mom_growth_pct": 1}).to_string())
    print(f"Best month: {monthly['revenue'].idxmax()} (${monthly['revenue'].max():,.2f})")
    print(f"Worst month: {monthly['revenue'].idxmin()} (${monthly['revenue'].min():,.2f})")

    print("\n=== CATEGORY SUMMARY ===")
    print(tables["by_category"].round(2).to_string())

    print("\n=== MONTH x CATEGORY PIVOT TABLE ===")
    print(tables["month_cat_pivot"].round(0).to_string())

    print("\n=== WEEKDAY SUMMARY ===")
    print(tables["by_weekday"].round(2).to_string())

    print("\n=== PARETO & CHURN SUMMARY ===")
    print(f"Top 10% ({tables['top_10_n']} customers) share: {tables['top_10_share']:.2f}%")
    print(f"Top 20% ({tables['top_20_n']} customers) share: {tables['top_20_share']:.2f}%")
    print(tables["churn_summary"].round(2).to_string())
    print(
        f"High-value (>=${tables['high_value_cutoff']:,.2f}) At-Risk/Churned customers: "
        f"{len(tables['hv_inactive'])} representing ${tables['hv_inactive']['total_spend'].sum():,.2f} historical spend"
    )

    plot_monthly_revenue(monthly, OUTPUT_DIR / "01_monthly_revenue_trend.png")
    plot_category_revenue(tables["by_category"], OUTPUT_DIR / "02_category_revenue_barchart.png")
    plot_month_category_heatmap(tables["month_cat_pivot"], OUTPUT_DIR / "03_monthly_category_pivot_heatmap.png")
    plot_pareto_curve(tables, OUTPUT_DIR / "04_pareto_top_customers.png")
    plot_churn_segments(tables["churn_summary"], OUTPUT_DIR / "05_customer_churn_risk_segments.png")
    print("\nSaved all 5 charts to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
