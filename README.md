# Project 03 — Customer Churn & Sales Trend Analysis

End-to-end e-commerce sales trend, category pivot, Pareto customer concentration, and recency-based churn risk analysis in Python, packaged with an executed Jupyter Notebook and a one-page executive business brief (Markdown + PDF).

> **Data Source Note:** Uses a **simulated** 2025 e-commerce dataset (`data/ecommerce_orders.csv`, `2,500` orders across `344` active purchasing customers) generated reproducibly with `np.random.default_rng(2025)`. All simulation assumptions (customer tier weights, Q4 holiday lift, category ticket sizes, and inactive recency cutoffs) are explicitly documented in the notebook and script so no private customer data is used.

---

## Project Structure

```text
project-03-sales-churn-analysis/
├── data/
│   └── ecommerce_orders.csv                     # Simulated 2025 order dataset (2,500 rows)
├── outputs/
│   ├── 01_monthly_revenue_trend.png             # Monthly revenue line chart (best & worst marked)
│   ├── 02_category_revenue_barchart.png         # Category revenue comparison (zero-anchored)
│   ├── 03_monthly_category_pivot_heatmap.png    # Month x Category pivot table heatmap
│   ├── 04_pareto_top_customers.png              # Pareto cumulative revenue curve (Top 10% & 20%)
│   └── 05_customer_churn_risk_segments.png      # Recency-based Active / At-Risk / Churned counts
├── business_brief.md                            # One-page executive summary (Markdown)
├── business_brief.pdf                           # One-page executive summary (PDF)
├── sales_churn_analysis.ipynb                   # Executed Jupyter Notebook with full outputs
├── sales_trend_analysis.py                      # Reproducible analysis & chart generation script
└── README.md                                    # Project overview and checklist
```

---

## Key Visuals

### 1. Monthly Revenue Trend (Best vs. Worst Month)
![Monthly Revenue Trend](outputs/01_monthly_revenue_trend.png)

### 2. Category Revenue Performance
![Category Revenue](outputs/02_category_revenue_barchart.png)

### 3. Month × Category Revenue Pivot Heatmap
![Month by Category Pivot](outputs/03_monthly_category_pivot_heatmap.png)

### 4. Customer Revenue Concentration (Pareto 80/20 Test)
![Pareto Curve](outputs/04_pareto_top_customers.png)

### 5. Customer Retention & Churn Risk Segments
![Churn Risk Segments](outputs/05_customer_churn_risk_segments.png)

---

## How to Run

```bash
pip install pandas numpy matplotlib seaborn
python sales_trend_analysis.py
```

Open [sales_churn_analysis.ipynb](sales_churn_analysis.ipynb) for the full interactive walkthrough, or read the executive one-pager in [business_brief.pdf](business_brief.pdf) / [business_brief.md](business_brief.md).
