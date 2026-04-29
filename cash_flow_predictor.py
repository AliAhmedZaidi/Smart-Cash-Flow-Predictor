# ============================================================
#  SMART CASH FLOW PREDICTOR FOR SMALL BUSINESSES
#  Single-file program — no OOP, no API, no Flask, no JSON
#
#  Required libraries:
#    pip install pandas numpy matplotlib
#
#  How to run:
#    python cash_flow_predictor.py
# ============================================================

# ---- IMPORTS -----------------------------------------------
import pandas as pd          # Business data analysis
import numpy as np           # Financial calculations
import matplotlib.pyplot as plt  # Data visualization
import os
import webbrowser
from datetime import timedelta


# ============================================================
# SECTION 1 — VARIABLES & CONFIGURATION
# ============================================================

CSV_FILE      = "transactions.csv"   # Default data file
REPORT_FILE   = "report.txt"         # Output report file
FORECAST_DAYS = 30                   # Days to forecast ahead
ROLLING_WINDOW = 7                   # Days for rolling average


# ============================================================
# SECTION 2 — FILE HANDLING & CSV LOADING
# Concepts: File Handling, Strings, Conditionals, Pandas
# ============================================================

def load_transactions(filepath):
    """Load and validate the transactions CSV file."""

    # Check file exists
    if not os.path.exists(filepath):
        print(f"ERROR: File not found — '{filepath}'")
        return None

    # Read CSV with Pandas
    df = pd.read_csv(filepath)

    # Check file is not empty
    if df.empty:
        print("ERROR: CSV file has no data rows.")
        return None

    # Check required columns exist
    required = ["Date", "Description", "Amount", "Type"]
    for col in required:
        if col not in df.columns:
            print(f"ERROR: Missing column '{col}' in CSV.")
            return None

    # Clean and validate the Type column (Strings & Text Processing)
    df["Type"] = df["Type"].str.strip().str.lower()
    invalid_types = df[~df["Type"].isin(["income", "expense"])]["Type"].unique()
    if len(invalid_types) > 0:
        print(f"ERROR: Invalid Type values found: {list(invalid_types)}")
        print("       Only 'income' or 'expense' are allowed.")
        return None

    # Validate Amount column (Conditional Statements)
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")
    if df["Amount"].isnull().any():
        print("ERROR: Non-numeric values found in Amount column.")
        return None
    if (df["Amount"] < 0).any():
        print("ERROR: Negative amounts found. Use Type column for expenses.")
        return None

    # Parse dates
    df["Date"] = pd.to_datetime(df["Date"])

    # Sort by date ascending
    df = df.sort_values("Date").reset_index(drop=True)

    # String processing — strip whitespace from descriptions
    df["Description"] = df["Description"].str.strip()

    return df


# ============================================================
# SECTION 3 — TRANSACTION CATEGORISATION & BUSINESS CALCULATIONS
# Concepts: Pandas, NumPy, Lists, Tuples, Dictionaries,
#           Operators, Business Calculations, Loops
# ============================================================

def categorise_transactions(df):
    """Split income and expenses, compute all financial totals."""

    # Filter into income and expense DataFrames
    income_df  = df[df["Type"] == "income"]
    expense_df = df[df["Type"] == "expense"]

    # Store amounts as lists (Lists concept)
    income_amounts  = list(income_df["Amount"])
    expense_amounts = list(expense_df["Amount"])

    # NumPy financial calculations
    total_income   = float(np.sum(income_amounts))
    total_expenses = float(np.sum(expense_amounts))
    net_balance    = total_income - total_expenses        # Operator: subtraction

    # Profit margin percentage (Business Calculation)
    if total_income > 0:
        profit_margin = round((net_balance / total_income) * 100, 2)
    else:
        profit_margin = 0.0

    # Average transaction values (NumPy)
    avg_income  = round(float(np.mean(income_amounts)), 2)  if income_amounts  else 0.0
    avg_expense = round(float(np.mean(expense_amounts)), 2) if expense_amounts else 0.0

    # Largest single income and expense (Tuple: description, amount)
    if income_amounts:
        max_inc_idx  = income_df["Amount"].idxmax()
        max_income   = (income_df.loc[max_inc_idx, "Description"],
                        float(income_df.loc[max_inc_idx, "Amount"]))
    else:
        max_income = ("N/A", 0.0)

    if expense_amounts:
        max_exp_idx  = expense_df["Amount"].idxmax()
        max_expense  = (expense_df.loc[max_exp_idx, "Description"],
                        float(expense_df.loc[max_exp_idx, "Amount"]))
    else:
        max_expense = ("N/A", 0.0)

    # Top 5 income sources (Loop + List of Dicts)
    top_income = []
    for _, row in income_df.sort_values("Amount", ascending=False).head(5).iterrows():
        top_income.append({
            "description": row["Description"],
            "amount": float(row["Amount"]),
            "date": row["Date"].strftime("%d %b %Y")
        })

    # Top 5 expenses (Loop + List of Dicts)
    top_expenses = []
    for _, row in expense_df.sort_values("Amount", ascending=False).head(5).iterrows():
        top_expenses.append({
            "description": row["Description"],
            "amount": float(row["Amount"]),
            "date": row["Date"].strftime("%d %b %Y")
        })

    # Daily net cash movement (signed: income positive, expense negative)
    df_copy = df.copy()
    df_copy["SignedAmount"] = df_copy.apply(
        lambda row: row["Amount"] if row["Type"] == "income" else -row["Amount"],
        axis=1
    )
    daily_net = df_copy.groupby("Date")["SignedAmount"].sum().reset_index()
    daily_net.columns = ["Date", "NetCash"]

    # All transactions as a list of dicts (for report and frontend)
    all_transactions = []
    for _, row in df.iterrows():
        all_transactions.append({
            "date":        row["Date"].strftime("%d %b %Y"),
            "description": row["Description"],
            "amount":      float(row["Amount"]),
            "type":        row["Type"]
        })

    # Return everything in a Dictionary (Financial Record Management)
    summary = {
        "total_income":   round(total_income, 2),
        "total_expenses": round(total_expenses, 2),
        "net_balance":    round(net_balance, 2),
        "profit_margin":  profit_margin,
        "avg_income":     avg_income,
        "avg_expense":    avg_expense,
        "income_count":   len(income_amounts),
        "expense_count":  len(expense_amounts),
        "max_income":     max_income,
        "max_expense":    max_expense,
        "top_income":     top_income,
        "top_expenses":   top_expenses,
        "daily_net":      daily_net,
        "all_transactions": all_transactions
    }

    return summary


# ============================================================
# SECTION 4 — 30-DAY CASH FLOW FORECAST
# Concepts: NumPy, Loops, Lists, Business Calculations
# ============================================================

def forecast_cash_flow(daily_net, net_balance):
    """Project the next 30 days using a rolling 7-day average."""

    # Extract net cash values as a NumPy array
    net_values = daily_net["NetCash"].values

    # Rolling 7-day average (NumPy — Business Calculation)
    if len(net_values) >= ROLLING_WINDOW:
        daily_avg = float(np.mean(net_values[-ROLLING_WINDOW:]))
    elif len(net_values) > 0:
        daily_avg = float(np.mean(net_values))
    else:
        daily_avg = 0.0

    # Standard deviation for confidence band (NumPy)
    std_dev = float(np.std(net_values)) if len(net_values) > 1 else 0.0

    # Build 30-day projection (Loop + List)
    projections = []
    balance     = net_balance
    last_date   = daily_net["Date"].max()

    for day in range(1, FORECAST_DAYS + 1):
        balance      += daily_avg
        future_date   = last_date + timedelta(days=day)

        projections.append({
            "day":               day,
            "date":              future_date.strftime("%d %b"),
            "projected_balance": round(float(balance), 2),
            "upper_band":        round(float(balance + std_dev), 2),
            "lower_band":        round(float(balance - std_dev), 2)
        })

    return projections, daily_avg


# ============================================================
# SECTION 5 — RISK DETECTION
# Concepts: Conditional Statements, Loops, Dictionaries
# ============================================================

def detect_risk(projections, threshold):
    """Flag days where projected balance falls below the threshold."""

    risky_days = []

    # Loop through every projected day (Loops + Conditionals)
    for p in projections:
        if p["projected_balance"] < threshold:
            risky_days.append({
                "day":               p["day"],
                "date":              p["date"],
                "projected_balance": p["projected_balance"],
                "shortfall":         round(threshold - p["projected_balance"], 2)
            })

    risk_count = len(risky_days)

    # Determine overall risk status (Conditional Statements)
    if risk_count == 0:
        status  = "SAFE"
        message = "Cash flow looks healthy for the next 30 days."
    elif risk_count <= 5:
        status  = "WARNING"
        message = f"{risk_count} day(s) may fall below your safety threshold."
    elif risk_count <= 15:
        status  = "CRITICAL"
        message = f"{risk_count} days projected below threshold. Review expenses."
    else:
        status  = "DANGER"
        message = f"{risk_count} of 30 days below threshold. Urgent action needed."

    # Worst day details
    worst_day     = None
    worst_balance = None
    max_shortfall = 0.0

    if risky_days:
        worst_balance = min(d["projected_balance"] for d in risky_days)
        worst_day     = next(d for d in risky_days if d["projected_balance"] == worst_balance)
        max_shortfall = max(d["shortfall"] for d in risky_days)

    # Burn rate and runway (Business Calculations)
    return {
        "status":       status,
        "message":      message,
        "risk_count":   risk_count,
        "safe_count":   FORECAST_DAYS - risk_count,
        "risky_days":   risky_days,
        "worst_day":    worst_day,
        "worst_balance": worst_balance,
        "max_shortfall": max_shortfall,
        "threshold":    threshold
    }


def calculate_burn_rate(total_expenses, num_days):
    """Daily burn rate = total expenses / number of days."""
    if num_days <= 0:
        return 0.0
    return round(total_expenses / num_days, 2)


def calculate_runway(net_balance, daily_burn):
    """How many days until cash runs out at current burn rate."""
    if daily_burn <= 0 or net_balance <= 0:
        return 9999
    return round(net_balance / daily_burn, 1)


def get_monthly_summary(df):
    """
    Group transactions by month and compute income, expenses, net per month.
    Concepts: Pandas groupby, Loops, Dictionaries, Lists
    Returns: list of dicts — one per month
    """
    df_copy = df.copy()

    # Add a Month column (Pandas — Strings)
    df_copy["Month"] = df_copy["Date"].dt.to_period("M")

    monthly_records = []   # List to store monthly results

    # Loop through each month group (Loops + Conditionals)
    for month, group in df_copy.groupby("Month"):
        monthly_income   = float(group[group["Type"] == "income"]["Amount"].sum())
        monthly_expenses = float(group[group["Type"] == "expense"]["Amount"].sum())
        monthly_net      = monthly_income - monthly_expenses   # Operator

        # Conditional: determine month result
        if monthly_net > 0:
            result = "Surplus"
        elif monthly_net < 0:
            result = "Deficit"
        else:
            result = "Break-even"

        # Store as dictionary (Financial Record Management)
        monthly_records.append({
            "month":    str(month),
            "income":   round(monthly_income, 2),
            "expenses": round(monthly_expenses, 2),
            "net":      round(monthly_net, 2),
            "result":   result
        })

    return monthly_records


# ============================================================
# SECTION 6 — CONSOLE REPORT
# Concepts: Strings, Text Processing, Loops, File Handling,
#           Report Automation, Conditional Statements
# ============================================================

def format_rs(amount):
    """Format a number as Pakistani Rupees (Strings)."""
    return f"Rs. {amount:,.0f}"


def print_report(summary, projections, risk, threshold, monthly):
    """Print the full financial report to the console."""

    divider = "=" * 56
    line    = "-" * 56

    print(f"\n{divider}")
    print("  SMART CASH FLOW PREDICTOR")
    print(divider)

    # Financial summary
    print("\n  FINANCIAL SUMMARY")
    print(line)
    print(f"  Total Income    : {format_rs(summary['total_income'])}")
    print(f"  Total Expenses  : {format_rs(summary['total_expenses'])}")
    print(f"  Net Balance     : {format_rs(summary['net_balance'])}")
    print(f"  Profit Margin   : {summary['profit_margin']}%")
    print(f"  Transactions    : {summary['income_count']} income, {summary['expense_count']} expense")

    # Conditional: profitable or loss
    if summary["net_balance"] >= 0:
        print("  Result          : PROFITABLE")
    else:
        print("  Result          : NET LOSS")

    # Monthly breakdown (Loops — directly addresses instructor comment)
    print(f"\n  MONTHLY BREAKDOWN")
    print(line)
    print(f"  {'Month':<12} {'Income':>14} {'Expenses':>14} {'Net':>14}  Result")
    print(f"  {'-'*12} {'-'*14} {'-'*14} {'-'*14}  {'------'}")
    for m in monthly:
        net_color = "+" if m["net"] >= 0 else ""
        print(f"  {m['month']:<12} {format_rs(m['income']):>14} {format_rs(m['expenses']):>14} {net_color}{format_rs(m['net']):>13}  {m['result']}")

    # Top income
    print(f"\n  TOP INCOME SOURCES")
    print(line)
    for i, item in enumerate(summary["top_income"], 1):
        desc = item["description"][:32]
        print(f"  {i}. {desc:<32} {format_rs(item['amount'])}")

    # Top expenses
    print(f"\n  TOP EXPENSES")
    print(line)
    for i, item in enumerate(summary["top_expenses"], 1):
        desc = item["description"][:32]
        print(f"  {i}. {desc:<32} {format_rs(item['amount'])}")

    # 30-day forecast (Loop)
    print(f"\n  30-DAY CASH FLOW FORECAST  (Threshold: {format_rs(threshold)})")
    print(line)
    for p in projections:
        flag = " <<< LOW" if p["projected_balance"] < threshold else ""
        bar  = "#" * min(int(max(p["projected_balance"], 0) / 8000), 18)
        print(f"  Day {p['day']:02d} ({p['date']}) : {format_rs(p['projected_balance']):<18} {bar}{flag}")

    # Risk report
    print(f"\n  RISK ASSESSMENT")
    print(line)
    print(f"  Status    : {risk['status']}")
    print(f"  Summary   : {risk['message']}")
    print(f"  Risk days : {risk['risk_count']} of 30")
    print(f"  Safe days : {risk['safe_count']} of 30")

    if risk["worst_day"]:
        print(f"  Worst day : Day {risk['worst_day']['day']} ({risk['worst_day']['date']})")
        print(f"  Lowest    : {format_rs(risk['worst_balance'])}")
        print(f"  Shortfall : {format_rs(risk['max_shortfall'])}")

    print(f"\n{divider}")
    print("  End of Report")
    print(f"{divider}\n")


def save_report(summary, projections, risk, threshold, monthly):
    """Save the report to a text file (File Handling)."""

    lines = []
    lines.append("SMART CASH FLOW PREDICTOR — REPORT\n")
    lines.append("=" * 56 + "\n\n")
    lines.append(f"Total Income   : {format_rs(summary['total_income'])}\n")
    lines.append(f"Total Expenses : {format_rs(summary['total_expenses'])}\n")
    lines.append(f"Net Balance    : {format_rs(summary['net_balance'])}\n")
    lines.append(f"Profit Margin  : {summary['profit_margin']}%\n\n")

    lines.append("MONTHLY BREAKDOWN\n" + "-" * 56 + "\n")
    lines.append(f"  {'Month':<12} {'Income':>14} {'Expenses':>14} {'Net':>14}  Result\n")
    for m in monthly:
        net_str = ("+" if m["net"] >= 0 else "") + format_rs(m["net"])
        lines.append(f"  {m['month']:<12} {format_rs(m['income']):>14} {format_rs(m['expenses']):>14} {net_str:>15}  {m['result']}\n")

    lines.append("\n30-DAY FORECAST\n" + "-" * 56 + "\n")
    for p in projections:
        flag = " <<< LOW" if p["projected_balance"] < threshold else ""
        lines.append(f"Day {p['day']:02d} ({p['date']}) : {format_rs(p['projected_balance'])}{flag}\n")

    lines.append(f"\nRISK STATUS : {risk['status']}\n")
    lines.append(f"{risk['message']}\n")
    lines.append("=" * 56 + "\n")

    with open(REPORT_FILE, "w") as f:
        f.writelines(lines)

    print(f"Report saved to: {REPORT_FILE}")


# ============================================================
# SECTION 7 — DATA VISUALISATION
# Concepts: Matplotlib, Data Visualization, Business Charts
# ============================================================

def create_charts(summary, projections, risk):
    """Generate 2 business charts using Matplotlib."""

    fig, (plot1, plot2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Smart Cash Flow Predictor — Dashboard",
                 fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout(pad=3.5)

    # Colour palette
    GREEN  = "#1a7a4a"
    RED    = "#c0392b"
    BLUE   = "#1a4f8a"
    LIGHT  = "#f7f7f5"

    # ---- Chart 1: 30-Day Balance Forecast (Line Chart) ----
    days   = [p["day"] for p in projections]
    bals   = [p["projected_balance"] for p in projections]
    upper  = [p["upper_band"] for p in projections]
    lower  = [p["lower_band"] for p in projections]
    thresh = [risk["threshold"]] * len(days)

    plot1.fill_between(days, lower, upper, alpha=0.12, color=BLUE, label="Confidence band")
    plot1.plot(days, bals, color=BLUE, linewidth=2, label="Projected balance")
    plot1.plot(days, thresh, color=RED, linewidth=1, linestyle="--", label=f"Threshold ({format_rs(risk['threshold'])})")

    # Mark risky days (Loops + Conditionals)
    for p in projections:
        if p["projected_balance"] < risk["threshold"]:
            plot1.scatter(p["day"], p["projected_balance"], color=RED, s=25, zorder=5)

    plot1.set_title("30-Day Cash Flow Forecast", fontsize=11, fontweight="bold")
    plot1.set_xlabel("Day")
    plot1.set_ylabel("Balance (Rs.)")
    plot1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"Rs.{x/1000:.0f}k"))
    plot1.legend(fontsize=8)
    plot1.set_facecolor(LIGHT)
    plot1.grid(axis="y", alpha=0.3)

    # ---- Chart 2: Income vs Expenses (Donut Chart) ----
    values = [summary["total_income"], summary["total_expenses"]]
    labels = [
        f"Income\n{format_rs(summary['total_income'])}",
        f"Expenses\n{format_rs(summary['total_expenses'])}"
    ]
    colors = [GREEN, RED]
    wedges, texts, autotexts = plot2.pie(
        values, labels=labels, colors=colors,
        autopct="%1.1f%%", startangle=90,
        wedgeprops={"width": 0.55, "edgecolor": "white"},
        textprops={"fontsize": 9}
    )
    for at in autotexts:
        at.set_fontsize(9)
        at.set_color("white")
        at.set_fontweight("bold")

    plot2.set_title("Income vs Expenses", fontsize=11, fontweight="bold")

    # Centre label (net balance)
    net   = summary["net_balance"]
    color = GREEN if net >= 0 else RED
    plot2.text(0, 0, f"Net\n{format_rs(net)}",
               ha="center", va="center", fontsize=9,
               fontweight="bold", color=color)

    plt.savefig("cash_flow_charts.png", dpi=120, bbox_inches="tight",
                facecolor="white")
    print("Charts saved to: cash_flow_charts.png")


# ============================================================
# SECTION 8 — HTML REPORT GENERATOR
# Concepts: File Handling, Strings, Text Processing, Loops
# Python writes index.html with all data embedded directly —
# no JSON file, no server, no fetch() needed. Open the file
# in any browser and it works immediately.
# ============================================================

def generate_html_report(summary, projections, risk, monthly, burn_rate, runway):
    """
    Write index.html with all results embedded as JS variables.
    Python builds data strings using loops and f-strings, then
    writes one complete HTML file. (File Handling — Week 12)
    Each chart occupies full width and compact height.
    """

    # ---- Risk colour (Conditional Statements) ----
    if risk["status"] == "SAFE":
        risk_cls = "success"
    elif risk["status"] == "WARNING":
        risk_cls = "warning"
    else:
        risk_cls = "danger"

    net_cls     = "text-success" if summary["net_balance"] >= 0 else "text-danger"
    net_border  = "border-green" if summary["net_balance"] >= 0 else "border-red"
    runway_text = "Indefinite"   if runway >= 9999 else f"{runway} days"

    # ---- JS array strings — built with Loops + Strings ----
    # Forecast chart arrays
    fc_labels = ", ".join(f'"{p["date"]}"'              for p in projections)
    fc_bals   = ", ".join(str(p["projected_balance"])    for p in projections)
    fc_upper  = ", ".join(str(p["upper_band"])           for p in projections)
    fc_lower  = ", ".join(str(p["lower_band"])           for p in projections)

    # Daily bar chart (Loop + Dictionary)
    daily_map = {}
    for t in summary["all_transactions"]:
        d = t["date"]
        if d not in daily_map:
            daily_map[d] = 0.0
        daily_map[d] += t["amount"] if t["type"] == "income" else -t["amount"]

    dl_labels = ", ".join(f'"{d}"'              for d in daily_map.keys())
    dl_vals   = ", ".join(str(round(v))         for v in daily_map.values())
    dl_colors = ", ".join(
        '"rgba(25,135,84,0.75)"' if v >= 0 else '"rgba(220,53,69,0.7)"'
        for v in daily_map.values()
    )

    # Top chart — build proper JS arrays using join (fixes the quote bug)
    ti_labels = ", ".join(f'"{i["description"][:22]}"' for i in summary["top_income"])
    ti_vals   = ", ".join(str(i["amount"])              for i in summary["top_income"])
    te_labels = ", ".join(f'"{e["description"][:22]}"' for e in summary["top_expenses"])
    te_vals   = ", ".join(str(e["amount"])              for e in summary["top_expenses"])

    # ---- HTML table rows — built with Loops ----
    txn_rows = ""
    for t in summary["all_transactions"]:
        b = "success" if t["type"] == "income" else "danger"
        txn_rows += (
            f'<tr><td>{t["date"]}</td><td>{t["description"]}</td>'
            f'<td class="text-end fw-semibold">Rs. {t["amount"]:,.0f}</td>'
            f'<td><span class="badge bg-{b}-subtle text-{b} rounded-pill">'
            f'{t["type"].title()}</span></td></tr>\n'
        )

    fc_rows = ""
    for p in projections:
        low = p["projected_balance"] < risk["threshold"]
        bc  = "danger" if low else "success"
        lbl = "At Risk" if low else "Safe"
        row_cls = ' class="table-danger"' if low else ""
        fc_rows += (
            f'<tr{row_cls}><td>Day {p["day"]}</td><td>{p["date"]}</td>'
            f'<td class="text-end fw-semibold">Rs. {p["projected_balance"]:,.0f}</td>'
            f'<td class="text-end">Rs. {p["upper_band"]:,.0f}</td>'
            f'<td class="text-end">Rs. {p["lower_band"]:,.0f}</td>'
            f'<td><span class="badge bg-{bc}-subtle text-{bc} rounded-pill">'
            f'{lbl}</span></td></tr>\n'
        )

    mo_rows = ""
    for m in monthly:
        rc   = "success" if m["net"] >= 0 else "danger"
        sign = "+" if m["net"] >= 0 else ""
        mo_rows += (
            f'<tr><td>{m["month"]}</td>'
            f'<td class="text-end text-success fw-semibold">Rs. {m["income"]:,.0f}</td>'
            f'<td class="text-end text-danger fw-semibold">Rs. {m["expenses"]:,.0f}</td>'
            f'<td class="text-end fw-bold text-{rc}">{sign}Rs. {abs(m["net"]):,.0f}</td>'
            f'<td><span class="badge bg-{rc}-subtle text-{rc} rounded-pill">'
            f'{m["result"]}</span></td></tr>\n'
        )

    top_inc_rows = ""
    for i, item in enumerate(summary["top_income"], 1):
        top_inc_rows += (
            f'<tr><td class="text-muted">{i}</td><td>{item["description"]}</td>'
            f'<td class="text-muted">{item["date"]}</td>'
            f'<td class="text-end text-success fw-semibold">Rs. {item["amount"]:,.0f}</td></tr>\n'
        )

    top_exp_rows = ""
    for i, item in enumerate(summary["top_expenses"], 1):
        top_exp_rows += (
            f'<tr><td class="text-muted">{i}</td><td>{item["description"]}</td>'
            f'<td class="text-muted">{item["date"]}</td>'
            f'<td class="text-end text-danger fw-semibold">Rs. {item["amount"]:,.0f}</td></tr>\n'
        )

    worst_html = ""
    if risk["worst_day"]:
        worst_html = (
            f'<div class="text-end ms-auto">'
            f'<div class="kpi-label mb-1">Worst projected day</div>'
            f'<div class="fw-bold text-danger" style="font-size:1.15rem">'
            f'Rs. {risk["worst_balance"]:,.0f}</div>'
            f'<div class="text-muted" style="font-size:.75rem">'
            f'Day {risk["worst_day"]["day"]} &middot; {risk["worst_day"]["date"]}</div></div>'
        )

    # ---- Write the HTML file (File Handling) ----
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Smart Cash Flow Predictor</title>
  <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet">
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
  <style>
    body        {{ background:#f5f6fa; font-family:'Segoe UI',system-ui,sans-serif; color:#212529; }}
    .topbar     {{ background:#fff; border-bottom:1px solid #e9ecef; padding:.85rem 1.5rem;
                   display:flex; align-items:center; position:sticky; top:0; z-index:100; }}
    .topbar-title {{ font-weight:600; font-size:.95rem; margin:0; }}
    .kpi-card   {{ background:#fff; border:1px solid #e9ecef; border-radius:10px;
                   padding:1.1rem 1.3rem; }}
    .kpi-label  {{ font-size:.65rem; font-weight:700; text-transform:uppercase;
                   letter-spacing:.07em; color:#adb5bd; margin-bottom:.3rem; }}
    .kpi-value  {{ font-size:1.45rem; font-weight:700; letter-spacing:-.02em; line-height:1.2; }}
    .kpi-sub    {{ font-size:.72rem; color:#6c757d; margin-top:.25rem; }}
    .bl-green   {{ border-left:4px solid #198754 !important; }}
    .bl-red     {{ border-left:4px solid #dc3545 !important; }}
    .bl-amber   {{ border-left:4px solid #fd7e14 !important; }}
    .sec-label  {{ font-size:.65rem; font-weight:700; text-transform:uppercase;
                   letter-spacing:.08em; color:#ced4da; margin-bottom:.6rem; margin-top:1.5rem; }}
    .card-box   {{ background:#fff; border:1px solid #e9ecef; border-radius:10px; padding:1.2rem; }}
    .card-title {{ font-size:.65rem; font-weight:700; text-transform:uppercase;
                   letter-spacing:.07em; color:#ced4da; margin-bottom:.9rem; }}
    .table      {{ font-size:.83rem; margin-bottom:0; }}
    .table th   {{ font-size:.65rem; font-weight:700; text-transform:uppercase;
                   letter-spacing:.05em; color:#adb5bd; border-bottom:1px solid #dee2e6;
                   padding:.55rem .75rem; }}
    .table td   {{ padding:.55rem .75rem; vertical-align:middle; }}
    .tbl-wrap   {{ background:#fff; border:1px solid #e9ecef; border-radius:10px; overflow:hidden; }}
    .srch       {{ border:1px solid #dee2e6; border-radius:7px; padding:.38rem .8rem;
                   font-size:.83rem; outline:none; width:210px; }}
    .srch:focus {{ border-color:#0d6efd; box-shadow:0 0 0 3px rgba(13,110,253,.1); }}
    .risk-box   {{ border-radius:10px; padding:1.1rem 1.4rem; }}
  </style>
</head>
<body>

<div class="topbar">
  <svg width="22" height="22" viewBox="0 0 22 22" fill="none" class="me-2" style="flex-shrink:0">
    <rect width="22" height="22" rx="6" fill="#212529"/>
    <path d="M4 15l4.5-6 3.5 4 4-7 3.5 5" stroke="#fff" stroke-width="1.6"
          stroke-linecap="round" stroke-linejoin="round"/>
  </svg>
  <span class="topbar-title">Smart Cash Flow Predictor</span>
  <span class="badge bg-{risk_cls} rounded-pill ms-auto px-3 py-2" style="font-size:.72rem">
    {risk["status"]}
  </span>
</div>

<div class="container-xl py-4 px-3 px-md-4">

  <!-- KPI CARDS -->
  <div class="row g-3 mb-2">
    <div class="col-6 col-md-3">
      <div class="kpi-card bl-green">
        <div class="kpi-label">Total income</div>
        <div class="kpi-value text-success">Rs. {summary["total_income"]:,.0f}</div>
        <div class="kpi-sub">{summary["income_count"]} transactions</div>
      </div>
    </div>
    <div class="col-6 col-md-3">
      <div class="kpi-card bl-red">
        <div class="kpi-label">Total expenses</div>
        <div class="kpi-value text-danger">Rs. {summary["total_expenses"]:,.0f}</div>
        <div class="kpi-sub">{summary["expense_count"]} transactions</div>
      </div>
    </div>
    <div class="col-6 col-md-3">
      <div class="kpi-card {net_border}">
        <div class="kpi-label">Net balance</div>
        <div class="kpi-value {net_cls}">Rs. {summary["net_balance"]:,.0f}</div>
        <div class="kpi-sub">Margin: {summary["profit_margin"]}%</div>
      </div>
    </div>
    <div class="col-6 col-md-3">
      <div class="kpi-card bl-amber">
        <div class="kpi-label">Daily burn rate</div>
        <div class="kpi-value" style="color:#fd7e14">Rs. {burn_rate:,.0f}</div>
        <div class="kpi-sub">Runway: {runway_text}</div>
      </div>
    </div>
  </div>

  <!-- RISK BANNER -->
  <div class="sec-label">Risk assessment</div>
  <div class="risk-box bg-{risk_cls}-subtle border border-{risk_cls}-subtle mb-1">
    <div class="d-flex flex-wrap align-items-center gap-3">
      <span class="badge bg-{risk_cls} rounded-pill px-3 py-2">{risk["status"]}</span>
      <div class="flex-grow-1">
        <div class="fw-semibold mb-1" style="font-size:.9rem">{risk["message"]}</div>
        <div class="text-muted" style="font-size:.78rem">
          {risk["risk_count"]} of 30 days below threshold Rs. {risk["threshold"]:,.0f}
          &nbsp;&middot;&nbsp; Burn rate Rs. {burn_rate:,.0f}/day
          &nbsp;&middot;&nbsp; Runway: {runway_text}
        </div>
      </div>
      {worst_html}
    </div>
  </div>

  <!-- CHART 1: 30-DAY FORECAST — full width -->
  <div class="sec-label">30-day balance forecast</div>
  <div class="card-box mb-3">
    <div class="card-title">Projected cash balance with threshold line</div>
    <div style="height:220px"><canvas id="forecastChart"></canvas></div>
  </div>

  <!-- CHART 2: DONUT — full width but short -->
  <div class="sec-label">Income vs expenses split</div>
  <div class="card-box mb-3">
    <div class="card-title">Proportion of total income to total expenses</div>
    <div style="height:180px"><canvas id="donutChart"></canvas></div>
  </div>

  <!-- MONTHLY TABLE -->
  <div class="sec-label">Monthly breakdown</div>
  <div class="tbl-wrap mb-3">
    <table class="table table-hover">
      <thead><tr>
        <th>Month</th><th class="text-end">Income</th>
        <th class="text-end">Expenses</th><th class="text-end">Net</th><th>Result</th>
      </tr></thead>
      <tbody>{mo_rows}</tbody>
    </table>
  </div>

  <!-- TOP LISTS -->
  <div class="sec-label">Breakdown</div>
  <div class="row g-3 mb-3">
    <div class="col-md-6">
      <div class="tbl-wrap">
        <div class="card-title px-3 pt-3">Top income sources</div>
        <table class="table table-hover">
          <thead><tr><th>#</th><th>Description</th><th>Date</th><th class="text-end">Amount</th></tr></thead>
          <tbody>{top_inc_rows}</tbody>
        </table>
      </div>
    </div>
    <div class="col-md-6">
      <div class="tbl-wrap">
        <div class="card-title px-3 pt-3">Top expenses</div>
        <table class="table table-hover">
          <thead><tr><th>#</th><th>Description</th><th>Date</th><th class="text-end">Amount</th></tr></thead>
          <tbody>{top_exp_rows}</tbody>
        </table>
      </div>
    </div>
  </div>

  <!-- TRANSACTIONS TABLE -->
  <div class="sec-label">Transaction history</div>
  <div class="d-flex align-items-center gap-2 mb-2">
    <input class="srch" id="txnSearch" type="text"
           placeholder="Search transactions..." oninput="filterTable()">
    <span class="text-muted" id="txnCount" style="font-size:.78rem"></span>
  </div>
  <div class="tbl-wrap mb-3">
    <table class="table table-hover">
      <thead><tr><th>Date</th><th>Description</th>
        <th class="text-end">Amount</th><th>Type</th></tr></thead>
      <tbody id="txnBody">{txn_rows}</tbody>
    </table>
  </div>

  <!-- FORECAST TABLE -->
  <div class="sec-label">30-day forecast detail</div>
  <ul class="nav nav-tabs mb-3" id="fcTabs">
    <li class="nav-item"><button class="nav-link active" onclick="showTab('all',this)">All days</button></li>
    <li class="nav-item"><button class="nav-link" onclick="showTab('risk',this)">At-risk only</button></li>
  </ul>
  <div id="tab-all" class="tbl-wrap mb-5">
    <table class="table table-hover">
      <thead><tr><th>Day</th><th>Date</th><th class="text-end">Projected</th>
        <th class="text-end">Upper</th><th class="text-end">Lower</th><th>Status</th></tr></thead>
      <tbody>{fc_rows}</tbody>
    </table>
  </div>
  <div id="tab-risk" class="tbl-wrap mb-5" style="display:none">
    <table class="table table-hover">
      <thead><tr><th>Day</th><th>Date</th>
        <th class="text-end">Projected balance</th><th class="text-end">Shortfall</th></tr></thead>
      <tbody id="riskBody"></tbody>
    </table>
  </div>

</div>

<script>
// All data embedded directly by Python — no fetch, no server needed
const THRESHOLD = {risk["threshold"]};

// Forecast chart data (arrays built by Python loops)
const fcLabels = [{fc_labels}];
const fcBals   = [{fc_bals}];
const fcUpper  = [{fc_upper}];
const fcLower  = [{fc_lower}];

const OPTS = {{
  responsive: true,
  maintainAspectRatio: false,
  plugins: {{
    legend: {{ display: false }},
    tooltip: {{ callbacks: {{ label: c => ' Rs. ' + Math.abs(c.parsed.y ?? c.parsed.x ?? c.parsed).toLocaleString() }} }}
  }},
  scales: {{
    x: {{ grid: {{ display: false }}, ticks: {{ maxTicksLimit: 10, font: {{ size: 10 }} }} }},
    y: {{ grid: {{ color: '#f0f0f0' }}, ticks: {{ font: {{ size: 10 }},
         callback: v => 'Rs.' + (v/1000).toFixed(0) + 'k' }} }}
  }}
}};

// Chart 1 — 30-day forecast line chart
new Chart(document.getElementById('forecastChart'), {{
  type: 'line',
  data: {{
    labels: fcLabels,
    datasets: [
      {{ label: 'Upper band', data: fcUpper, borderColor: 'transparent',
         backgroundColor: 'rgba(13,110,253,.07)', fill: '+1', tension: .4, pointRadius: 0 }},
      {{ label: 'Projected balance', data: fcBals, borderColor: '#212529',
         backgroundColor: 'rgba(33,37,41,.04)', fill: true, tension: .4,
         borderWidth: 2, pointRadius: 2, pointHoverRadius: 4 }},
      {{ label: 'Lower band', data: fcLower, borderColor: 'transparent',
         fill: false, tension: .4, pointRadius: 0 }},
      {{ label: 'Threshold', data: fcLabels.map(() => THRESHOLD),
         borderColor: '#dc3545', borderDash: [5,4], borderWidth: 1.5,
         pointRadius: 0, fill: false }}
    ]
  }},
  options: {{
    responsive: true, maintainAspectRatio: false,
    plugins: {{
      legend: {{ labels: {{ filter: i => i.text !== 'Upper band' && i.text !== 'Lower band',
                           font: {{ size: 11 }}, boxWidth: 12 }} }},
      tooltip: {{ callbacks: {{ label: c => ' Rs. ' + c.parsed.y.toLocaleString() }} }}
    }},
    scales: {{
      x: {{ grid: {{ display: false }}, ticks: {{ maxTicksLimit: 10, font: {{ size: 10 }} }} }},
      y: {{ grid: {{ color: '#f0f0f0' }},
            ticks: {{ font: {{ size: 10 }}, callback: v => 'Rs.' + (v/1000).toFixed(0) + 'k' }} }}
    }}
  }}
}});

// Chart 2 — Donut chart
new Chart(document.getElementById('donutChart'), {{
  type: 'doughnut',
  data: {{
    labels: ['Income', 'Expenses'],
    datasets: [{{ data: [{summary["total_income"]}, {summary["total_expenses"]}],
      backgroundColor: ['#198754','#dc3545'], borderWidth: 0, hoverOffset: 4 }}]
  }},
  options: {{
    responsive: true, maintainAspectRatio: false, cutout: '60%',
    plugins: {{
      legend: {{ position: 'right', labels: {{ font: {{ size: 11 }}, boxWidth: 12, padding: 16 }} }},
      tooltip: {{ callbacks: {{ label: c => ' Rs. ' + c.parsed.toLocaleString() }} }}
    }}
  }}
}});

// Transaction search
const allRows = Array.from(document.querySelectorAll('#txnBody tr'));
document.getElementById('txnCount').textContent = allRows.length + ' transactions';
function filterTable() {{
  const q = document.getElementById('txnSearch').value.toLowerCase();
  let n = 0;
  allRows.forEach(r => {{
    const ok = r.textContent.toLowerCase().includes(q);
    r.style.display = ok ? '' : 'none';
    if (ok) n++;
  }});
  document.getElementById('txnCount').textContent = n + ' transactions';
}}

// Tab switching
function showTab(name, btn) {{
  document.querySelectorAll('#fcTabs .nav-link').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.getElementById('tab-all').style.display  = name === 'all'  ? '' : 'none';
  document.getElementById('tab-risk').style.display = name === 'risk' ? '' : 'none';
}}

// Populate at-risk tab from the all-days table
const riskRows = Array.from(document.querySelectorAll('#tab-all tbody tr.table-danger'));
const rb = document.getElementById('riskBody');
if (riskRows.length === 0) {{
  rb.innerHTML = '<tr><td colspan="4" class="text-success p-3">No at-risk days in the 30-day forecast.</td></tr>';
}} else {{
  riskRows.forEach(r => {{
    const cells = r.querySelectorAll('td');
    const bal   = parseFloat(cells[2].textContent.replace(/[^0-9.]/g, ''));
    const short = Math.round(THRESHOLD - bal);
    rb.innerHTML += '<tr class="table-danger">'
      + '<td>' + cells[0].textContent + '</td>'
      + '<td>' + cells[1].textContent + '</td>'
      + '<td class="text-end text-danger fw-semibold">' + cells[2].textContent + '</td>'
      + '<td class="text-end text-danger">Rs. ' + short.toLocaleString() + '</td></tr>';
  }});
}}
</script>
</body>
</html>"""

    with open("index.html", "w", encoding="utf-8") as f:
        f.write(html)

    print("Dashboard saved to: index.html  (open in any browser)")


# ============================================================
# SECTION 9 — MAIN PROGRAM
# Concepts: I/O, Variables, Conditional Statements, Loops,
#           All concepts combined
# ============================================================

def main():
    """Main entry point — runs the full cash flow analysis."""

    print("=" * 56)
    print("  SMART CASH FLOW PREDICTOR FOR SMALL BUSINESSES")
    print("=" * 56)

    # --- I/O: Get file path ---
    filepath = input(f"\nCSV file path [{CSV_FILE}]: ").strip()
    if filepath == "":
        filepath = CSV_FILE

    # --- Step 1: Load CSV ---
    print("\nLoading transactions...")
    df = load_transactions(filepath)
    if df is None:
        return   # Exit on load error

    total_rows = len(df)
    inc_count  = len(df[df["Type"] == "income"])
    exp_count  = len(df[df["Type"] == "expense"])
    print(f"Loaded {total_rows} transactions ({inc_count} income, {exp_count} expense)")

    # --- I/O: Get safety threshold ---
    while True:
        raw = input("\nEnter your minimum safety balance (Rs.): ").strip()
        try:
            threshold = float(raw.replace(",", ""))
            if threshold >= 0:
                break
            print("Please enter a positive number.")
        except ValueError:
            print("Invalid input. Enter a number e.g. 10000")

    # --- Step 2: Categorise & compute financials ---
    print("\nCalculating financials...")
    summary = categorise_transactions(df)

    # --- Step 2b: Monthly summary (addresses instructor comment) ---
    monthly = get_monthly_summary(df)

    # --- Step 3: Forecast ---
    print("Generating 30-day forecast...")
    projections, daily_avg = forecast_cash_flow(summary["daily_net"], summary["net_balance"])

    # --- Step 4: Risk detection ---
    print("Assessing risk...")
    risk = detect_risk(projections, threshold)

    # --- Step 5: Business calculations ---
    transaction_days = len(summary["daily_net"])
    burn_rate        = calculate_burn_rate(summary["total_expenses"], transaction_days)
    runway           = calculate_runway(summary["net_balance"], burn_rate)

    # Print runway info (Conditional Statements)
    if runway >= 9999:
        runway_text = "Indefinite (income > expenses)"
    else:
        runway_text = f"{runway} days at current burn rate"

    print(f"\nDaily avg movement : {format_rs(daily_avg)}")
    print(f"Daily burn rate    : {format_rs(burn_rate)}")
    print(f"Cash runway        : {runway_text}")

    # --- Step 6: Print console report ---
    print_report(summary, projections, risk, threshold, monthly)

    # --- Step 7: Save text report ---
    save_report(summary, projections, risk, threshold, monthly)

    # --- Step 8: Generate HTML dashboard ---
    generate_html_report(summary, projections, risk, monthly, burn_rate, runway)

    # Auto-open the HTML dashboard in the default browser
    webbrowser.open(os.path.abspath("index.html"))

    # --- Step 9: Ask to save charts (PNG only — no auto-open window) ---
    show_charts = input("Save visualisation charts to PNG? (y/n) [y]: ").strip().lower()
    if show_charts != "n":
        print("Generating charts...")
        create_charts(summary, projections, risk)

    print("\nAnalysis complete. Files saved:")
    print("  report.txt  — text report")
    print("  index.html  — open in any browser (no server needed)")
    print("  cash_flow_charts.png  — chart image\n")


# ---- Run ----
if __name__ == "__main__":
    main()
