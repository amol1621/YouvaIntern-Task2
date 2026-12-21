
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Verify Environment
print("Pandas:", pd.__version__, "| NumPy:", np.__version__, "| Seaborn:", sns.__version__)

# 2. Generate Realistic Retail Dataset (240 orders + duplicates + missing values)
np.random.seed(42)
n = 240
regions = ["South", "West", "North", "East"]
categories = ["Electronics", "Clothing", "Home & Kitchen", "Office Supplies"]
cat_price_ranges = {
    "Electronics": (8000, 32000),
    "Clothing": (800, 4500),
    "Home & Kitchen": (1500, 9500),
    "Office Supplies": (300, 2800),
}
cat_margin_ranges = {
    "Electronics": (0.14, 0.26),
    "Clothing": (0.30, 0.48),
    "Home & Kitchen": (0.22, 0.36),
    "Office Supplies": (0.25, 0.42),
}

dates = pd.date_range(start="2026-01-01", end="2026-12-31", freq="D")
chosen_cats = np.random.choice(categories, size=n)
unit_prices = np.array([round(np.random.uniform(*cat_price_ranges[c]), -1) for c in chosen_cats])
cost_ratios = np.array([1.0 - np.random.uniform(*cat_margin_ranges[c]) for c in chosen_cats])

df_raw = pd.DataFrame({
    "Order_ID": [f"ORD-{1001 + i}" for i in range(n)],
    "Order_Date": pd.to_datetime(np.random.choice(dates, size=n)),
    "Region": np.random.choice(regions, size=n, p=[0.32, 0.28, 0.22, 0.18]),
    "Category": chosen_cats,
    "Segment": np.random.choice(["Consumer", "Corporate", "Small Business"], size=n, p=[0.50, 0.30, 0.20]),
    "Ship_Mode": np.random.choice(["Standard", "Express", "Same-Day"], size=n, p=[0.60, 0.30, 0.10]),
    "Units": np.random.randint(1, 16, size=n).astype(float),
    "Unit_Price": unit_prices,
    "Unit_Cost": np.round(unit_prices * cost_ratios, 2),
    "Discount": np.random.choice([0.0, 0.05, 0.10, 0.15, 0.20, 0.25], size=n, p=[0.30, 0.20, 0.20, 0.15, 0.10, 0.05]),
})

# Inject missing values and duplicates for cleaning demo
df_raw.loc[np.random.choice(df_raw.index, size=8, replace=False), "Units"] = np.nan
df_raw.loc[np.random.choice(df_raw.index, size=5, replace=False), "Discount"] = np.nan
df_raw = pd.concat([df_raw, df_raw.iloc[[12, 45, 90]]], ignore_index=True)

# 3. Data Cleaning Pipeline
print("Initial rows:", len(df_raw), "| Duplicates found:", df_raw.duplicated().sum())
df = df_raw.drop_duplicates().copy()
df["Units"] = df.groupby("Category")["Units"].transform(lambda s: s.fillna(s.median()))
df["Discount"] = df["Discount"].fillna(df["Discount"].median())

# 4. Feature Engineering
df["Gross_Sales"] = df["Units"] * df["Unit_Price"]
df["Discount_Amount"] = df["Gross_Sales"] * df["Discount"]
df["Net_Sales"] = df["Gross_Sales"] - df["Discount_Amount"]
df["Total_Cost"] = df["Units"] * df["Unit_Cost"]
df["Profit"] = df["Net_Sales"] - df["Total_Cost"]
df["Profit_Margin_Pct"] = np.where(df["Net_Sales"] > 0, (df["Profit"] / df["Net_Sales"]) * 100, 0)
df["Month"] = df["Order_Date"].dt.month
df["Month_Name"] = df["Order_Date"].dt.strftime("%b")

# 5. IQR Outlier Detection
q1, q3 = df["Net_Sales"].quantile([0.25, 0.75])
iqr = q3 - q1
outliers = df[(df["Net_Sales"] < q1 - 1.5 * iqr) | (df["Net_Sales"] > q3 + 1.5 * iqr)]
print(f"IQR Outliers detected in Net_Sales: {len(outliers)}")

# 6. Summary Aggregations & Correlation Matrix
print("\n--- Region Summary ---")
print(df.groupby("Region")[["Net_Sales", "Profit"]].sum().sort_values("Net_Sales", ascending=False))

print("\n--- Region x Category Pivot (Net Sales) ---")
print(pd.pivot_table(df, values="Net_Sales", index="Region", columns="Category", aggfunc="sum", fill_value=0).round(0))

print("\n--- Correlation Matrix ---")
print(df[["Units", "Unit_Price", "Discount", "Net_Sales", "Profit", "Profit_Margin_Pct"]].corr().round(2))
