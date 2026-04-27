"""
Supply Chain Demand Forecasting & Inventory Dashboard Pipeline
==============================================================
Dataset: Kaggle "Store Item Demand Forecasting Challenge"
Download: https://www.kaggle.com/c/demand-forecasting-kernels-only/data
Place 'train.csv' in the same directory as this script.
 
Requirements:
    pip install pandas numpy scikit-learn prophet matplotlib seaborn
"""

import pandas as pd
import numpy as np
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
import warnings, os
warnings.filterwarnings('ignore')

# ============================================================
# 1. DATA INGESTION & CLEANING
# ============================================================

def load_and_clean(path="train.csv"):
    """Load raw data, parse dates, handle missing values."""
    df = pd.read_csv(path, parse_dates=["date"])
    df.columns = [c.strip().lower() for c in df.columns]

    # Basic quality checks
    print(f"Raw records:        {len(df):,}")
    print(f"Date range:         {df['date'].min().date()} to {df['date'].max().date()}")
    print(f"Stores:             {df['store'].nunique()}")
    print(f"Items:              {df['item'].nunique()}")
    print(f"Missing values:     {df.isnull().sum().sum()}")

    # Remove duplicates if any
    before = len(df)
    df = df.drop_duplicates(subset=["date", "store", "item"])
    print(f"Duplicates removed: {before - len(df)}")

    return df


# ============================================================
# 2. FEATURE ENGINEERING
# ============================================================

def engineer_features(df):
    """Create time-based and rolling features for analysis."""
    df = df.copy()

    # Time features
    df["year"]         = df["date"].dt.year
    df["month"]        = df["date"].dt.month
    df["week"]         = df["date"].dt.isocalendar().week.astype(int)
    df["day_of_week"]  = df["date"].dt.dayofweek
    df["is_weekend"]   = df["day_of_week"].isin([5, 6]).astype(int)
    df["quarter"]      = df["date"].dt.quarter

    # Rolling features per store-item (7-day and 30-day)
    df = df.sort_values(["store", "item", "date"])
    grp = df.groupby(["store", "item"])["sales"]
    df["rolling_7d_avg"]  = grp.transform(lambda x: x.rolling(7, min_periods=1).mean())
    df["rolling_30d_avg"] = grp.transform(lambda x: x.rolling(30, min_periods=1).mean())
    df["rolling_7d_std"]  = grp.transform(lambda x: x.rolling(7, min_periods=1).std()).fillna(0)

    print(f"\nFeatures engineered: {len(df.columns)} columns")
    return df


# ============================================================
# 3. AGGREGATE TO WEEKLY LEVEL
# ============================================================

def aggregate_weekly(df):
    """Aggregate daily sales to weekly for forecasting & dashboarding."""
    df = df.copy()
    df["week_start"] = df["date"] - pd.to_timedelta(df["date"].dt.dayofweek, unit="D")

    weekly = df.groupby(["store", "item", "week_start"]).agg(
        weekly_sales    = ("sales", "sum"),
        avg_daily_sales = ("sales", "mean"),
        max_daily_sales = ("sales", "max"),
        min_daily_sales = ("sales", "min"),
        std_daily_sales = ("sales", "std"),
    ).reset_index()

    weekly["std_daily_sales"] = weekly["std_daily_sales"].fillna(0)
    print(f"Weekly records:     {len(weekly):,}")
    return weekly


# ============================================================
# 4. DEMAND FORECASTING WITH PROPHET
# ============================================================

def forecast_demand(weekly, store_id=1, item_id=1, forecast_weeks=12):
    """
    Train Prophet on one store-item combo and forecast future demand.
    Returns: train actuals, test actuals, forecast df, and metrics.
    """
    subset = weekly[
        (weekly["store"] == store_id) & (weekly["item"] == item_id)
    ][["week_start", "weekly_sales"]].copy()

    subset.columns = ["ds", "y"]
    subset = subset.sort_values("ds").reset_index(drop=True)

    # Train/test split — last 12 weeks as test
    split_idx = len(subset) - forecast_weeks
    train = subset.iloc[:split_idx]
    test  = subset.iloc[split_idx:]

    # Fit Prophet
    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,  # already aggregated to weekly
        daily_seasonality=False,
        changepoint_prior_scale=0.05,
    )
    model.fit(train)

    # Predict on test period + future
    future = model.make_future_dataframe(periods=forecast_weeks * 2, freq="W-MON")
    forecast = model.predict(future)

    # Metrics on test set
    test_pred = forecast[forecast["ds"].isin(test["ds"])]
    if len(test_pred) > 0 and len(test) > 0:
        merged = test.merge(test_pred[["ds", "yhat"]], on="ds")
        mae  = mean_absolute_error(merged["y"], merged["yhat"])
        mape = mean_absolute_percentage_error(merged["y"], merged["yhat"]) * 100
    else:
        mae, mape = None, None

    print(f"\nForecast for Store {store_id}, Item {item_id}:")
    print(f"  Training records: {len(train)}")
    print(f"  Test records:     {len(test)}")
    if mae is not None:
        print(f"  MAE:              {mae:.2f}")
        print(f"  MAPE:             {mape:.2f}%")

    return train, test, forecast, {"mae": mae, "mape": mape}


def forecast_all_items(weekly, stores=None, items=None, forecast_weeks=12):
    """
    Run forecasts across multiple store-item combos.
    Returns a consolidated forecast dataframe.
    """
    if stores is None:
        stores = sorted(weekly["store"].unique())[:3]   # Top 3 stores
    if items is None:
        items = sorted(weekly["item"].unique())[:10]     # Top 10 items

    all_forecasts = []
    all_metrics   = []

    total = len(stores) * len(items)
    print(f"\nForecasting {total} store-item combinations...")

    for s in stores:
        for i in items:
            try:
                _, _, fc, metrics = forecast_demand(
                    weekly, store_id=s, item_id=i,
                    forecast_weeks=forecast_weeks
                )
                fc["store"] = s
                fc["item"]  = i
                all_forecasts.append(fc[["ds", "yhat", "yhat_lower", "yhat_upper", "store", "item"]])
                all_metrics.append({"store": s, "item": i, **metrics})
            except Exception as e:
                print(f"  Skipped Store {s} Item {i}: {e}")

    forecast_df = pd.concat(all_forecasts, ignore_index=True)
    metrics_df  = pd.DataFrame(all_metrics)

    print(f"\nForecasts generated: {len(forecast_df):,} rows")
    print(f"Avg MAPE:            {metrics_df['mape'].mean():.2f}%")

    return forecast_df, metrics_df


# ============================================================
# 5. INVENTORY METRICS & STOCKOUT RISK
# ============================================================

def compute_inventory_metrics(weekly, lead_time_days=7, service_level=0.95):
    """
    Compute inventory KPIs per store-item:
    - Average weekly demand
    - Demand variability (std)
    - Safety stock (based on service level)
    - Reorder point
    - Stockout risk score (0-100)
    """
    from scipy.stats import norm
    z_score = norm.ppf(service_level)  # ~1.645 for 95%

    metrics = weekly.groupby(["store", "item"]).agg(
        avg_weekly_demand  = ("weekly_sales", "mean"),
        std_weekly_demand  = ("weekly_sales", "std"),
        max_weekly_demand  = ("weekly_sales", "max"),
        total_weeks        = ("weekly_sales", "count"),
        total_sales        = ("weekly_sales", "sum"),
    ).reset_index()

    metrics["std_weekly_demand"] = metrics["std_weekly_demand"].fillna(0)

    # Lead time in weeks
    lt_weeks = lead_time_days / 7.0

    # Safety stock = z * std * sqrt(lead_time)
    metrics["safety_stock"] = (
        z_score * metrics["std_weekly_demand"] * np.sqrt(lt_weeks)
    ).round(0)

    # Reorder point = (avg_demand * lead_time) + safety_stock
    metrics["reorder_point"] = (
        metrics["avg_weekly_demand"] * lt_weeks + metrics["safety_stock"]
    ).round(0)

    # Coefficient of variation as stockout risk proxy (0-100 scale)
    metrics["demand_cv"] = (
        metrics["std_weekly_demand"] / metrics["avg_weekly_demand"].replace(0, np.nan)
    ).fillna(0)
    metrics["stockout_risk_score"] = (
        metrics["demand_cv"] / metrics["demand_cv"].max() * 100
    ).round(1)

    # Risk category
    metrics["risk_category"] = pd.cut(
        metrics["stockout_risk_score"],
        bins=[0, 33, 66, 100],
        labels=["Low", "Medium", "High"],
        include_lowest=True,
    )

    print(f"\nInventory metrics computed for {len(metrics)} store-item combos")
    print(f"High-risk items:    {(metrics['risk_category'] == 'High').sum()}")
    print(f"Medium-risk items:  {(metrics['risk_category'] == 'Medium').sum()}")
    print(f"Low-risk items:     {(metrics['risk_category'] == 'Low').sum()}")

    return metrics


# ============================================================
# 6. VARIANCE ANALYSIS (ACTUAL vs FORECAST)
# ============================================================

def variance_analysis(weekly, forecast_df):
    """Compare actuals vs forecasts and compute variance metrics."""
    fc = forecast_df.rename(columns={"ds": "week_start", "yhat": "forecasted_sales"})
    fc["week_start"] = pd.to_datetime(fc["week_start"])

    merged = weekly.merge(
        fc[["week_start", "store", "item", "forecasted_sales", "yhat_lower", "yhat_upper"]],
        on=["week_start", "store", "item"],
        how="inner",
    )

    merged["variance"]     = merged["weekly_sales"] - merged["forecasted_sales"]
    merged["variance_pct"] = (
        merged["variance"] / merged["forecasted_sales"].replace(0, np.nan) * 100
    ).round(2)
    merged["within_bounds"] = (
        (merged["weekly_sales"] >= merged["yhat_lower"]) &
        (merged["weekly_sales"] <= merged["yhat_upper"])
    )

    print(f"\nVariance analysis:")
    print(f"  Records compared:     {len(merged):,}")
    print(f"  Mean variance:        {merged['variance'].mean():.2f}")
    print(f"  Mean absolute var %:  {merged['variance_pct'].abs().mean():.2f}%")
    print(f"  Within CI bounds:     {merged['within_bounds'].mean()*100:.1f}%")

    return merged


# ============================================================
# 7. EXPORT FOR POWER BI
# ============================================================

def export_for_powerbi(weekly, forecast_df, inv_metrics, variance_df, out_dir="powerbi_data"):
    """Export all analytical tables as CSV for Power BI ingestion."""
    os.makedirs(out_dir, exist_ok=True)

    files = {
        "weekly_sales.csv":       weekly,
        "forecasts.csv":          forecast_df,
        "inventory_metrics.csv":  inv_metrics,
        "variance_analysis.csv":  variance_df,
    }

    for fname, df in files.items():
        path = os.path.join(out_dir, fname)
        df.to_csv(path, index=False)
        print(f"Exported: {path} ({len(df):,} rows)")

    # Store-level summary for dashboard overview page
    store_summary = weekly.groupby("store").agg(
        total_sales       = ("weekly_sales", "sum"),
        avg_weekly_sales  = ("weekly_sales", "mean"),
        total_weeks       = ("week_start", "nunique"),
        num_items         = ("item", "nunique"),
    ).reset_index()

    store_path = os.path.join(out_dir, "store_summary.csv")
    store_summary.to_csv(store_path, index=False)
    print(f"Exported: {store_path} ({len(store_summary)} rows)")

    # Monthly trend for time-series visuals
    monthly = weekly.copy()
    monthly["month"] = monthly["week_start"].dt.to_period("M").dt.to_timestamp()
    monthly_agg = monthly.groupby(["store", "item", "month"]).agg(
        monthly_sales = ("weekly_sales", "sum"),
    ).reset_index()

    monthly_path = os.path.join(out_dir, "monthly_trends.csv")
    monthly_agg.to_csv(monthly_path, index=False)
    print(f"Exported: {monthly_path} ({len(monthly_agg):,} rows)")

    print(f"\nAll files exported to '{out_dir}/' — ready for Power BI import.")


# ============================================================
# 8. MAIN PIPELINE
# ============================================================

def main():
    print("=" * 60)
    print("SUPPLY CHAIN DEMAND FORECASTING PIPELINE")
    print("=" * 60)

    # Step 1: Load & clean
    print("\n--- Step 1: Data Ingestion & Cleaning ---")
    df = load_and_clean("train.csv")

    # Step 2: Feature engineering
    print("\n--- Step 2: Feature Engineering ---")
    df = engineer_features(df)

    # Step 3: Weekly aggregation
    print("\n--- Step 3: Weekly Aggregation ---")
    weekly = aggregate_weekly(df)

    # Step 4: Demand forecasting
    print("\n--- Step 4: Demand Forecasting ---")
    forecast_df, metrics_df = forecast_all_items(
        weekly,
        stores=[1, 2, 3],      # Forecast for 3 stores
        items=list(range(1, 11)), # and 10 items
        forecast_weeks=12,
    )

    # Step 5: Inventory metrics
    print("\n--- Step 5: Inventory Metrics & Stockout Risk ---")
    inv_metrics = compute_inventory_metrics(weekly)

    # Step 6: Variance analysis
    print("\n--- Step 6: Variance Analysis ---")
    variance_df = variance_analysis(weekly, forecast_df)

    # Step 7: Export for Power BI
    print("\n--- Step 7: Export for Power BI ---")
    export_for_powerbi(weekly, forecast_df, inv_metrics, variance_df)

    # Summary
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print(f"  Avg MAPE across forecasts: {metrics_df['mape'].mean():.2f}%")
    print(f"  High-risk items:           {(inv_metrics['risk_category'] == 'High').sum()}")
    print(f"  Files exported:            6 CSVs in powerbi_data/")


if __name__ == "__main__":
    main()