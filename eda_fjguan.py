import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    from io import BytesIO

    import marimo as mo
    import pandas as pd

    return mo, pd


@app.cell
def _(pd):
    csv_path = "orlando_attraction_history_2026-11-07_2026-12-06.csv"

    park_csv = pd.read_csv(csv_path, dtype={"park_id": "string", "attraction_id": "string"},)
    return (park_csv,)


@app.cell
def _(mo, park_csv):
    park_names = sorted(park_csv["park"].dropna().unique())
    park_selector = mo.ui.dropdown(
        options=park_names,
        value=park_names[0],
        searchable=True,
        label="Select a park",
    )
    park_selector
    return (park_selector,)


@app.cell
def _(mo, park_csv, park_selector):
    selected_park_name = park_selector.value
    selected_park_data = park_csv.loc[park_csv["park"].eq(selected_park_name)].reset_index(drop=True)

    mo.vstack([mo.md(f"### {selected_park_name}\n{len(selected_park_data):,} records"), mo.ui.table(selected_park_data, pagination=True, selection=None),
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # EDA
    """)


@app.cell
def _(mo, park_csv):
    # All Parks 
    park_summary = (
        park_csv.groupby("park", as_index=False)
        .agg(
            Records=("date", "size"),
            Attractions=("attraction_id", "nunique"),
            Days=("date", "nunique"),
            Start_Date=("date", "min"),
            End_Date=("date", "max"),
        )
        .sort_values("park")
        .reset_index(drop=True)
    )

    mo.ui.table(park_summary, selection=None)


@app.cell
def _(mo, park_csv):
    missing_by_park = (
        park_csv.isna()
        .groupby(park_csv["park"])
        .mean()
        .mul(100)
        .drop(columns="park")
        .round(2)
    )

    mo.ui.table(missing_by_park.reset_index())


@app.cell
def _(park_csv):
    parks_to_drop = [
        "Disney's Blizzard Beach Water Park",
        "Disney's Typhoon Lagoon Water Park",
        "EPCOT"
    ]

    park_csv_dropped = park_csv[~park_csv["park"].isin(parks_to_drop)].reset_index(drop=True)
    return (park_csv_dropped,)


@app.cell
def _(mo, park_csv_dropped):
    missing_by_park_ = (
        park_csv_dropped.isna()
        .groupby(park_csv_dropped["park"])
        .mean()
        .mul(100)
        .drop(columns="park")
        .round(2)
    )

    mo.ui.table(missing_by_park_.reset_index())


@app.cell
def _(park_csv_dropped):
    park_csv_dropped.columns.tolist()


@app.cell
def _(park_csv_dropped):
    drop_now = ['firstOperatingAt', 'lastClosedAt', "showCount"]
    park_csv_cleaned = park_csv_dropped.drop(columns=drop_now)
    return (park_csv_cleaned,)


@app.cell
def _(park_csv, park_csv_cleaned, pd):
    _park_dates = pd.to_datetime(
        park_csv["date"].astype("string").str.strip().str[:10],
        format="%Y-%m-%d",
        errors="coerce",
    )

    park_csv_with_dates = park_csv_cleaned.assign(
        day_of_week=_park_dates.dt.day_name(),
        is_thanksgiving=(
            _park_dates.dt.month.eq(11)
            & _park_dates.dt.dayofweek.eq(3)
            & _park_dates.dt.day.between(22, 28)
        ).astype("boolean").mask(_park_dates.isna()),
    )
    park_csv_with_dates


@app.cell
def _(mo, park_csv_cleaned, pd):
    _dates = pd.to_datetime(
        park_csv_cleaned["date"].astype("string").str.strip().str[:10],
        format="%Y-%m-%d",
        errors="coerce",
    )

    df_clean = park_csv_cleaned.assign(
        date=_dates,
        day_of_week=_dates.dt.day_name(),
        is_thanksgiving=(
            _dates.dt.month.eq(11)
            & _dates.dt.dayofweek.eq(3)
            & _dates.dt.day.between(22, 28)
        ),
        is_holiday_week=_dates.between("2026-11-25", "2026-11-29"),
    ).dropna(subset=["date"])

    numeric_cols = [
        c
        for c in df_clean.select_dtypes(include="number").columns
        if c not in ["park_id", "attraction_id"]
    ]

    daily_park_df = (
        df_clean.groupby(["park", "date", "day_of_week", "is_holiday_week"], as_index=False)[numeric_cols]
        .mean()
        .sort_values(["park", "date"])
    )

    available_parks = sorted(daily_park_df["park"].unique())

    park_multiselect = mo.ui.multiselect(
        options=available_parks,
        value=available_parks,
        label="Select parks to plot",
    )

    metric_selector = mo.ui.dropdown(
        options=numeric_cols,
        value=numeric_cols[0] if numeric_cols else None,
        label="Select metric to plot",
    )

    mo.vstack([
        mo.hstack([park_multiselect, metric_selector], justify="start", gap=2),
        mo.ui.table(daily_park_df.head(15), selection=None),
    ])
    return daily_park_df, metric_selector, numeric_cols, park_multiselect


@app.cell
def _(daily_park_df, metric_selector, park_multiselect, pd):
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    metric = metric_selector.value
    selected_parks = park_multiselect.value

    filtered_df = daily_park_df[daily_park_df["park"].isin(selected_parks)]

    fig, ax = plt.subplots(figsize=(12, 5))

    for park_name, group in filtered_df.groupby("park"):
        group = group.set_index("date").asfreq("D")
        ax.plot(group.index, group[metric], marker="o", linewidth=2, markersize=4, label=park_name)

    ax.axvspan(
        pd.Timestamp("2026-11-25"),
        pd.Timestamp("2026-11-29"),
        color="orange",
        alpha=0.18,
        label="Thanksgiving Window (Nov 25–29)",
    )

    ax.set_title(f"Daily {metric} by Park (Nov 7 – Dec 6, 2026)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel(metric)
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n(%a)"))
    ax.grid(True, linestyle="--", alpha=0.4)
    if selected_parks:
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()

    fig
    return (plt,)


@app.cell
def _(daily_park_df, mo, numeric_cols):
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
    from statsmodels.tsa.stattools import adfuller

    arima_park_selector = mo.ui.dropdown(
        options=sorted(daily_park_df["park"].unique()),
        value=sorted(daily_park_df["park"].unique())[0],
        searchable=True,
        label="Select Park for ARIMA",
    )

    arima_metric_selector = mo.ui.dropdown(
        options=numeric_cols,
        value=numeric_cols[0],
        label="Select Target Metric",
    )

    mo.hstack([arima_park_selector, arima_metric_selector], justify="start", gap=2)
    return (
        adfuller,
        arima_metric_selector,
        arima_park_selector,
        plot_acf,
        plot_pacf,
    )


@app.cell
def _(
    adfuller,
    arima_metric_selector,
    arima_park_selector,
    daily_park_df,
    mo,
    plot_acf,
    plot_pacf,
    plt,
):
    target_park = arima_park_selector.value
    target_metric = arima_metric_selector.value

    # Filter to single park, sort chronologically, and enforce daily frequency
    park_ts = (
        daily_park_df[daily_park_df["park"] == target_park]
        .sort_values("date")
        .set_index("date")
        .asfreq("D")
    )

    # Interpolate any missing day if present
    park_ts[target_metric] = park_ts[target_metric].interpolate(method="linear")
    park_ts["is_holiday_week"] = park_ts["is_holiday_week"].fillna(False).astype(int)

    # Chronological split: train on first 23 days, hold out final 7 days (Nov 30 - Dec 6)
    test_days = 7
    train_df = park_ts.iloc[:-test_days]
    test_df = park_ts.iloc[-test_days:]

    # ADF Stationarity Test on raw and first-differenced training series
    adf_raw = adfuller(train_df[target_metric])
    adf_diff = adfuller(train_df[target_metric].diff().dropna())

    stationarity_summary = mo.md(
        f"""
        ### Stationarity Check: {target_park} ({target_metric})
        * **Raw Series ADF p-value:** `{adf_raw[1]:.4f}` {"(Stationary -> d=0)" if adf_raw[1] < 0.05 else "(Non-stationary -> try d=1)"}
        * **1st Differenced ADF p-value:** `{adf_diff[1]:.4f}` {"(Stationary -> d=1 confirmed)" if adf_diff[1] < 0.05 else "(Still non-stationary)"}
        """
    )

    # ACF & PACF plots (max lags = 10 due to 23-day training length)
    fig_acf, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    plot_acf(train_df[target_metric].diff().dropna(), lags=10, ax=axes[0], title="ACF (1st Difference)")
    plot_pacf(train_df[target_metric].diff().dropna(), lags=10, ax=axes[1], title="PACF (1st Difference)")
    plt.tight_layout()

    mo.vstack([stationarity_summary, fig_acf])
    return target_metric, target_park, test_days, test_df, train_df


@app.cell
def _(mo, plt, target_metric, target_park, test_days, test_df, train_df):
    import numpy as np
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    y_train = train_df[target_metric]
    y_test = test_df[target_metric]
    X_train = train_df[["is_holiday_week"]]
    X_test = test_df[["is_holiday_week"]]

    # 1. Standard ARIMA(1, 1, 1)
    arima_model = ARIMA(y_train, order=(1, 1, 1)).fit()
    arima_pred = arima_model.forecast(steps=test_days)

    # 2. SARIMAX with weekly seasonality (s=7) + Thanksgiving exogenous flag
    sarimax_model = SARIMAX(
        y_train,
        exog=X_train,
        order=(1, 1, 1),
        seasonal_order=(1, 0, 0, 7),
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False)
    sarimax_pred = sarimax_model.forecast(steps=test_days, exog=X_test)

    # Evaluate accuracy on the 7-day test window
    metrics_md = mo.md(
        f"""
        ### 7-Day Test Set Forecast Accuracy ({target_park})
        | Model | MAE | RMSE | AIC |
        | :--- | :---: | :---: | :---: |
        | **ARIMA(1,1,1)** | {mean_absolute_error(y_test, arima_pred):.2f} | {np.sqrt(mean_squared_error(y_test, arima_pred)):.2f} | {arima_model.aic:.1f} |
        | **SARIMAX(1,1,1)(1,0,0,7) + Holiday** | {mean_absolute_error(y_test, sarimax_pred):.2f} | {np.sqrt(mean_squared_error(y_test, sarimax_pred)):.2f} | {sarimax_model.aic:.1f} |
        """
    )

    # Plot actuals vs. forecasts
    fig_fc, ax_fc = plt.subplots(figsize=(11, 4.5))
    ax_fc.plot(y_train.index, y_train, label="Train (Actual)", marker="o", color="#2b5c8f")
    ax_fc.plot(y_test.index, y_test, label="Test (Actual)", marker="o", color="#1b9e77", linewidth=2)
    ax_fc.plot(y_test.index, arima_pred, label="ARIMA(1,1,1) Forecast", linestyle="--", marker="s", color="#d95f02")
    ax_fc.plot(y_test.index, sarimax_pred, label="SARIMAX + Holiday Forecast", linestyle="-.", marker="^", color="#7570b3")

    ax_fc.axvline(y_test.index[0], color="gray", linestyle=":", label="Train/Test Split")
    ax_fc.set_title(f"{target_park} — {target_metric} Forecast (Nov 30 – Dec 6, 2026)", fontweight="bold")
    ax_fc.set_ylabel(target_metric)
    ax_fc.grid(True, linestyle="--", alpha=0.4)
    ax_fc.legend()
    plt.tight_layout()

    mo.vstack([metrics_md, fig_fc, mo.plain_text(str(arima_model.summary()))])


@app.cell
def _():
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
