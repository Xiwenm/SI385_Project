import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns

    return mo, pd, plt, sns


@app.cell
def _(pd):
    df = pd.read_csv(
        'orlando_attraction_history_2026-11-07_2026-12-06.csv',
        dtype={'park_id': 'string', 'attraction_id': 'string'}
    )
    df
    return (df,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Exploratory Data Analysis

    ## Dataset Overview
    """)
    return


@app.cell
def _(df, mo):
    park_summary = (
        df.groupby(['resort', 'park'], as_index=False)
        .agg(
            Records=('date', 'size'),
            Attractions=('attraction_id', 'nunique'),
            Days=('date', 'nunique'),
            Start_Date=('date', 'min'),
            End_Date=('date', 'max')
        )
    )
    mo.ui.table(park_summary, selection=None)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Missing Data
    """)
    return


@app.cell
def _(df, mo):
    missing_summary = (
        df.groupby(['resort', 'park'], as_index=False)
        .agg(
            Total_Records=('standby.mean', 'size'),
            Valid_Records=('standby.mean', 'count')
        )
    )
    missing_summary['Missing_Records'] = missing_summary['Total_Records'] - missing_summary['Valid_Records']
    missing_summary['Missing_Pct'] = (missing_summary['Missing_Records'] / missing_summary['Total_Records'] * 100).round(2)
    mo.ui.table(missing_summary, selection=None)
    return


@app.cell
def _(df, mo):
    attraction_missing = (
        df.groupby(['resort', 'park', 'attraction_id', 'attraction'], as_index=False)
        .agg(
            Total_Records=('standby.mean', 'size'),
            Valid_Records=('standby.mean', 'count')
        )
    )
    attraction_missing['Missing_Pct'] = ((attraction_missing['Total_Records'] - attraction_missing['Valid_Records']) / attraction_missing['Total_Records'] * 100).round(2)
    mo.ui.table(attraction_missing.sort_values('Missing_Pct', ascending=False), selection=None)
    return (attraction_missing,)


@app.cell
def _(attraction_missing, mo):
    fully_missing = (
        attraction_missing[attraction_missing['Missing_Pct'] == 100]
        .groupby(['resort', 'park'])
        .size()
        .reset_index(name='Fully_Missing_Attractions')
    )
    mo.ui.table(fully_missing, selection=None)
    return


@app.cell
def _(attraction_missing, mo):
    epcot_missing = attraction_missing[
        (attraction_missing['park'] == 'EPCOT') &
        (attraction_missing['Valid_Records'] == 0)
    ]
    mo.ui.table(epcot_missing, selection=None)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Data Cleaning
    """)
    return


@app.cell
def _(df, pd):
    parks_to_drop = [
        "Disney's Blizzard Beach Water Park",
        "Disney's Typhoon Lagoon Water Park"
    ]
    df_clean = df[~df['park'].isin(parks_to_drop)].copy()
    df_clean = df_clean.dropna(subset=['standby.mean'])
    df_clean['date'] = pd.to_datetime(df_clean['date'])
    df_clean = df_clean.sort_values('date').reset_index(drop=True)
    df_clean
    return (df_clean,)


@app.cell
def _(df_clean, mo):
    clean_summary = (
        df_clean.groupby(['resort', 'park'], as_index=False)
        .agg(
            Records=('date', 'size'),
            Attractions=('attraction_id', 'nunique'),
            Days=('date', 'nunique')
        )
    )
    mo.ui.table(clean_summary, selection=None)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Wait-Time Distributions
    """)
    return


@app.cell
def _(df_clean, mo):
    wait_summary = (
        df_clean.groupby('resort')['standby.mean']
        .describe()
        .round(2)
        .reset_index()
    )
    mo.ui.table(wait_summary, selection=None)
    return


@app.cell
def _(df_clean, plt, sns):
    fig_wait, ax_wait = plt.subplots(figsize=(10, 5))
    sns.boxplot(
        data=df_clean,
        x='standby.mean',
        y='resort',
        ax=ax_wait
    )
    ax_wait.set_title('Daily Mean Wait-Time Distributions by Resort')
    ax_wait.set_xlabel('Wait Time (Minutes)')
    ax_wait.set_ylabel('Resort')
    fig_wait
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Outlier Investigation
    """)
    return


@app.cell
def _(df_clean, mo):
    highest_waits = df_clean.nlargest(10, 'standby.mean')[
        ['date', 'park', 'attraction', 'standby.mean']
    ]
    mo.ui.table(highest_waits, selection=None)
    return


@app.cell
def _(df_clean, mo):
    lowest_waits = df_clean.nsmallest(10, 'standby.mean')[
        ['date', 'park', 'attraction', 'standby.mean']
    ]
    mo.ui.table(lowest_waits, selection=None)
    return


@app.cell
def _(df_clean):
    quality_checks = {
        'Negative wait times': (df_clean['standby.mean'] < 0).sum(),
        'Zero wait times': (df_clean['standby.mean'] == 0).sum(),
        'Duplicate attraction-days': df_clean.duplicated(
            subset=['park_id', 'attraction_id', 'date']
        ).sum()
    }
    quality_checks
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Daily Reporting Consistency
    """)
    return


@app.cell
def _(df_clean, mo):
    daily_reporting = (
        df_clean.groupby(['resort', 'date'], as_index=False)
        .agg(Reporting_Attractions=('attraction_id', 'nunique'))
    )
    mo.ui.table(daily_reporting, selection=None)
    return (daily_reporting,)


@app.cell
def _(daily_reporting, plt, sns):
    fig_reporting, ax_reporting = plt.subplots(figsize=(12, 5))
    sns.lineplot(
        data=daily_reporting,
        x='date',
        y='Reporting_Attractions',
        hue='resort',
        marker='o',
        ax=ax_reporting
    )
    ax_reporting.set_title('Daily Number of Reporting Attractions')
    ax_reporting.set_xlabel('Date')
    ax_reporting.set_ylabel('Number of Attractions')
    ax_reporting.tick_params(axis='x', rotation=45)
    fig_reporting
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Daily Wait-Time Aggregation
    """)
    return


@app.cell
def _(df_clean, mo):
    daily_park = (
        df_clean.groupby(['resort', 'park', 'date'], as_index=False)
        .agg(Mean_Wait=('standby.mean', 'mean'))
    )
    mo.ui.table(daily_park, selection=None)
    return (daily_park,)


@app.cell
def _(daily_park, mo):
    daily_resort = (
        daily_park.groupby(['resort', 'date'], as_index=False)
        .agg(Mean_Wait=('Mean_Wait', 'mean'))
        .sort_values(['resort', 'date'])
        .reset_index(drop=True)
    )
    mo.ui.table(daily_resort, selection=None)
    return (daily_resort,)


@app.cell
def _(daily_resort, plt, sns):
    fig_daily, ax_daily = plt.subplots(figsize=(12, 5))
    sns.lineplot(
        data=daily_resort,
        x='date',
        y='Mean_Wait',
        hue='resort',
        marker='o',
        ax=ax_daily
    )
    ax_daily.set_title('Daily Average Wait Times by Resort')
    ax_daily.set_xlabel('Date')
    ax_daily.set_ylabel('Average Wait Time (Minutes)')
    ax_daily.tick_params(axis='x', rotation=45)
    fig_daily
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Universal Orlando Time-Series Analysis
    """)
    return


@app.cell
def _(daily_resort, mo):
    universal_daily = (
        daily_resort[daily_resort['resort'] == 'Universal Orlando Resort']
        .sort_values('date')
        .reset_index(drop=True)
    )
    mo.ui.table(universal_daily, selection=None)
    return (universal_daily,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Rolling Window Analysis
    """)
    return


@app.cell
def _(mo, universal_daily):
    universal_rolling = universal_daily.copy()
    universal_rolling['Rolling_3'] = universal_rolling['Mean_Wait'].rolling(window=3).mean()
    universal_rolling['Rolling_5'] = universal_rolling['Mean_Wait'].rolling(window=5).mean()
    universal_rolling['Rolling_7'] = universal_rolling['Mean_Wait'].rolling(window=7).mean()
    mo.ui.table(universal_rolling, selection=None)
    return (universal_rolling,)


@app.cell
def _(plt, universal_rolling):
    fig_rolling, ax_rolling = plt.subplots(figsize=(12, 5))
    ax_rolling.plot(universal_rolling['date'], universal_rolling['Mean_Wait'], label='Daily Average', color='gray', alpha=0.5, linestyle='--')
    ax_rolling.plot(universal_rolling['date'], universal_rolling['Rolling_3'], label='3-Day Rolling Average')
    ax_rolling.plot(universal_rolling['date'], universal_rolling['Rolling_5'], label='5-Day Rolling Average')
    ax_rolling.plot(universal_rolling['date'], universal_rolling['Rolling_7'], label='7-Day Rolling Average')
    ax_rolling.set_title('Universal Orlando: Rolling Average Wait Times')
    ax_rolling.set_xlabel('Date')
    ax_rolling.set_ylabel('Average Wait Time (Minutes)')
    ax_rolling.tick_params(axis='x', rotation=45)
    ax_rolling.legend()
    fig_rolling
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Autocorrelation Analysis
    """)
    return


@app.cell
def _():
    from statsmodels.graphics.tsaplots import plot_acf

    return (plot_acf,)


@app.cell
def _(plot_acf, plt, universal_daily):
    fig_acf, ax_acf = plt.subplots(figsize=(10, 5))
    plot_acf(universal_daily['Mean_Wait'], lags=10, ax=ax_acf)
    ax_acf.set_title('Universal Orlando: Autocorrelation of Daily Wait Times')
    ax_acf.set_xlabel('Lag (Days)')
    ax_acf.set_ylabel('Autocorrelation')
    fig_acf
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## ARIMA Analysis
    """)
    return


@app.cell
def _():
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.stattools import adfuller
    from statsmodels.graphics.tsaplots import plot_pacf

    return ARIMA, adfuller, plot_pacf


@app.cell
def _(universal_daily):
    universal_series = universal_daily.set_index('date')['Mean_Wait'].asfreq('D')
    universal_train = universal_series.iloc[:25]
    universal_test = universal_series.iloc[25:]
    print('Training observations:', len(universal_train))
    print('Testing observations:', len(universal_test))
    return universal_test, universal_train


@app.cell
def _(adfuller, universal_train):
    universal_adf = adfuller(universal_train)
    print('ADF Statistic:', round(universal_adf[0], 4))
    print('P-value:', round(universal_adf[1], 4))
    return


@app.cell
def _(adfuller, universal_train):
    universal_diff = universal_train.diff().dropna()
    universal_adf_diff = adfuller(universal_diff)
    print('ADF Statistic:', round(universal_adf_diff[0], 4))
    print('P-value:', round(universal_adf_diff[1], 4))
    return (universal_diff,)


@app.cell
def _(plot_acf, plot_pacf, plt, universal_diff):
    fig_params, ax_params = plt.subplots(1, 2, figsize=(12, 4))
    plot_acf(universal_diff, lags=10, ax=ax_params[0])
    plot_pacf(universal_diff, lags=10, ax=ax_params[1], method='ywm')
    ax_params[0].set_title('ACF of Differenced Wait Times')
    ax_params[1].set_title('PACF of Differenced Wait Times')
    fig_params.tight_layout()
    fig_params
    return


@app.cell
def _(ARIMA, mo, pd, universal_train):
    universal_orders = [(0,1,0), (1,1,0), (0,1,1), (1,0,0)]
    universal_models = {}
    universal_model_results = []

    for _order in universal_orders:
        _model = ARIMA(universal_train, order=_order).fit()
        universal_models[_order] = _model
        universal_model_results.append({
            'Model': str(_order),
            'AIC': _model.aic,
            'BIC': _model.bic,
            'Converged': _model.mle_retvals['converged']
        })

    universal_model_comparison = pd.DataFrame(universal_model_results).round(2)
    mo.ui.table(universal_model_comparison, selection=None)
    return (universal_models,)


@app.cell
def _(mo, pd, universal_models, universal_test):
    universal_best_model = universal_models[(0,1,0)]
    universal_forecast = universal_best_model.forecast(steps=5)
    universal_predictions = pd.DataFrame({
        'Actual': universal_test,
        'Predicted': universal_forecast
    })
    mo.ui.table(universal_predictions.round(2).reset_index(), selection=None)
    return universal_best_model, universal_forecast


@app.cell
def _(plt, universal_forecast, universal_test, universal_train):
    fig_forecast, ax_forecast = plt.subplots(figsize=(12, 5))
    ax_forecast.plot(universal_train.index, universal_train, label='Training Data', color='gray')
    ax_forecast.plot(universal_test.index, universal_test, label='Actual Wait Times', marker='o')
    ax_forecast.plot(universal_forecast.index, universal_forecast, label='Predicted Wait Times', marker='o', linestyle='--')
    ax_forecast.axvline(universal_train.index[-1], color='gray', linestyle=':')
    ax_forecast.set_title('Universal Orlando: ARIMA Forecast vs. Actual')
    ax_forecast.set_xlabel('Date')
    ax_forecast.set_ylabel('Average Wait Time (Minutes)')
    ax_forecast.tick_params(axis='x', rotation=45)
    ax_forecast.legend()
    fig_forecast
    return


@app.cell
def _(universal_forecast, universal_test):
    universal_errors = universal_test - universal_forecast
    universal_mae = universal_errors.abs().mean()
    universal_rmse = (universal_errors.pow(2).mean()) ** 0.5
    print('MAE:', round(universal_mae, 2))
    print('RMSE:', round(universal_rmse, 2))
    return (universal_mae,)


@app.cell
def _(pd, universal_mae, universal_test, universal_train):
    universal_baseline = pd.Series(
        universal_train.iloc[-1],
        index=universal_test.index
    )
    universal_baseline_mae = (universal_test - universal_baseline).abs().mean()
    print('ARIMA MAE:', round(universal_mae, 2))
    print('Baseline MAE:', round(universal_baseline_mae, 2))
    return


@app.cell
def _(plot_acf, plt, universal_best_model):
    universal_residuals = universal_best_model.resid.iloc[1:]
    fig_residuals, ax_residuals = plt.subplots(1, 2, figsize=(12, 4))
    ax_residuals[0].plot(universal_residuals.index, universal_residuals, marker='o')
    ax_residuals[0].axhline(0, color='gray', linestyle='--')
    ax_residuals[0].set_title('Universal ARIMA Residuals')
    ax_residuals[0].set_ylabel('Residual (Minutes)')
    ax_residuals[0].tick_params(axis='x', rotation=45)
    plot_acf(universal_residuals, lags=10, ax=ax_residuals[1])
    ax_residuals[1].set_title('Residual Autocorrelation')
    fig_residuals.tight_layout()
    fig_residuals
    return (universal_residuals,)


@app.cell
def _(universal_residuals):
    from statsmodels.stats.diagnostic import acorr_ljungbox

    universal_ljungbox = acorr_ljungbox(
        universal_residuals,
        lags=[5],
        return_df=True
    )
    universal_ljungbox
    return


@app.cell
def _(mo, universal_best_model):
    universal_forecast_result = universal_best_model.get_forecast(steps=5)
    universal_forecast_ci = universal_forecast_result.conf_int(alpha=0.05)
    mo.ui.table(universal_forecast_ci.round(2).reset_index(), selection=None)
    return (universal_forecast_ci,)


@app.cell
def _(
    plt,
    universal_forecast,
    universal_forecast_ci,
    universal_test,
    universal_train,
):
    fig_uncertainty, ax_uncertainty = plt.subplots(figsize=(12, 5))
    ax_uncertainty.plot(universal_train.index, universal_train, label='Training Data', color='gray')
    ax_uncertainty.plot(universal_test.index, universal_test, label='Actual Wait Times', marker='o')
    ax_uncertainty.plot(universal_forecast.index, universal_forecast, label='Predicted Wait Times', marker='o', linestyle='--')
    ax_uncertainty.fill_between(
        universal_forecast_ci.index,
        universal_forecast_ci.iloc[:, 0],
        universal_forecast_ci.iloc[:, 1],
        alpha=0.2,
        label='95% Prediction Interval'
    )
    ax_uncertainty.axvline(universal_train.index[-1], color='gray', linestyle=':')
    ax_uncertainty.set_title('Universal Orlando: ARIMA Forecast with Uncertainty')
    ax_uncertainty.set_xlabel('Date')
    ax_uncertainty.set_ylabel('Average Wait Time (Minutes)')
    ax_uncertainty.tick_params(axis='x', rotation=45)
    ax_uncertainty.legend()
    fig_uncertainty
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
