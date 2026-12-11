import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from scipy import stats
    import statsmodels.api as sm
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.graphics.tsaplots import plot_acf

    return ARIMA, mdates, mo, np, pd, plot_acf, plt, sm


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Temporal Patterns in Theme Park Wait Times

    **SI 385 Final Project**

    **Team:** Quadruple A Battery

    **Members:** Faye Guan, Jessica Moon, Sean Park, Xiwen Mark

    **Study Period:** November 7 – December 5, 2026
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Question and Context

    **Research Question:** What temporal patterns exist in daily average posted standby wait times at Walt Disney World and Universal Orlando between November 7 and December 5, 2026, and to what extent are these patterns shared across resorts and predictable from historical observations?

    We investigate whether daily wait times move together, whether weekend and Thanksgiving patterns differ between resorts, and whether forecasting models outperform using the previous day's wait.

    Understanding these patterns could help visitors plan their trips and theme park operators anticipate fluctuations in wait times when managing staffing and operations.

    Our original research question examined how time of day, day of week, and individual attractions influence standby wait times. However, our original data source became unavailable, and the replacement dataset contained only one month of daily attraction-level summaries. We therefore narrowed our focus to short-term temporal patterns and forecasting performance at the resort level.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Exploratory Data Analysis

    ### 2.1 Dataset Overview and Missingness
    """)
    return


@app.cell
def _(pd):
    WAIT = 'standby.mean'

    raw_all = pd.read_csv(
        'orlando_attraction_history_2026-11-07_2026-12-06.csv',
        dtype={'park_id': 'string', 'attraction_id': 'string'},
        parse_dates=['date']
    )

    raw_all.head()
    return WAIT, raw_all


@app.cell
def _(WAIT, raw_all):
    park_overview = (
        raw_all.groupby(['resort', 'park'])
        .agg(
            rows=('date', 'size'),
            attractions=('attraction_id', 'nunique'),
            days=('date', 'nunique'),
            missing_waits=(WAIT, lambda s: s.isna().sum()),
            pct_wait_missing=(WAIT, lambda s: 100 * s.isna().mean())
        )
        .reset_index()
        .round(2)
    )

    park_overview
    return


@app.cell
def _(WAIT, raw_all):
    epcot_attr = (
        raw_all[raw_all['park'] == 'EPCOT']
        .groupby('attraction')
        .agg(
            days_with_wait=(WAIT, 'count'),
            mean_wait=(WAIT, 'mean'),
            median_operating_min=('operatingMinutes', 'median')
        )
        .sort_values('days_with_wait')
        .round(1)
        .reset_index()
    )

    epcot_attr
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The raw dataset contains 4,358 attraction-day observations across nine parks and 30 dates, with 1,207 (27.7%) missing standby waits. Both Disney water parks had entirely missing waits and were excluded. EPCOT's 52.12% missingness initially suggested excluding the park. However, attractions such as American Heritage Gallery and SeaBase Aquarium recorded operating times without posted waits, suggesting missingness was not entirely random. We therefore retained EPCOT's attractions with usable wait records.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.2 Incomplete Final Day
    """)
    return


@app.cell
def _(pd, raw_all):
    op_by_day = (
        raw_all[raw_all['operatingMinutes'] > 0]
        .assign(
            lastClosedAt=lambda d: pd.to_datetime(
                d['lastClosedAt'], errors='coerce', utc=True
            )
        )
        .groupby('date')
        .agg(
            median_operating_min=('operatingMinutes', 'median'),
            latest_close_utc=('lastClosedAt', 'max')
        )
        .tail(4)
        .reset_index()
    )

    op_by_day
    return (op_by_day,)


@app.cell
def _(mo, op_by_day):
    mo.md(f"""
    December 6 showed a median operating time of {op_by_day['median_operating_min'].iloc[-1]:.0f} minutes, compared with {op_by_day['median_operating_min'].iloc[:-1].median():.0f} minutes across the previous three days. The shorter operating times and earlier recorded closing timestamp suggest incomplete data collection. We excluded December 6 to avoid comparing a partial day with complete days, leaving 29 dates for analysis.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.3 Fixed-Panel Selection
    """)
    return


@app.cell
def _(WAIT, pd, raw_all):
    water_parks = [
        "Disney's Blizzard Beach Water Park",
        "Disney's Typhoon Lagoon Water Park"
    ]

    theme = raw_all[
        (~raw_all['park'].isin(water_parks)) &
        (raw_all['date'] < pd.Timestamp('2026-12-06'))
    ].copy()

    valid = theme.dropna(subset=[WAIT]).copy()

    n_days = valid['date'].nunique()
    days_posted = valid.groupby('attraction_id')['date'].nunique()

    panel = valid[
        valid['attraction_id'].isin(
            days_posted[days_posted == n_days].index
        )
    ].copy()

    panel.head()
    return panel, valid


@app.cell
def _(WAIT, panel):
    panel_summary = (
        panel.groupby(['resort', 'park'])
        .agg(
            observations=(WAIT, 'size'),
            attractions=('attraction_id', 'nunique'),
            days=('date', 'nunique')
        )
        .reset_index()
    )

    panel_summary
    return


@app.cell
def _(WAIT, panel, valid):
    partial = (
        valid[~valid['attraction_id'].isin(panel['attraction_id'])]
        .groupby(['resort', 'attraction'])
        .agg(
            days_with_wait=('date', 'nunique'),
            mean_wait=(WAIT, 'mean'),
            max_wait=(WAIT, 'max')
        )
        .sort_values('mean_wait', ascending=False)
        .round(1)
        .reset_index()
    )

    partial
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Intermittent reporting could cause changes in daily averages to reflect attraction coverage rather than actual changes in wait times. Of the 109 attractions with usable wait records, we retained the 90 that reported waits on all 29 complete days, producing 2,610 observations. This ensures that we compare the same attractions across dates. However, this excluded attractions such as Jurassic Park River Adventure, which averaged 47.5 minutes across four reporting days. We therefore compared cleaning approaches to evaluate whether improved consistency came at the expense of representativeness.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.4 Wait-Time Distributions and Outliers
    """)
    return


@app.cell
def _(WAIT, panel):
    wait_summary = (
        panel.groupby('resort')[WAIT]
        .describe()
        .round(2)
    )

    wait_summary
    return


@app.cell
def _(WAIT, panel, plt):
    RESORT_SHORT = {
        'Universal Orlando Resort': 'Universal',
        'Walt Disney World® Resort': 'Disney'
    }

    COLORS = {
        'Disney': '#1f77b4',
        'Universal': '#d62728'
    }

    fig_dist, ax_dist = plt.subplots(figsize=(10, 4))

    for _resort, _rows in panel.groupby('resort'):
        _name = RESORT_SHORT[_resort]
        ax_dist.hist(
            _rows[WAIT],
            bins=range(0, 155, 5),
            density=True,
            alpha=0.5,
            color=COLORS[_name],
            label=_name
        )

    ax_dist.set(
        title='Distribution of Attraction-Level Wait Times',
        xlabel='Daily Average Posted Wait (Minutes)',
        ylabel='Density'
    )
    ax_dist.legend()
    plt.tight_layout()
    fig_dist
    return COLORS, RESORT_SHORT


@app.cell
def _(WAIT, panel):
    highest_waits = panel.nlargest(6, WAIT)[
        ['date', 'park', 'attraction', WAIT]
    ]

    highest_waits
    return


@app.cell
def _(WAIT, panel, pd):
    quality_checks = pd.DataFrame({
        'Check': [
            'Negative wait times',
            'Zero-minute wait times',
            'Duplicate attraction-day observations'
        ],
        'Count': [
            (panel[WAIT] < 0).sum(),
            (panel[WAIT] == 0).sum(),
            panel.duplicated(
                subset=['park_id', 'attraction_id', 'date']
            ).sum()
        ]
    })

    quality_checks
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Both resorts exhibited right-skewed distributions, with means exceeding medians. Universal had greater variability than Disney (SD: 23.03 versus 19.17 minutes). No negative waits, zero waits, or duplicate observations were found. Extreme waits, including 146 minutes at Mine-Cart Madness and 129 minutes at Hagrid's, appeared plausible and were retained to preserve meaningful fluctuations.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.5 Daily Aggregation and Sensitivity Analysis
    """)
    return


@app.cell
def _(RESORT_SHORT, WAIT, panel):
    def resort_daily(rows):
        park_day = rows.groupby(['resort', 'park', 'date'])[WAIT].mean()
        return (
            park_day.groupby(['resort', 'date'])
            .mean()
            .unstack('resort')
            .rename(columns=RESORT_SHORT)
            .sort_index()
        )

    daily = resort_daily(panel)

    daily.round(2)
    return daily, resort_daily


@app.cell
def _(daily, pd):
    HOLIDAY = (
        pd.Timestamp('2026-11-21'),
        pd.Timestamp('2026-11-29')
    )

    SHOCK_DAY = pd.Timestamp('2026-11-25')

    cal = pd.DataFrame({
        'weekend': (daily.index.dayofweek >= 5).astype(int),
        'holiday': daily.index.to_series().between(*HOLIDAY).astype(int)
    }, index=daily.index)

    cal
    return HOLIDAY, SHOCK_DAY, cal


@app.cell
def _(COLORS, HOLIDAY, daily, mdates, plt):
    fig_daily, ax_daily = plt.subplots(figsize=(11, 4))

    ax_daily.axvspan(
        *HOLIDAY,
        color='orange',
        alpha=0.15,
        label='Thanksgiving Window'
    )

    for _name in ['Disney', 'Universal']:
        ax_daily.plot(
            daily.index,
            daily[_name],
            marker='o',
            markersize=4,
            color=COLORS[_name],
            label=_name
        )

    ax_daily.set(
        title='Daily Average Wait Times: Disney vs. Universal',
        xlabel='Date',
        ylabel='Average Posted Wait (Minutes)'
    )
    ax_daily.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
    ax_daily.legend()
    plt.tight_layout()
    fig_daily
    return


@app.cell
def _(HOLIDAY, panel, pd, resort_daily, valid):
    def summarize_daily(rows):
        d = resort_daily(rows)
        h = d.index.to_series().between(*HOLIDAY)

        return {
            'Disney Mean': d['Disney'].mean(),
            'Universal Mean': d['Universal'].mean(),
            'Disney SD': d['Disney'].std(),
            'Universal SD': d['Universal'].std(),
            'Correlation of Daily Changes': d['Disney'].diff().corr(d['Universal'].diff()),
            'Disney Holiday Increase': d.loc[h, 'Disney'].mean() - d.loc[~h, 'Disney'].mean(),
            'Universal Holiday Increase': d.loc[h, 'Universal'].mean() - d.loc[~h, 'Universal'].mean()
        }

    cleaning_variants = pd.DataFrame({
        'Fixed Panel (Selected)': summarize_daily(panel),
        'All Available Waits': summarize_daily(valid),
        'Fixed Panel Without EPCOT': summarize_daily(
            panel[panel['park'] != 'EPCOT']
        )
    }).T.round(2)

    cleaning_variants
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We averaged attraction waits within parks before equally weighting parks within each resort to prevent parks with more reporting attractions from disproportionately influencing resort-level averages. Across 29 days, Universal exhibited greater daily variability than Disney (SD: 11.50 versus 4.90 minutes).

    Both resorts experienced increased waits during the November 21–29 Thanksgiving window and an unexpected drop on November 25. Universal's average fell from 52.61 to 23.25 minutes.

    Across three cleaning approaches, daily-change correlations remained between 0.73 and 0.76, and Universal consistently experienced larger holiday increases. This suggests these findings are robust to the cleaning choices examined and supports retaining EPCOT within the fixed panel. These patterns motivated further investigation of cross-resort relationships, calendar effects, and forecasting accuracy.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Analysis

    ### 3.1 Cross-Resort Correlation
    """)
    return


@app.cell
def _(daily):
    daily_changes = daily.diff().dropna()
    daily_changes.round(2)
    return (daily_changes,)


@app.cell
def _(SHOCK_DAY, daily_changes, pd):
    changes_without_shock = daily_changes[
        ~daily_changes.index.isin([
            SHOCK_DAY,
            SHOCK_DAY + pd.Timedelta(days=1)
        ])
    ]

    correlation_summary = pd.DataFrame({
        'All Daily Changes': {
            'Observations': len(daily_changes),
            'Pearson Correlation': daily_changes['Disney'].corr(
                daily_changes['Universal']
            )
        },
        'Without November 25 Drop and Rebound': {
            'Observations': len(changes_without_shock),
            'Pearson Correlation': changes_without_shock['Disney'].corr(
                changes_without_shock['Universal']
            )
        }
    }).T.round(3)

    correlation_summary
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We examined daily changes rather than absolute wait times to determine whether the resorts experienced similar day-to-day fluctuations.

    The Pearson correlation between day-to-day wait-time changes was 0.759, indicating a strong positive relationship. Excluding the November 25 drop and subsequent rebound reduced the correlation to 0.565. This suggests that the resorts generally experienced similar fluctuations, although the strength of their relationship was partially influenced by an unusual shared fluctuation.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.2 Thanksgiving and Weekend Regression
    """)
    return


@app.cell
def _(cal, daily, sm):
    def fit_calendar_model(y):
        X = sm.add_constant(cal[['weekend', 'holiday']])
        return sm.OLS(y, X).fit(
            cov_type='HAC',
            cov_kwds={'maxlags': 2}
        )

    gap_fits = {
        'Disney': fit_calendar_model(daily['Disney']),
        'Universal': fit_calendar_model(daily['Universal']),
        'Universal - Disney': fit_calendar_model(
            daily['Universal'] - daily['Disney']
        )
    }
    return (gap_fits,)


@app.cell
def _(gap_fits, pd):
    regression_results = pd.concat({
        name: pd.DataFrame({
            'Coefficient': fit.params,
            '95% CI Lower': fit.conf_int()[0],
            '95% CI Upper': fit.conf_int()[1],
            'P-value': fit.pvalues
        })
        for name, fit in gap_fits.items()
    }).round(3)

    regression_results
    return


@app.cell
def _(gap_fits, pd):
    regression_diagnostics = pd.DataFrame({
        name: {
            'Residual Lag-1 Autocorrelation': fit.resid.autocorr(1),
            'R-squared': fit.rsquared
        }
        for name, fit in gap_fits.items()
    }).T.round(3)

    regression_diagnostics
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We modeled each resort separately and regressed the Universal–Disney difference to directly assess whether calendar-related changes differed between resorts.

    Holding weekend status constant, Thanksgiving was associated with increases of 4.34 minutes at Disney and 16.22 minutes at Universal. Disney's increase was not statistically significant (p = 0.066), whereas Universal's was (p < 0.001). The Universal–Disney gap widened by 11.88 minutes during Thanksgiving (95% CI: 8.09–15.67) and 4.01 minutes on weekends (95% CI: 0.35–7.67).

    Residual lag-1 autocorrelations ranged from 0.151 to 0.385. We used Newey–West standard errors with two lags to account for temporal dependence. The models assume additive calendar effects, and the small sample limits statistical reliability. These results describe associations rather than causal effects.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.3 Autocorrelation Analysis
    """)
    return


@app.cell
def _(daily, plot_acf, plt):
    fig_acf, ax_acf = plt.subplots(
        1, 2, figsize=(11, 4), sharey=True
    )

    for _ax, _name in zip(ax_acf, ['Disney', 'Universal']):
        plot_acf(
            daily[_name],
            lags=10,
            ax=_ax,
            title=f'{_name}: Autocorrelation'
        )
        _ax.axvline(7, color='orange', linestyle='--')
        _ax.set_xlabel('Lag (Days)')
        _ax.set_ylabel('Autocorrelation')

    fig_acf.tight_layout()
    fig_acf
    return


@app.cell
def _(daily, pd):
    from statsmodels.tsa.stattools import acf

    acf_summary = pd.DataFrame({
        'Lag 1': daily.apply(lambda s: acf(s, nlags=7)[1]),
        'Lag 7': daily.apply(lambda s: acf(s, nlags=7)[7])
    }).round(3)

    acf_summary
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Lag-1 autocorrelations were 0.502 at Disney and 0.627 at Universal, suggesting short-term temporal dependence. Lag-7 autocorrelations were −0.391 and −0.319, respectively, providing limited support for recurring weekly patterns. This motivated comparing forecasting models with and without weekly components, although 29 observations limit our ability to identify seasonality reliably.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.4 Forecasting and Model Evaluation
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We evaluated five forecasting methods using expanding training windows, beginning with 14 observations. Naive and seasonal naive use waits from one and seven days earlier, respectively. Calendar regression incorporates weekends and holidays, adding the holiday indicator after two holiday observations. ARIMA captures short-term dependence, while SARIMA additionally incorporates weekly dependence. Each model used only earlier observations for fitting, producing 15 one-day-ahead forecasts per resort. We compared mean absolute error (MAE) and root mean squared error (RMSE), both measured in minutes.
    """)
    return


@app.cell
def _(ARIMA, cal, daily, pd, sm):
    FIRST_TRAIN_DAYS = 14

    arima_specs = {
        'ARIMA(1,0,0)': {
            'order': (1, 0, 0)
        },
        'SARIMA': {
            'order': (1, 0, 0),
            'seasonal_order': (1, 0, 0, 7)
        }
    }

    def forecast_eval(y):
        predictions = {}

        for t in range(FIRST_TRAIN_DAYS, len(y)):
            train = y.iloc[:t]
            x_train = cal.iloc[:t]

            cols = (
                ['weekend', 'holiday']
                if x_train['holiday'].sum() >= 2
                else ['weekend']
            )

            reg = sm.OLS(
                train,
                sm.add_constant(x_train[cols])
            ).fit()

            x_next = sm.add_constant(
                cal.iloc[[t]][cols],
                has_constant='add'
            )

            predictions[y.index[t]] = {
                'Naive': train.iloc[-1],
                'Seasonal Naive': train.iloc[-7],
                'Calendar Regression': reg.predict(x_next).iloc[0]
            }

            for name, spec in arima_specs.items():
                model = ARIMA(train.values, **spec).fit()
                predictions[y.index[t]][name] = model.forecast(steps=1)[0]

        return pd.DataFrame(predictions).T

    forecasts = {
        name: forecast_eval(daily[name])
        for name in ['Disney', 'Universal']
    }
    return (forecasts,)


@app.cell
def _(cal, daily, forecasts, np, pd):
    def forecast_scores(name):
        predictions = forecasts[name]
        actual = daily.loc[predictions.index, name]
        errors = predictions.sub(actual, axis=0)
        holiday = cal.loc[errors.index, 'holiday'].astype(bool)

        return pd.DataFrame({
            'MAE': errors.abs().mean(),
            'RMSE': np.sqrt(errors.pow(2).mean()),
            'Holiday MAE': errors.loc[holiday].abs().mean(),
            'Ordinary Day MAE': errors.loc[~holiday].abs().mean()
        }).sort_values('MAE').round(2)

    scores = {
        name: forecast_scores(name)
        for name in ['Disney', 'Universal']
    }

    forecast_comparison = pd.concat(scores)
    forecast_comparison
    return (scores,)


@app.cell
def _(COLORS, daily, forecasts, mdates, plt, scores):
    fig_fc, ax_fc = plt.subplots(
        1, 2, figsize=(12, 4), sharey=True
    )

    for _ax, _name in zip(ax_fc, ['Disney', 'Universal']):
        _best = scores[_name].index[0]

        _ax.plot(
            daily.index,
            daily[_name],
            'o-',
            color=COLORS[_name],
            markersize=4,
            label='Actual'
        )

        _shown = list(dict.fromkeys([
            'Naive', _best, 'Seasonal Naive'
        ]))

        for _model in _shown:
            _ax.plot(
                forecasts[_name].index,
                forecasts[_name][_model],
                linestyle='--',
                marker='.',
                label=_model
            )

        _ax.axvline(
            forecasts[_name].index[0],
            color='grey',
            linestyle=':'
        )

        _ax.set(
            title=f'{_name}: One-Day-Ahead Forecasts',
            xlabel='Date',
            ylabel='Average Posted Wait (Minutes)'
        )

        _ax.xaxis.set_major_formatter(
            mdates.DateFormatter('%b %d')
        )
        _ax.legend(fontsize=8)

    fig_fc.tight_layout()
    fig_fc
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The naive baseline produced MAEs of 4.56 minutes at Disney and 9.28 minutes at Universal. SARIMA performed best at Disney (4.08 minutes), while calendar regression performed best at Universal (9.06 minutes). These improvements were modest. Seasonal naive performed worst at both resorts. Forecast errors were generally larger during Thanksgiving, except for Universal's seasonal naive model, suggesting that holiday-related fluctuations were particularly difficult to predict.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.5 Overall Findings

    Disney and Universal exhibited shared daily fluctuations, but Universal experienced larger Thanksgiving-related increases and greater variability. Historical observations provided short-term predictive value, although complex forecasting models offered only modest improvements over simple baselines. These findings suggest that historical wait times can inform visitor planning but cannot reliably anticipate abrupt fluctuations.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Limitations

    Our primary limitation is the short observation period of 29 days, which includes only one Thanksgiving. The Thanksgiving period may have disrupted typical weekday and weekend patterns. Selecting this window after examining the data introduces potential selection bias. We cannot distinguish holiday effects from weather, special events, or operating schedules, limiting the generalizability of our findings.

    The fixed panel improves consistency but excludes intermittently reporting attractions, potentially overlooking ride closures and changing visitor demand. Equal park weighting does not reflect how visitors distribute their time across parks or account for differences in attraction counts across parks. Posted standby waits may also differ from actual queue times.

    Our regression models assume additive calendar effects and omit potentially important explanatory variables. Although Newey–West standard errors account for temporal dependence, the small sample limits statistical reliability.

    The forecasting evaluation includes only 15 predictions per resort and an initial training window of 14 days, limiting our ability to estimate weekly patterns. Furthermore, neither ARIMA nor SARIMA explicitly incorporates holiday indicators, potentially limiting their ability to predict sudden changes in wait times around Thanksgiving. Selecting the fixed panel and Thanksgiving window using the full dataset also introduces potential look-ahead bias, making the evaluation retrospective rather than strictly prospective.

    Future research should incorporate longer observation periods, weather, operating schedules, attraction closures, and actual queue times. Independent forecasting evaluations across multiple holiday and ordinary periods using predetermined criteria would help determine whether recurring patterns exist and whether more complex models consistently improve forecasting accuracy.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. One Decision Defended
    """)
    return


@app.cell
def _(pd, scores):
    weekly_comparison = pd.DataFrame({
        'Disney MAE': scores['Disney']['MAE'],
        'Universal MAE': scores['Universal']['MAE']
    }).loc[
        ['Naive', 'ARIMA(1,0,0)', 'SARIMA', 'Seasonal Naive']
    ]

    weekly_comparison
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Decision:** We chose not to prioritize weekly seasonality when selecting an autoregressive forecasting model. In the `forecast_eval` cell, we compared ARIMA with SARIMA, which adds a seven-day seasonal component. Both models used identical expanding training windows and were evaluated across the same 15 dates in the `forecast_scores` cell.

    **Strongest alternative:** Including weekly seasonality is reasonable because theme park attendance may follow recurring patterns associated with school schedules, work schedules, and weekend travel. SARIMA could capture relationships that a nonseasonal ARIMA model would overlook.

    **Evidence:** At Disney, ARIMA and SARIMA produced MAEs of 4.24 and 4.08 minutes, respectively. At Universal, the corresponding MAEs were 9.57 and 9.47 minutes. Although SARIMA improved accuracy at both resorts, these improvements were only 0.16 minutes (3.8%) and 0.10 minutes (1.0%). Furthermore, seasonal naive performed substantially worse than the previous-day baseline at both resorts.

    **Defense:** With only 29 observations, we considered these improvements too small to justify estimating an additional seasonal parameter. Negative lag-7 autocorrelations also provided limited evidence of positive weekly recurrence. Our decision favors interpretability and simplicity rather than selecting a model solely because it achieved the lowest observed error. This preference applies specifically to the comparison between ARIMA and SARIMA, not all five forecasting methods.

    **Reconsideration:** We would reconsider this decision if weekly seasonality consistently produced meaningful reductions in forecasting errors across longer, independent evaluation periods containing multiple holidays and ordinary weeks.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## AI Disclosure

    We used AI tools, including Claude and ChatGPT, to help us understand time series analysis, autocorrelation, ARIMA, and SARIMA. We also used AI to assist with developing and debugging Python code, consolidating individual analyses, organizing the final report, and refining written explanations. Our team reviewed the methodology, interpreted the results, and made the final analytical decisions and conclusions.
    """)
    return


if __name__ == "__main__":
    app.run()
