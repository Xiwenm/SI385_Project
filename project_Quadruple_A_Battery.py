import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import statsmodels.api as sm
    from scipy import stats
    from statsmodels.graphics.tsaplots import plot_acf
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from statsmodels.tsa.arima.model import ARIMA

    return ARIMA, mdates, mo, np, pd, plot_acf, plt, sm, stats


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Temporal Patterns in Theme Park Wait Times

    **SI 385 Final Project**

    **Team:** Quadruple A Battery

    **Members:** Faye Guan, Jessica Moon, Sean Park, Xiwen Mark
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 1. Question and Context

    **Research Question:** What temporal patterns exist in daily average posted standby wait times at Walt Disney World and Universal Orlando between November 7 and December 6, 2026, and to what extent are these patterns shared across resorts and predictable from historical observations?

    Understanding these patterns could help
    1. **Visitors** identify periods with shorter wait times and make more informed decisions when planning their trips.
    2. **Theme park** operators could also benefit from understanding fluctuations in wait times when planning staffing and operations.

    Our original research question focused on how time of day, day of week, and individual attractions influence standby wait times. However, our available dataset contains daily attraction-level summaries covering only 30 days, limiting our ability to investigate hourly patterns and longer-term trends. We therefore narrowed our research question to examine short-term temporal patterns and the predictability of daily wait times at the resort level.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 2. Exploratory data analysis
    """)
    return


@app.cell
def _(mo, pd):
    # Overview of the dataset
    WAIT = "standby.mean"
    raw_all = pd.read_csv(
        "orlando_attraction_history_2026-11-07_2026-12-06.csv",
        dtype={"park_id": "string", "attraction_id": "string"},
        parse_dates=["date"],
    )

    park_overview = (
        raw_all.groupby(["resort", "park"])
        .agg(rows=("date", "size"), attractions=("attraction_id", "nunique"), days=("date", "nunique"),
             pct_wait_missing=(WAIT, lambda s: round(100 * s.isna().mean(), 1)))
        .reset_index()
    )
    _never = raw_all.groupby(["park", "attraction_id"])[WAIT].count().eq(0).groupby("park").sum()
    park_overview["attractions_never_posting"] = park_overview["park"].map(_never)
    mo.ui.table(park_overview, selection=None)
    return WAIT, raw_all


@app.cell
def _(WAIT, mo, raw_all):
    # Decide if we should include epcot or not (seems to have high missing values)
    epcot_attr = (
        raw_all[raw_all["park"].eq("EPCOT")]
        .groupby("attraction")
        .agg(days_with_wait=(WAIT, "count"), mean_wait=(WAIT, "mean"), median_operating_min=("operatingMinutes", "median"))
        .sort_values("days_with_wait")
        .round(1)
        .reset_index()
    )
    mo.ui.table(epcot_attr, selection=None, page_size=12)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **We decide to include EPCOT.** Much of EPCOT’s missing data comes from attractions like galleries and walk-throughs that never post a wait. Dropping the whole park would also remove 13 rides that reported waits every day.
    """)
    return


@app.cell
def _(WAIT, mo, pd, raw_all):
    WATER_PARKS = ["Disney's Blizzard Beach Water Park", "Disney's Typhoon Lagoon Water Park"]
    TRUNCATED_DAY = pd.Timestamp("2026-12-06")
    theme = raw_all[~raw_all["park"].isin(WATER_PARKS) & raw_all["date"].lt(TRUNCATED_DAY)]
    valid = theme.dropna(subset=[WAIT])
    n_days = valid["date"].nunique()
    days_posted = valid.groupby("attraction_id")["date"].nunique()
    panel = valid[valid["attraction_id"].isin(days_posted.index[days_posted.eq(n_days)])]

    partial = (
        valid[~valid["attraction_id"].isin(panel["attraction_id"])]
        .groupby(["resort", "attraction"])
        .agg(days_with_wait=(WAIT, "size"), mean_wait=(WAIT, "mean"), max_wait=(WAIT, "max"))
        .round(1)
        .sort_values("mean_wait", ascending=False)
        .reset_index()
    )
    mo.ui.table(partial, selection=None)
    return (panel,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **We decide to exclude the water parks.** 90 attractions that post a wait on all 29 days ({'Universal Orlando Resort': 35, 'Walt Disney World® Resort': 55}). Excluded because they post on only some days.
    """)
    return


@app.cell
def _(WAIT, mo, panel):
    # Look into top wait attractions
    top_waits = panel.nlargest(6, WAIT)[["date", "park", "attraction", WAIT, "standby.max", "operatingMinutes"]]
    mo.ui.table(top_waits, selection=None)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### Comparing Disney and Universal
    """)
    return


@app.cell
def _(WAIT, panel, plt):
    # Look into wait time distribution (comparing disney and universal)
    RESORT_SHORT = {"Universal Orlando Resort": "Universal", "Walt Disney World® Resort": "Disney"}
    COLORS = {"Disney": "#1f77b4", "Universal": "#d62728"}
    fig_dist, ax_dist = plt.subplots(figsize=(9, 3.5))
    for _resort, _rows in panel.groupby("resort"):
        _name = RESORT_SHORT[_resort]
        ax_dist.hist(_rows[WAIT], bins=range(0, 155, 5), alpha=0.55, color=COLORS[_name], label=_name)
    ax_dist.set(xlabel="Ride-day mean posted standby wait (minutes)", ylabel="Ride-days",
                title="Waits are right-skewed; the long tail is a handful of headline rides")
    ax_dist.legend()
    fig_dist
    return COLORS, RESORT_SHORT


@app.cell
def _(RESORT_SHORT, WAIT, panel, pd):
    def resort_daily(rows):
        # Give each park equal weight within its resort.
        park_day = rows.groupby(["resort", "park", "date"])[WAIT].mean()
        return park_day.groupby(["resort", "date"]).mean().unstack("resort").rename(columns=RESORT_SHORT)

    HOLIDAY = (pd.Timestamp("2026-11-21"), pd.Timestamp("2026-11-29"))
    daily = resort_daily(panel)
    cal = pd.DataFrame({
        "weekend": (daily.index.dayofweek >= 5).astype(float),
        "holiday": daily.index.to_series().between(*HOLIDAY).astype(float),
    }, index=daily.index)
    daily.round(1).T
    return HOLIDAY, cal, daily


@app.cell
def _(COLORS, HOLIDAY, daily, mdates, pd, plt):
    SHOCK_DAY = pd.Timestamp("2026-11-25")
    fig_daily, ax_daily = plt.subplots(figsize=(11, 4))
    ax_daily.axvspan(*HOLIDAY, color="orange", alpha=0.15, label="Thanksgiving break (21–29 Nov)")
    for _wk in daily.index[daily.index.dayofweek == 5]:
        ax_daily.axvline(_wk, color="grey", lw=0.5, ls=":")
    for _name in ["Disney", "Universal"]:
        ax_daily.plot(daily.index, daily[_name], marker="o", ms=4, color=COLORS[_name], label=_name)
    ax_daily.annotate("25 Nov: both drop", (SHOCK_DAY, daily.loc[SHOCK_DAY, "Universal"]),
                      xytext=(0, -28), textcoords="offset points", ha="center", arrowprops=dict(arrowstyle="->"))
    ax_daily.set(ylabel="Daily mean posted wait (min)", title="Same direction, very different amplitude (dotted lines = Saturdays)")
    ax_daily.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax_daily.legend(loc="upper left")
    fig_daily
    return (SHOCK_DAY,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Disney and Universal have different wait time distributions and different pattern, where we decide a worth of doing a comparison.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 3. Analysis
    ### We want to idnetify if two resorts move together.
    1. correlation od dat to day changes
    2. Regression to look into whether weekends and Thanksgiving were associated with longer waits, and whether that increase was bigger at Universal than at Disney.
    3. Lag
    """)
    return


@app.cell
def _(SHOCK_DAY, daily, mo, pd, stats):
    # Correlation
    _chg = daily.diff().dropna()
    _keep = ~_chg.index.isin([SHOCK_DAY, SHOCK_DAY + pd.Timedelta(days=1)])
    comove = pd.DataFrame({
        "All 28 daily changes": [*stats.pearsonr(_chg["Disney"], _chg["Universal"]),
                                 stats.spearmanr(_chg["Disney"], _chg["Universal"])[0]],
        "Without the 25 Nov drop and rebound": [*stats.pearsonr(_chg.loc[_keep, "Disney"], _chg.loc[_keep, "Universal"]),
                                                stats.spearmanr(_chg.loc[_keep, "Disney"], _chg.loc[_keep, "Universal"])[0]],
    }, index=["Pearson r", "p-value", "Spearman rho"]).T.round(3)
    mo.ui.table(comove.reset_index(names="sample"), selection=None)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Disney and Universal’s daily wait changes were positively correlated (r = 0.759, p < 0.001). The correlation weakened after excluding the November 25 drop and next-day rebound (r = 0.565, p = 0.003). Shared swing strengthened the relationship, while waits at the two resorts still tended to rise and fall together on other days.
    """)
    return


@app.cell
def _(cal, daily, mo, np, pd, sm):
    def _fit(y):
        return sm.OLS(y, sm.add_constant(cal[["weekend", "holiday"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 2})

    gap_fits = {
        "Disney (min)": _fit(daily["Disney"]),
        "Universal (min)": _fit(daily["Universal"]),
        "Gap: Universal − Disney (min)": _fit(daily["Universal"] - daily["Disney"]),
        "Log ratio: Universal / Disney": _fit(np.log(daily["Universal"] / daily["Disney"])),
    }
    gap_table = pd.concat(
        {k: pd.DataFrame({"coef": f.params, "ci_low": f.conf_int()[0], "ci_high": f.conf_int()[1], "p": f.pvalues})
         for k, f in gap_fits.items()}
    ).round(3)
    mo.ui.table(gap_table.reset_index(names=["model", "term"]), selection=None)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Universal had the larger estimated increase for wait time for both weekend and thanksgiving**. Comparing days with the same weekend status (weekday with weekday, weekend with weekend), the model estimated that average waits during **Thanksgiving were 16.22 minutes longer at Universal and 4.34 minutes longer at Disney** than outside the Thanksgiving window.
    """)
    return


@app.cell
def _(daily, plot_acf, plt):
    fig_acf, ax_acf = plt.subplots(1, 2, figsize=(11, 3.5), sharey=True)
    for _ax, _name in zip(ax_acf, ["Disney", "Universal"]):
        plot_acf(daily[_name], lags=10, ax=_ax, title=f"{_name}: autocorrelation of daily mean wait")
        _ax.axvline(7, color="orange", ls="--", lw=1)
        _ax.set_xlabel("Lag (days); dashed = one week")
    fig_acf.tight_layout()
    fig_acf
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - Lag 1 (yesterday) — The correlation is about 0.50 at Disney and 0.63 at Universal. Both dots sit above the shaded confidence band, **suggesting that busy days tended to follow busy days**.
    - Lag 7 (same weekday last week) — The orange dashed line marks one week. Both correlations are slightly negative and fall inside the shaded band, **so this month gives little evidence of a repeating weekly pattern**.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Forecasts
    """)
    return


@app.cell
def _(ARIMA, cal, daily, pd, sm):
    # Whether any model predicts tomorrow’s wait more accurately than simply repeating today’s wait.
    import warnings
    FIRST_TRAIN_DAYS = 14
    _arima_specs = {
        "ARIMA(1,0,0)": dict(order=(1, 0, 0)),
        "ARIMA(0,1,1)": dict(order=(0, 1, 1)),
        "SARIMA(1,0,0)(1,0,0)7": dict(order=(1, 0, 0), seasonal_order=(1, 0, 0, 7)),
    }

    def _one_step_forecasts(y):
        # Refit on earlier days only before predicting the next day.
        preds = {}
        for t in range(FIRST_TRAIN_DAYS, len(y)):
            train, x_train = y.iloc[:t], cal.iloc[:t]
            cols = ["weekend", "holiday"] if x_train["holiday"].sum() >= 2 else ["weekend"]
            reg = sm.OLS(train, sm.add_constant(x_train[cols])).fit()
            x_next = sm.add_constant(cal.iloc[[t]][cols], has_constant="add")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # tiny samples trigger convergence warnings
                arima = {name: ARIMA(train.values, **spec).fit().forecast(steps=1)[0]
                         for name, spec in _arima_specs.items()}
            preds[y.index[t]] = {
                "Naive (yesterday)": train.iloc[-1],
                "Seasonal naive (same weekday last week)": train.iloc[-7],
                "Training mean": train.mean(),
                "Regression: weekend + holiday": reg.predict(x_next).iloc[0],
                **arima,
            }
        return pd.DataFrame(preds).T

    forecasts = {name: _one_step_forecasts(daily[name]) for name in daily}
    return (forecasts,)


@app.cell
def _(cal, daily, forecasts, mo, np, pd):
    scores = {}
    _tables = []
    for _name, _predictions in forecasts.items():
        _actual = daily.loc[_predictions.index, _name]
        _errors = _predictions.sub(_actual, axis=0)
        _holiday = cal.loc[_errors.index, "holiday"].astype(bool)
        _mae = _errors.abs().mean()
        _score = pd.DataFrame({
            "MAE (min)": _mae,
            "RMSE (min)": np.sqrt(_errors.pow(2).mean()),
            "MAE holiday days": _errors.loc[_holiday].abs().mean(),
            "MAE ordinary days": _errors.loc[~_holiday].abs().mean(),
            "MAE as % of mean wait": 100 * _mae / daily[_name].mean(),
        }).sort_values("MAE (min)").round(2)
        scores[_name] = _score
        _tables.extend([
            mo.md(f"**{_name}** (mean daily wait over test days: {_actual.mean():.1f} min)"),
            mo.ui.table(_score.reset_index(names="model"), selection=None),
        ])
    mo.vstack(_tables)
    return (scores,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Yesterday’s wait was a competitive forecast at both resorts. Over the 15 test days, the best model at each resort improved on it by less than half a minute on average.
    - **Universal: The weekend-and-holiday regression had the lowest MAE at 9.06 minutes**, compared with 9.28 minutes for yesterday’s wait. Its improvement came from ordinary days (3.38 vs. 4.39 minutes). During Thanksgiving, yesterday’s wait was slightly more accurate (12.54 vs. 12.84 minutes).
    - **Disney: The weekly SARIMA model had the lowest MAE at 4.08 minutes**, compared with 4.56 minutes for yesterday’s wait. Adding the weekly term improved on the comparable nonseasonal ARIMA model by just 0.16 minutes.
    - **Weekly pattern: Simply repeating the same weekday’s wait from last week was the least accurate method at both resorts**, with an MAE of 20.76 minutes at Universal and 8.41 minutes at Disney.

    Overall, **Universal was harder to forecast in this test period, especially during Thanksgiving. The small gains over yesterday’s wait would need to hold up across more test days before you could confidently favor a more complex model.
    """)
    return


@app.cell
def _(COLORS, daily, forecasts, mdates, plt, scores):
    fig_fc, ax_fc = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for _ax, _name in zip(ax_fc, ["Disney", "Universal"]):
        _best = scores[_name].index[0]
        _ax.plot(daily.index, daily[_name], "o-", color=COLORS[_name], ms=4, label="Actual")
        _shown = dict.fromkeys(["Naive (yesterday)", _best, "Seasonal naive (same weekday last week)"])
        for _m, _style in zip(_shown, ["s--", "^-.", "x:"]):
            _ax.plot(forecasts[_name].index, forecasts[_name][_m], _style, ms=4, label=_m)
        _ax.axvline(forecasts[_name].index[0], color="grey", ls=":")
        _ax.set(title=f"{_name}: one-day-ahead forecasts", ylabel="Daily mean wait (min)")
        _ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        _ax.legend(fontsize=7)
    fig_fc.tight_layout()
    fig_fc
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Disney’s forecasts generally stayed closer to its actual waits, while Universal was harder to predict around the sharp November 25 drop. Using the same weekday from last week kept forecasts too high after Thanksgiving, which helps explain why that method had the largest average error at both resorts.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # limitation
    - there were some attraction closed in November including Jurassic Park River Adventure.
    """)
    return


@app.cell
def _():
    #
    return


if __name__ == "__main__":
    app.run()
