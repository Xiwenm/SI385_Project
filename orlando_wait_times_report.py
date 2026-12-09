import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pandas as pd

    return mo, pd


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Do Walt Disney World and Universal Orlando move together, and can we forecast them?
    **Daily posted standby waits, 7 Nov – 6 Dec 2026**
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 1. Question and context

    Across the four Walt Disney World theme parks and three Universal Orlando theme parks, how closely did daily average posted standby waits move together from November 7 to December 5, 2026? Did weekend and Thanksgiving patterns differ between resorts, and how much could one-day-ahead forecasts improve on repeating yesterday’s wait?

    We measure the all-day mean posted wait in minutes for each attraction, average those waits within each park, then give each park equal weight within its resort. The resorts share local weather and holiday schedules, but they may attract different visitors. The comparison matters to visitors choosing between resorts and to crowd-calendar services estimating tomorrow’s waits.

    Our October proposal asked whether ride downtime raised waits at the affected ride and nearby rides. With roughly a month of observations and downtime concentrated in a few attractions, we narrowed the question to resort-level patterns and forecasts that the data could support.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 2. Exploratory data analysis

    ## Coverage and missing waits
    """)
    return


@app.cell
def _(pd):
    WAIT = "standby.mean"
    raw_all = pd.read_csv(
        "orlando_attraction_history_2026-11-07_2026-12-06.csv",
        dtype={"park_id": "string", "attraction_id": "string"},
        parse_dates=["date"],
    )
    return WAIT, raw_all


@app.cell
def missing_by_park(WAIT, mo, raw_all):
    park_overview = (
        raw_all.groupby(["resort", "park"])
        .agg(rows=("date", "size"), attractions=("attraction_id", "nunique"), days=("date", "nunique"),
             pct_wait_missing=(WAIT, lambda s: round(100 * s.isna().mean(), 1)))
        .reset_index()
    )
    _never = raw_all.groupby(["park", "attraction_id"])[WAIT].count().eq(0).groupby("park").sum()
    park_overview["attractions_never_posting"] = park_overview["park"].map(_never)
    mo.ui.table(park_overview, selection=None)
    return (park_overview,)


@app.cell(hide_code=True)
def _(mo, park_overview, raw_all):
    _epcot = park_overview.set_index("park").loc["EPCOT"]
    mo.md(f"""
    The raw file has {len(raw_all):,} attraction-day rows, {raw_all['park'].nunique()} parks, and {raw_all['date'].nunique()} dates. The coverage table shows that missing standby waits vary across parks. EPCOT has {_epcot['pct_wait_missing']}% missing, and both water parks have no posted waits. EPCOT’s missingness looked especially high, so we checked it attraction by attraction before deciding whether to exclude the park.
    """)
    return


@app.cell
def epcot_check(WAIT, mo, raw_all):
    epcot_attr = (
        raw_all[raw_all["park"].eq("EPCOT")]
        .groupby("attraction")
        .agg(days_with_wait=(WAIT, "count"), mean_wait=(WAIT, "mean"), median_operating_min=("operatingMinutes", "median"))
        .sort_values("days_with_wait")
        .round(1)
        .reset_index()
    )
    mo.ui.table(epcot_attr, selection=None, page_size=12)
    return (epcot_attr,)


@app.cell(hide_code=True)
def _(epcot_attr, mo):
    _never = epcot_attr[epcot_attr["days_with_wait"].eq(0)]
    _full = epcot_attr[epcot_attr["days_with_wait"].ge(27)]
    mo.md(f"""
    At EPCOT, {len(_never)} of {len(epcot_attr)} attractions never posted a wait, though their median operating time was {_never['median_operating_min'].median():.0f} minutes per day. These include galleries and walk-throughs. Meanwhile, {len(_full)} attractions posted waits on at least 27 days. This pattern suggests that much of the missingness reflects attraction type. We excluded the water parks and kept EPCOT rides with usable wait records. Missing waits were left out of averages.

    ## Incomplete final day
    """)
    return


@app.cell
def truncation_check(mo, pd, raw_all):
    op_by_day = (
        raw_all[raw_all["operatingMinutes"].gt(0)]
        .assign(lastClosedAt=lambda d: pd.to_datetime(
            d["lastClosedAt"], errors="coerce", utc=True
        ))
        .groupby("date")
        .agg(
            median_operating_min=("operatingMinutes", "median"),
            latest_close_utc=("lastClosedAt", "max")
        )
        .tail(4)
        .reset_index()
    )

    mo.ui.table(op_by_day, selection=None)
    return (op_by_day,)


@app.cell(hide_code=True)
def _(mo, op_by_day):
    mo.md(f"""
    December 6 surprised us. The median operating time fell to {op_by_day['median_operating_min'].iloc[-1]:.0f} minutes, compared with {op_by_day['median_operating_min'].iloc[:-1].median():.0f} across the previous three days. The latest recorded close was {op_by_day['latest_close_utc'].iloc[-1]:%H:%M} UTC. Together these suggest the export cut off before parks closed. We treated December 6 as a partial day and excluded it from both the daily series and forecast evaluation.

    ## A consistent set of attractions
    """)
    return


@app.cell
def clean(WAIT, mo, pd, raw_all):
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
    mo.vstack([
        mo.md(f"**Fixed panel:** {panel['attraction_id'].nunique()} attractions that post a wait on all {n_days} days "
              f"({panel.groupby('resort')['attraction_id'].nunique().to_dict()}). "
              "**Excluded because they post on only some days:**"),
        mo.ui.table(partial, selection=None),
    ])
    return panel, partial, valid


@app.cell(hide_code=True)
def _(mo, partial):
    _jp = partial[partial["attraction"].str.contains("Jurassic Park River")].iloc[0]
    mo.md(f"""
    Jurassic Park River Adventure posted waits on just {_jp['days_with_wait']:.0f} days, reaching {_jp['max_wait']:.0f} minutes. Including it only when it reported would change which rides contributed to the park average. We therefore used a fixed panel of rides that posted on all 29 complete days.

    ## Wait distributions and outliers
    """)
    return


@app.cell
def _(WAIT, panel):
    import matplotlib.pyplot as plt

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
    return COLORS, RESORT_SHORT, plt


@app.cell
def _(WAIT, mo, panel):
    top_waits = panel.nlargest(6, WAIT)[["date", "park", "attraction", WAIT, "standby.max", "operatingMinutes"]]
    mo.ui.table(top_waits, selection=None)
    return


@app.cell(hide_code=True)
def _(WAIT, mo, panel, valid):
    _r = valid[WAIT].corr(valid["inParkHours.standby.mean"])
    mo.md(f"""
    Ride-day waits were right-skewed, with a median of {panel[WAIT].median():.0f}, mean of {panel[WAIT].mean():.1f}, and maximum of {panel[WAIT].max():.0f} minutes. High waits at Mine-Cart Madness and Hagrid’s fell in the Thanksgiving window and looked plausible, so we kept them. All-day and in-park-hours mean waits were closely correlated (r = {_r:.3f}), and we used the all-day measure, which had slightly fewer gaps.

    ## Daily patterns and sensitivity
    """)
    return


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
    return HOLIDAY, cal, daily, resort_daily


@app.cell
def _(COLORS, HOLIDAY, daily, pd, plt):
    import matplotlib.dates as mdates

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
    return SHOCK_DAY, mdates


@app.cell
def cleaning_sensitivity(HOLIDAY, mo, panel, pd, resort_daily, valid):
    def _summary(rows):
        d = resort_daily(rows)
        h = d.index.to_series().between(*HOLIDAY)
        return {
            "Disney mean": d["Disney"].mean(), "Universal mean": d["Universal"].mean(),
            "Disney SD": d["Disney"].std(), "Universal SD": d["Universal"].std(),
            "r of daily changes": d["Disney"].diff().corr(d["Universal"].diff()),
            "Disney holiday uplift": d.loc[h, "Disney"].mean() - d.loc[~h, "Disney"].mean(),
            "Universal holiday uplift": d.loc[h, "Universal"].mean() - d.loc[~h, "Universal"].mean(),
        }

    _no_epcot = panel["park"].ne("EPCOT")
    cleaning_variants = pd.DataFrame({
        "Fixed panel, EPCOT rides kept (USED)": _summary(panel),
        "All reporting rides each day": _summary(valid),
        "Fixed panel, EPCOT dropped": _summary(panel[_no_epcot]),
    }).T.round(2)
    mo.ui.table(cleaning_variants.reset_index(names="variant"), selection=None)
    return (cleaning_variants,)


@app.cell(hide_code=True)
def _(SHOCK_DAY, cleaning_variants, daily, mo, pd):
    _u = cleaning_variants.loc["Fixed panel, EPCOT rides kept (USED)"]
    _either_side = [SHOCK_DAY - pd.Timedelta(days=1), SHOCK_DAY + pd.Timedelta(days=1)]
    _drop = daily.loc[SHOCK_DAY] / daily.loc[_either_side].mean() - 1
    mo.md(f"""
    Both resorts dropped on November 25. Waits were {abs(100 * _drop['Universal']):.0f}% lower at Universal and {abs(100 * _drop['Disney']):.0f}% lower at Disney than the average of the days on either side. The drop appeared across rides despite normal operating hours, so we kept it and checked how much it influenced the correlation. Universal’s daily standard deviation was {_u['Universal SD'] / _u['Disney SD']:.1f} times Disney’s, motivating separate forecasts. Across cleaning variants, correlations of daily changes ranged from {cleaning_variants['r of daily changes'].min():.2f} to {cleaning_variants['r of daily changes'].max():.2f}. Keeping EPCOT and using a fixed panel preserved the main pattern.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 3. Analysis

    ## Do the resorts move together?

    We correlated day-to-day changes in mean waits to see whether the resorts rose and fell together beyond a shared holiday peak. We then regressed each resort’s daily wait and the Universal–Disney gap on weekend and Thanksgiving indicators. The gap model directly estimates how much more the resorts differ during those periods.
    """)
    return


@app.cell
def comovement(SHOCK_DAY, daily, mo, pd):
    from scipy import stats

    _chg = daily.diff().dropna()
    _keep = ~_chg.index.isin([SHOCK_DAY, SHOCK_DAY + pd.Timedelta(days=1)])
    comove = pd.DataFrame({
        "All 28 daily changes": [*stats.pearsonr(_chg["Disney"], _chg["Universal"]),
                                 stats.spearmanr(_chg["Disney"], _chg["Universal"])[0]],
        "Without the 25 Nov drop and rebound": [*stats.pearsonr(_chg.loc[_keep, "Disney"], _chg.loc[_keep, "Universal"]),
                                                stats.spearmanr(_chg.loc[_keep, "Disney"], _chg.loc[_keep, "Universal"])[0]],
    }, index=["Pearson r", "p-value", "Spearman rho"]).T.round(3)
    mo.ui.table(comove.reset_index(names="sample"), selection=None)
    return comove, stats


@app.cell
def gap_regression(cal, daily, mo, pd):
    import numpy as np
    import statsmodels.api as sm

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
    return gap_fits, np, sm


@app.cell
def _(gap_fits, mo, pd, stats):
    gap_checks = pd.DataFrame({
        k: {"Shapiro-Wilk p (residual normality)": stats.shapiro(f.resid).pvalue,
            "Lag-1 autocorrelation of residuals": f.resid.autocorr(1),
            "R²": f.rsquared}
        for k, f in gap_fits.items()
    }).T.round(3)
    mo.ui.table(gap_checks.reset_index(names="model"), selection=None)
    return (gap_checks,)


@app.cell
def acf_plot(daily, plt):
    from statsmodels.graphics.tsaplots import plot_acf

    fig_acf, ax_acf = plt.subplots(1, 2, figsize=(11, 3.5), sharey=True)
    for _ax, _name in zip(ax_acf, ["Disney", "Universal"]):
        plot_acf(daily[_name], lags=10, ax=_ax, title=f"{_name}: autocorrelation of daily mean wait")
        _ax.axvline(7, color="orange", ls="--", lw=1)
        _ax.set_xlabel("Lag (days); dashed = one week")
    fig_acf.tight_layout()
    fig_acf
    return


@app.cell(hide_code=True)
def _(comove, daily, gap_checks, gap_fits, mo):
    _dis, _uni, _gap, _ = gap_fits.values()
    _ci = lambda f, t: f"{f.conf_int().loc[t, 0]:.1f} to {f.conf_int().loc[t, 1]:.1f}"
    _acf7 = {n: daily[n].autocorr(7) for n in ["Disney", "Universal"]}
    mo.md(f"""
    The correlation of daily changes was **{comove.iloc[0, 0]:.2f}**. Removing the changes into and out of November 25 reduced it to **{comove.iloc[1, 0]:.2f}**. The resorts tended to move together, and one shared swing accounted for part of the association.

    Holding weekends constant, the Thanksgiving window was associated with **{_uni.params['holiday']:.1f} extra minutes** at Universal (95% CI {_ci(_uni, 'holiday')}) and **{_dis.params['holiday']:.1f} extra minutes** at Disney (95% CI {_ci(_dis, 'holiday')}). The gap widened by **{_gap.params['holiday']:.1f} minutes** (95% CI {_ci(_gap, 'holiday')}). The estimated weekend change in the gap was {_gap.params['weekend']:+.1f} minutes (95% CI {_ci(_gap, 'weekend')}).

    Shapiro–Wilk tests did not flag clear departures from residual normality, though 29 observations give the tests limited power. Residual lag-1 autocorrelation reached {gap_checks['Lag-1 autocorrelation of residuals'].max():.2f}, so we used Newey–West standard errors with two lags for the regression intervals. The wait series’ lag-7 correlations were {_acf7['Disney']:.2f} at Disney and {_acf7['Universal']:.2f} at Universal, giving little evidence of a repeating weekly pattern in this window.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## How accurate are next-day forecasts?

    We scored seven models on the same 15 dates starting November 21. For each date, we refit each model using only earlier observations. The first training window contained 14 days. We compared yesterday’s wait, the previous week’s same weekday, the training mean, a calendar regression, two ARIMA specifications and a weekly SARIMA model. Mean absolute error (MAE) measures how far the forecasts missed, in minutes.
    """)
    return


@app.cell
def forecast_eval(cal, daily, pd, sm):
    import warnings
    from statsmodels.tsa.arima.model import ARIMA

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
    return ARIMA, FIRST_TRAIN_DAYS, forecasts, warnings


@app.cell
def forecast_scores(cal, daily, forecasts, mo, np, pd):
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


@app.cell
def forecast_tests(daily, forecasts, mo, pd, stats):
    def _paired(name, model):
        """Paired comparison of absolute errors on the same test days: model minus naive."""
        _abs_err = lambda m: (forecasts[name][m] - daily[name]).abs().dropna()
        _d = _abs_err(model) - _abs_err("Naive (yesterday)")
        return {"resort": name, "model": model, "MAE change vs naive (min)": _d.mean(),
                "paired t-test p": stats.ttest_1samp(_d, 0).pvalue}

    _check = ["ARIMA(1,0,0)", "Regression: weekend + holiday", "SARIMA(1,0,0)(1,0,0)7", "Seasonal naive (same weekday last week)"]
    paired_tests = pd.DataFrame([_paired(n, m) for n in forecasts for m in _check]).round(3)
    mo.ui.table(paired_tests, selection=None)
    return (paired_tests,)


@app.cell
def _(ARIMA, daily, mo, pd, warnings):
    from statsmodels.stats.diagnostic import acorr_ljungbox

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _fits = {n: ARIMA(daily[n].values, order=(1, 0, 0)).fit() for n in ["Disney", "Universal"]}
    ar1_diagnostics = pd.DataFrame({
        n: {"phi (AR coefficient)": f.params[1], "mean level (min)": f.params[0],
            "Ljung-Box p, lag 5": acorr_ljungbox(f.resid, lags=[5], return_df=True)["lb_pvalue"].iloc[0]}
        for n, f in _fits.items()
    }).T.round(3)
    mo.ui.table(ar1_diagnostics.reset_index(names="resort"), selection=None)
    return (ar1_diagnostics,)


@app.cell(hide_code=True)
def _(ar1_diagnostics, mo, paired_tests, scores):
    _row = lambda n, m: scores[n].loc[m]
    _nv = "Naive (yesterday)"
    _best = {n: scores[n].index[0] for n in scores}
    _gain = {n: _row(n, _nv)["MAE (min)"] - scores[n]["MAE (min)"].iloc[0] for n in scores}
    _smart = paired_tests[~paired_tests["model"].str.contains("easonal|SARIMA")]
    _pmin = _smart["paired t-test p"].min()
    mo.md(f"""
    Repeating yesterday’s wait missed by **{_row('Disney', _nv)['MAE (min)']:.1f} minutes at Disney** and **{_row('Universal', _nv)['MAE (min)']:.1f} minutes at Universal** on average. The lowest MAE came from {_best['Disney']} at Disney and {_best['Universal']} at Universal. Their gains over yesterday’s wait were {_gain['Disney']:.1f} and {_gain['Universal']:.1f} minutes, respectively. For the nonseasonal alternatives included in the paired tests, p-values were at least {_pmin:.2f}. Those tests are exploratory because errors on adjacent days can be related.

    For an AR(1) fitted to each full series, the smallest lag-5 Ljung–Box p-value was {ar1_diagnostics['Ljung-Box p, lag 5'].min():.2f}. The diagnostic has limited power with this sample. At Universal, the yesterday baseline missed by {_row('Universal', _nv)['MAE holiday days']:.1f} minutes during the holiday window and {_row('Universal', _nv)['MAE ordinary days']:.1f} minutes on ordinary test days. Yesterday’s waits provided a competitive benchmark, with larger errors at Universal and especially during Thanksgiving.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 4. Limitations

    We observed one Thanksgiving in a 29-day window. We selected November 21–29 after seeing the plot, so the regression intervals do not fully reflect uncertainty about that choice. The holiday indicator also absorbs other changes that happened during the same dates, such as special events and operating schedules. Weather could help explain the shared drop on November 25, but we did not measure it. A reader should look for the larger Universal holiday increase across multiple years and holidays before using it to plan a trip.

    Our outcome is a mean of posted waits. Resorts can differ in how they post estimates, and we have no timed waits to check whether the same gap holds for actual time in line. The fixed panel also leaves out intermittently reporting rides, including rides that close and may redirect guests elsewhere. Equal park weights describe an average park within each resort. They do not reflect how visitors split their time across parks or rides.

    The forecast comparison covers just 15 next-day predictions, and the first fit uses two weeks of training data. That gives a weekly model little data to learn from. Forecasts scored on adjacent dates also share most of their training data, so the paired tests give only an approximate measure of uncertainty. We would collect a full year of posted waits, add operating schedules and weather, and compare next-day and week-ahead forecast errors over multiple holiday and ordinary periods. Timed queue observations would help check whether the posted wait patterns reflect visitors’ experiences.
    """)
    return


@app.cell(hide_code=True)
def _(FIRST_TRAIN_DAYS, daily, mo, scores):
    _s = lambda n, m, c="MAE (min)": scores[n].loc[m, c]
    _nv, _sn, _sar, _ar = ("Naive (yesterday)", "Seasonal naive (same weekday last week)",
                           "SARIMA(1,0,0)(1,0,0)7", "ARIMA(1,0,0)")
    _sar_vs_ar = {n: _s(n, _sar) - _s(n, _ar) for n in scores}
    _sat = daily[daily.index.dayofweek == 5]["Universal"].mean() - daily["Universal"].mean()
    mo.md(f"""
    # 5. One decision defended

    We chose a nonseasonal forecast for this dataset. Cell `forecast_eval` fits the weekly and nonweekly alternatives on the same expanding training windows, starting with {FIRST_TRAIN_DAYS} days. Cell `forecast_scores` compares their one-day-ahead errors on the same 15 dates.

    A weekly term is a reasonable choice if school and work schedules create a recurring weekday pattern. In our data, Universal’s Saturday mean was {_sat:+.1f} minutes relative to its overall mean. A fitted weekly effect is a stronger alternative than simply copying last week, because it can learn how much weight to give the weekly pattern. We tested that version by adding a lag-7 seasonal term to the same AR(1) model.

    | Forecast | Disney MAE (min) | Universal MAE (min) |
    | --- | ---: | ---: |
    | Yesterday’s wait | {_s('Disney', _nv):.2f} | {_s('Universal', _nv):.2f} |
    | AR(1) | {_s('Disney', _ar):.2f} | {_s('Universal', _ar):.2f} |
    | AR(1) with a weekly seasonal term | {_s('Disney', _sar):.2f} | {_s('Universal', _sar):.2f} |
    | Same weekday last week | {_s('Disney', _sn):.2f} | {_s('Universal', _sn):.2f} |

    Adding the fitted term changed MAE by {_sar_vs_ar['Disney']:+.2f} minutes at Disney and {_sar_vs_ar['Universal']:+.2f} minutes at Universal. The weekly model did not offer a clear advantage over the simpler alternatives in this window. The cost of assuming a strong weekly pattern was clearest at Universal. Copying the previous week’s same weekday produced an ordinary-day MAE of {_s('Universal', _sn, 'MAE ordinary days'):.2f} minutes versus {_s('Universal', _nv, 'MAE ordinary days'):.2f} for yesterday’s wait. The week after Thanksgiving, that rule carried holiday-level waits forward into ordinary days.

    We would reconsider a weekly term if it consistently reduced errors across several months of rolling forecasts, including weeks well outside major holidays.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # AI disclosure

    We used Claude (Anthropic) to consolidate the three drafts, find the bugs listed above, write the analysis code
    and draft explanatory text. We used ChatGPT to revise the report markdown and organize it around the rubric. The team made and checked the judgement calls: the question, which outliers are
    real, the holiday window, and which limitation matters most. *(Edit this paragraph to describe your team's
    actual use.)*
    """)
    return


if __name__ == "__main__":
    app.run()
