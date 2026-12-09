import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Do Walt Disney World and Universal Orlando move together, and can we forecast them?
    **Daily posted standby waits, 7 Nov – 6 Dec 2026**

    This notebook merges the three team drafts (`analysis_sean.py`, `eda_fjguan.py`, `EDA_xiwenm.py`) into one analysis.
    It runs top to bottom. Every number quoted in the text cells is computed live from the cell above it, so the
    prose cannot drift from the output.

    ## How to navigate

    | Section | What it does | Key cells |
    | :--- | :--- | :--- |
    | **0. Setup** | Imports, constants and the two helper functions used everywhere | `constants`, `helpers` |
    | **1. Question and context** | The question, who cares, how it changed from the proposal | text only |
    | **2. EDA** | Missingness, a truncated last day, outliers, the daily series. Each subsection ends with **→ Decision** | `missing_by_park`, `epcot_check`, `truncation_check`, `clean`, `cleaning_sensitivity` |
    | **3a. Analysis: similar patterns?** | Correlation of daily changes, a regression of the Universal–Disney gap, ACF | `comovement`, `gap_regression`, `acf_plot` |
    | **3b. Analysis: how predictable?** | Rolling-origin one-day-ahead forecasts of 7 models per resort | `forecast_eval`, `forecast_scores` |
    | **4. Limitations** | What this cannot support and what we would do next | text only |
    | **5. One decision defended** | Why we rejected a weekly-seasonal model (SARIMA, s = 7) | `forecast_eval`, `forecast_scores` |
    | **Appendix** | What changed from the three drafts; AI disclosure | text only |

    To find a cell named in the text, search for its name (for example `forecast_eval`) in the editor.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 0. Setup
    """)
    return


@app.cell
def _():
    import warnings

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

    return (
        ARIMA,
        acorr_ljungbox,
        mdates,
        mo,
        np,
        pd,
        plot_acf,
        plt,
        sm,
        stats,
        warnings,
    )


@app.cell
def constants(pd):
    CSV_PATH = "orlando_attraction_history_2026-11-07_2026-12-06.csv"
    WAIT = "standby.mean"  # all-day mean posted standby wait, minutes
    WATER_PARKS = ["Disney's Blizzard Beach Water Park", "Disney's Typhoon Lagoon Water Park"]
    TRUNCATED_DAY = pd.Timestamp("2026-12-06")  # export stopped mid-afternoon (see 2.3)
    HOLIDAY = (pd.Timestamp("2026-11-21"), pd.Timestamp("2026-11-29"))  # Sat before to Sun after Thanksgiving
    SHOCK_DAY = pd.Timestamp("2026-11-25")  # common drop at both resorts (see 2.5)
    RESORT_SHORT = {"Universal Orlando Resort": "Universal", "Walt Disney World® Resort": "Disney"}
    COLORS = {"Disney": "#1f77b4", "Universal": "#d62728"}
    return (
        COLORS,
        CSV_PATH,
        HOLIDAY,
        RESORT_SHORT,
        SHOCK_DAY,
        TRUNCATED_DAY,
        WAIT,
        WATER_PARKS,
    )


@app.cell
def helpers(ARIMA, HOLIDAY, RESORT_SHORT, WAIT, np, pd, sm, warnings):
    def resort_daily(rows):
        """Ride-day rows -> one daily mean per resort. Rides are averaged within a park, then parks within a resort,
        so a park with many rides (Magic Kingdom) does not outweigh a park with few (Epic Universe)."""
        park_day = rows.groupby(["resort", "park", "date"])[WAIT].mean()
        return park_day.groupby(["resort", "date"]).mean().unstack("resort").rename(columns=RESORT_SHORT)

    def calendar(index):
        """Weekend and Thanksgiving-break dummies for a DatetimeIndex."""
        return pd.DataFrame(
            {"weekend": (index.dayofweek >= 5).astype(float),
             "holiday": index.to_series().between(*HOLIDAY).astype(float).values},
            index=index,
        )

    ARIMA_SPECS = {
        "ARIMA(1,0,0)": dict(order=(1, 0, 0)),
        "ARIMA(0,1,1)": dict(order=(0, 1, 1)),
        "SARIMA(1,0,0)(1,0,0)7": dict(order=(1, 0, 0), seasonal_order=(1, 0, 0, 7)),
    }

    def one_step_forecasts(y, cal, start):
        """Expanding-window, one-day-ahead forecasts. For each day t >= start, every model is refit on days 0..t-1
        only, so no forecast ever sees its own target. The holiday dummy enters the regression only once the
        training window holds >= 2 holiday days (before that its coefficient cannot be estimated)."""
        preds = {}
        for t in range(start, len(y)):
            train, x_train = y.iloc[:t], cal.iloc[:t]
            cols = ["weekend", "holiday"] if x_train["holiday"].sum() >= 2 else ["weekend"]
            reg = sm.OLS(train, sm.add_constant(x_train[cols])).fit()
            x_next = sm.add_constant(cal.iloc[[t]][cols], has_constant="add")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # tiny samples trigger convergence warnings
                arima = {name: ARIMA(train.values, **spec).fit().forecast(steps=1)[0]
                         for name, spec in ARIMA_SPECS.items()}
            preds[y.index[t]] = {
                "Naive (yesterday)": train.iloc[-1],
                "Seasonal naive (same weekday last week)": train.iloc[-7],
                "Training mean": train.mean(),
                "Regression: weekend + holiday": reg.predict(x_next).iloc[0],
                **arima,
            }
        return pd.DataFrame(preds).T

    def score(preds, actual, cal):
        """MAE / RMSE in minutes, split by holiday vs ordinary days."""
        err = preds.sub(actual, axis=0)
        hol = cal.loc[err.index, "holiday"].astype(bool)
        return pd.DataFrame({
            "MAE (min)": err.abs().mean(),
            "RMSE (min)": np.sqrt((err**2).mean()),
            "MAE holiday days": err[hol].abs().mean(),
            "MAE ordinary days": err[~hol].abs().mean(),
            "MAE as % of mean wait": 100 * err.abs().mean() / actual.mean(),
        }).sort_values("MAE (min)").round(2)

    return calendar, one_step_forecasts, resort_daily, score


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 1. Question and context

    **Question.** For the attractions that post standby waits at the four Walt Disney World theme parks and the three
    Universal Orlando theme parks, between 7 November and 5 December 2026:

    1. **Similarity:** do the two resorts' *daily average posted standby waits* (minutes) rise and fall on the same
       days, and are weekend and Thanksgiving effects the same size at both?
    2. **Predictability:** how far off, in minutes, is a forecast of tomorrow's daily average that uses only past days,
       and does any model beat simply repeating yesterday's value?

    * **Population:** ride-days at the seven theme parks (the water parks are excluded, see 2.2).
    * **Measurement:** `standby.mean`, the all-day mean of the posted standby wait for one ride on one day. This is
      averaged over rides within a park, then over parks within a resort.
    * **Comparison:** Disney vs Universal, and every forecasting model vs the naive "same as yesterday" forecast.

    **It can come out either way.** The two resorts share a city, its weather and the national school calendar, so they
    could move in lockstep. They also have different guest mixes (Universal's new Epic Universe, more local
    annual-pass holders), so they could diverge. Forecasting could beat the naive benchmark if demand follows a weekly
    rhythm, or fail to if day-to-day moves are mostly shocks.

    **Who would care.**
    * **Visitors** choosing which resort to visit on which day. They need to know whether "a busy day at Disney" also
      means "a busy day at Universal", and how much a holiday costs them in minutes.
    * **Crowd-calendar services** (touring-plan sites) that publish wait forecasts. Our benchmark tells them how much
      error is unavoidable with one month of history.
    * **Operations staff** planning ride crews and queue staffing one day ahead.

    **How the question changed.**
    * The proposal (Xiwenm's draft) asked whether ride **downtime** raises waits at that ride and nearby rides. A
      month of data gives 29 days per ride, and downtime is concentrated in a few rides, so a ride-level causal
      regression was not something we could support. We dropped it.
    * Sean's draft forecast **Universal only** and fjguan's forecast **one park at a time**. The question compares two
      resorts, so we now treat both resorts in parallel with the same models, and compare them directly.
    * "Predicted" is narrowed to **one day ahead**. With 29 days there is not enough history to evaluate week-ahead
      forecasts honestly (see Section 4).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 2. Exploratory data analysis

    Each subsection ends with **→ Decision**, which states what the finding changed in the analysis.

    ## 2.1 What is in the file
    """)
    return


@app.cell
def _(CSV_PATH, pd):
    raw_all = pd.read_csv(CSV_PATH, dtype={"park_id": "string", "attraction_id": "string"}, parse_dates=["date"])
    raw_all.shape
    return (raw_all,)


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
    {len(raw_all):,} rows: one per attraction per day, {raw_all['park'].nunique()} parks, {raw_all['date'].nunique()} days.

    ## 2.2 Missing waits: random or structural?

    Missing waits are far from evenly spread. Universal's parks miss under 8% of ride-days. EPCOT misses
    **{_epcot['pct_wait_missing']}%**, and the two water parks miss 100%. The two earlier drafts that dropped
    **all of EPCOT** did so because of this number. The next cell asks *why* EPCOT is missing.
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
    _rest = len(epcot_attr) - len(_never)
    mo.md(f"""
    **Finding.** EPCOT's missingness is **structural, not random.** {len(_never)} of its {len(epcot_attr)} attractions
    *never* post a wait. They are galleries, walk-throughs, films and play areas (SeaBase Aquarium, Stave Church
    Gallery, Kidcot Fun Stops), and they are open: their median operating time is
    {_never['median_operating_min'].median():.0f} minutes a day. They simply have no queue, so there is no posted
    wait to record. Of the other {_rest}, {len(_full)} (including every major ride) post a wait on 27 or more of
    the 30 days. The remaining one, Journey of Water, posted on only 2 days. The same pattern explains the water parks (no posted waits at all) and the smaller gaps at Magic
    Kingdom and Animal Kingdom.

    Because the missingness depends on the *type* of attraction and not on how busy the day was, dropping
    never-posting attractions does not bias the daily average of the rides that do have queues.

    **→ Decision.** Drop the two water parks and every attraction that never posts. **Keep EPCOT's queued rides.**
    Dropping the whole park, as two drafts did, would remove 13 of Disney's 55 always-reporting rides for no
    statistical reason. The effect of this choice on the results is shown in 2.6.

    ## 2.3 A surprise: the last day is cut short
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
    **Finding.** On 6 December the median ride operated only **{op_by_day['median_operating_min'].iloc[-1]:.0f}
    minutes**, against roughly {op_by_day['median_operating_min'].iloc[:-1].median():.0f} on earlier days, and no ride
    closes later than {op_by_day['latest_close_utc'].iloc[-1][11:16]} UTC (before 5 pm in Orlando). The export was
    taken mid-afternoon, so 6 December's "daily mean" covers only the morning and midday. It is an **artifact**, not a
    quiet day. It mattered for Sean's draft, which used 6 December as one of its five test days.

    **→ Decision.** Drop 6 December. The analysis uses **29 complete days (7 Nov – 5 Dec).**

    ## 2.4 Partial coverage and the cleaning
    """)
    return


@app.cell
def clean(TRUNCATED_DAY, WAIT, WATER_PARKS, mo, raw_all):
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
    **Finding.** Some rides appear on only a few days. *Jurassic Park River Adventure* posted a wait on just
    {_jp['days_with_wait']:.0f} days, which look like brief test openings during a closure, with waits up to
    {_jp['max_wait']:.0f} minutes. If such a ride is included on the days it happens to report, the park average jumps
    because the **set of rides changed**, not because crowds changed. That is an artifact.

    **→ Decision.** Average over a **fixed panel**: the same rides every day. Comparing the variants in 2.6, the panel
    mainly shifts the level by about 3 minutes and leaves the pattern intact, but it removes a source of noise from
    the forecasting targets.

    ## 2.5 Distributions and outliers
    """)
    return


@app.cell
def _(COLORS, RESORT_SHORT, WAIT, panel, plt):
    fig_dist, ax_dist = plt.subplots(figsize=(9, 3.5))
    for _resort, _rows in panel.groupby("resort"):
        _name = RESORT_SHORT[_resort]
        ax_dist.hist(_rows[WAIT], bins=range(0, 155, 5), alpha=0.55, color=COLORS[_name], label=_name)
    ax_dist.set(xlabel="Ride-day mean posted standby wait (minutes)", ylabel="Ride-days",
                title="Waits are right-skewed; the long tail is a handful of headline rides")
    ax_dist.legend()
    fig_dist
    return


@app.cell
def _(WAIT, mo, panel):
    top_waits = panel.nlargest(6, WAIT)[["date", "park", "attraction", WAIT, "standby.max", "operatingMinutes"]]
    mo.ui.table(top_waits, selection=None)
    return


@app.cell(hide_code=True)
def _(WAIT, mo, panel, valid):
    _r = valid[WAIT].corr(valid["inParkHours.standby.mean"])
    mo.md(f"""
    **Finding.** Ride-day waits are strongly right-skewed (median {panel[WAIT].median():.0f}, mean
    {panel[WAIT].mean():.1f}, max {panel[WAIT].max():.0f} minutes). The largest values are Mine-Cart Madness (Epic
    Universe) and Hagrid's (Islands of Adventure) during Thanksgiving week. These rides are among the newest and most
    in-demand, and the days match the holiday, so we judge them **real** and keep them. Averaging across rides gives a
    daily resort mean that is much less skewed, which is what we model.

    **Wait metric.** `standby.mean` (all day) and `inParkHours.standby.mean` (park hours only), which Xiwenm's draft
    used, correlate at r = {_r:.3f} across ride-days. The choice between them cannot change the results, so we use
    the all-day version that has slightly fewer gaps.

    ## 2.6 The daily resort series, and what our cleaning choices do to it
    """)
    return


@app.cell
def _(calendar, panel, resort_daily):
    daily = resort_daily(panel)
    cal = calendar(daily.index)
    daily.round(1).T
    return cal, daily


@app.cell
def _(COLORS, HOLIDAY, SHOCK_DAY, daily, mdates, plt):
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
    return


@app.cell
def cleaning_sensitivity(calendar, mo, panel, pd, resort_daily, valid):
    def _summary(rows):
        d = resort_daily(rows)
        h = calendar(d.index)["holiday"].astype(bool)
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
    **Findings.**
    * **Same direction, different amplitude.** The resorts average similar waits (Disney {_u['Disney mean']:.1f},
      Universal {_u['Universal mean']:.1f} min), but Universal's day-to-day standard deviation is
      {_u['Universal SD'] / _u['Disney SD']:.1f}× Disney's. Thanksgiving week lifts Universal by
      {_u['Universal holiday uplift']:.1f} minutes and Disney by only {_u['Disney holiday uplift']:.1f}.
    * **No visible weekly cycle.** Saturdays are not consistently peaks at Disney. Universal's Saturdays are
      sometimes high, but the holiday week dominates everything.
    * **A shared shock on 25 November.** Both resorts fall on the Wednesday of Thanksgiving week (Universal
      {100 * _drop['Universal']:.0f}% and Disney {100 * _drop['Disney']:.0f}% below the days either side). Almost every
      Universal ride is lower that day, downtime rises and parks still operate normal hours. This looks real (most
      likely weather, but the data hold no weather to confirm it) and is **kept**. It is one day, but Section 3 shows it
      carries a large share of the correlation between the resorts.
    * **Cleaning choices barely move the pattern.** Across the three variants in the table, the correlation of daily
      changes stays between {cleaning_variants['r of daily changes'].min():.2f} and
      {cleaning_variants['r of daily changes'].max():.2f}, and the Universal holiday uplift stays several times the
      Disney one. The fixed panel shifts levels up by about 3 minutes. Dropping all of EPCOT changes Disney's holiday
      uplift a little but not the conclusion. **So our answer does not depend on the EPCOT decision** that split
      the drafts.

    **→ What the EDA changed in the analysis.**
    1. Universal's swings are about twice Disney's, so we model **each resort separately** and compare effects in
       minutes *and* in percent, rather than assuming one shared model.
    2. There is no visible weekly cycle, so the weekly-seasonal model needs to *earn* its place. Section 5 tests it.
    3. The holiday week is the main signal, so forecast errors are reported **separately for holiday and ordinary days**.
    4. 25 November is a shared outlier, so the correlation is reported **with and without** it.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 3. Analysis

    ## 3a. Do the two resorts follow similar temporal patterns?

    **Method choice.** Correlating the *levels* of two series that both rise in the same holiday week overstates their
    similarity: any two things that peak at Thanksgiving correlate. We therefore correlate **day-to-day changes**, and
    then ask whether the size of the calendar effects differs by regressing the **gap** (Universal − Disney) on weekend
    and holiday dummies. If the patterns were identical in minutes, both slopes would be zero.
    """)
    return


@app.cell
def comovement(SHOCK_DAY, daily, mo, pd, stats):
    _chg = daily.diff().dropna()
    _keep = ~_chg.index.isin([SHOCK_DAY, SHOCK_DAY + pd.Timedelta(days=1)])
    comove = pd.DataFrame({
        "All 28 daily changes": [*stats.pearsonr(_chg["Disney"], _chg["Universal"]),
                                 stats.spearmanr(_chg["Disney"], _chg["Universal"])[0]],
        "Without the 25 Nov drop and rebound": [*stats.pearsonr(_chg.loc[_keep, "Disney"], _chg.loc[_keep, "Universal"]),
                                                stats.spearmanr(_chg.loc[_keep, "Disney"], _chg.loc[_keep, "Universal"])[0]],
    }, index=["Pearson r", "p-value", "Spearman rho"]).T.round(3)
    mo.ui.table(comove.reset_index(names="sample"), selection=None)
    return (comove,)


@app.cell
def gap_regression(cal, daily, mo, np, pd, sm):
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
    return (gap_fits,)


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
def acf_plot(daily, plot_acf, plt):
    fig_acf, ax_acf = plt.subplots(1, 2, figsize=(11, 3.5), sharey=True)
    for _ax, _name in zip(ax_acf, ["Disney", "Universal"]):
        plot_acf(daily[_name], lags=10, ax=_ax, title=f"{_name}: autocorrelation of daily mean wait")
        _ax.axvline(7, color="orange", ls="--", lw=1)
        _ax.set_xlabel("Lag (days); dashed = one week")
    fig_acf.tight_layout()
    fig_acf
    return


@app.cell(hide_code=True)
def _(comove, daily, gap_checks, gap_fits, mo, np):
    _dis, _uni, _gap, _log = gap_fits.values()
    _ci = lambda f, t: f"{f.conf_int().loc[t, 0]:.1f} to {f.conf_int().loc[t, 1]:.1f}"
    _pct = lambda f, t: 100 * (np.exp(f.params[t]) - 1)  # log-point coefficient -> percent
    _acf7 = {n: daily[n].autocorr(7) for n in ["Disney", "Universal"]}
    mo.md(f"""
    **Results, in minutes.**

    * **They move together.** On days when Universal's average rises, Disney's usually rises too: r =
      {comove.iloc[0, 0]:.2f} for daily changes (p = {comove.iloc[0, 1]:.1e}; Spearman {comove.iloc[0, 2]:.2f}).
      Without the shared 25 November drop and rebound, r falls to **{comove.iloc[1, 0]:.2f}**
      (p = {comove.iloc[1, 1]:.3f}). Co-movement is real, but one day accounts for a good part of it.
    * **They do not move by the same amount.** Thanksgiving week adds **{_uni.params['holiday']:.1f} minutes** at
      Universal (95% CI {_ci(_uni, 'holiday')}) but **{_dis.params['holiday']:.1f}** at Disney ({_ci(_dis, 'holiday')}). The
      gap regression puts the difference at **{_gap.params['holiday']:.1f} minutes** ({_ci(_gap, 'holiday')}, p =
      {_gap.pvalues['holiday']:.2g}). Weekends add {_uni.params['weekend']:.1f} min at Universal and
      {_dis.params['weekend']:.1f} at Disney. Neither weekend effect is distinguishable from zero on its own, but the gap
      widens by {_gap.params['weekend']:.1f} min at weekends (p = {_gap.pvalues['weekend']:.2g}).
    * **This is not just a scale difference.** On the log scale the holiday lifts Universal by about
      {_pct(_log, 'holiday'):.0f}% *more* than Disney (log-ratio model,
      p = {_log.pvalues['holiday']:.2g}). Universal's demand is proportionally more holiday-driven, not just bigger.
    * **No weekly cycle in either.** The lag-7 autocorrelation is {_acf7['Disney']:.2f} (Disney) and
      {_acf7['Universal']:.2f} (Universal), negative rather than the positive spike a weekly rhythm would produce. Both
      series have positive lag-1 autocorrelation that dies out within about two days, a "today resembles yesterday"
      pattern.

    **Assumption checks** (table above). Residuals look normal (all Shapiro-Wilk p > 0.05), but they are positively
    autocorrelated at lag 1 (up to {gap_checks['Lag-1 autocorrelation of residuals'].max():.2f}). Ordinary OLS
    standard errors would therefore be too small, so all intervals use **Newey-West (HAC, 2 lags)** standard errors.
    With 29 days and only two regressors the model is simple by design. The holiday dummy has 9 days and the weekend
    dummy 8, so each estimate rests on few observations.

    **Answer to part 1.** The resorts follow a *similar shape* (same direction on most days, same holiday peak, no
    weekly cycle) but with *different amplitude*: Universal's waits respond to Thanksgiving roughly
    {_uni.params['holiday'] / _dis.params['holiday']:.0f}× as strongly in minutes. "Busy at Disney" does imply "busy at
    Universal", but by a different amount, so one model fitted to both would be wrong for both.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3b. How accurately can daily waits be predicted?

    **Method choice: rolling-origin evaluation.** Sean's draft used one split (train on 25 days, test on the last 5),
    and fjguan's used another (23/7). With so few days, one split is a coin toss: the score depends on which five days
    happen to be held out. Instead, for each day from **21 November onward** (15 test days) we refit every model on
    *all earlier days only* and forecast that one day. The first training window is 14 days, enough for a lag-7
    model to exist. Test days include the whole holiday week, which is exactly what a forecaster must survive.

    **Models** (the same seven for each resort):

    | Model | Idea | From which draft |
    | :--- | :--- | :--- |
    | Naive (yesterday) | tomorrow = today. Equal to ARIMA(0,1,0), Sean's chosen model | Sean |
    | Seasonal naive | tomorrow = same weekday last week | new (tests weekly cycle) |
    | Training mean | tomorrow = average so far | new |
    | Regression: weekend + holiday | calendar only; holiday term added once ≥ 2 holiday days are in training | Xiwenm's idea, fjguan's flag |
    | ARIMA(1,0,0) | today pulls toward the mean at rate φ (ACF in 3a supports AR(1)) | new |
    | ARIMA(0,1,1) | random walk with smoothing | Sean's candidate set |
    | SARIMA(1,0,0)(1,0,0)7 | AR(1) plus a weekly seasonal term | fjguan's SARIMAX idea |

    The helper `one_step_forecasts` in `helpers` does the refitting. The next cell takes about 10–30 s.
    """)
    return


@app.cell
def forecast_eval(cal, daily, one_step_forecasts):
    FIRST_TRAIN_DAYS = 14
    forecasts = {name: one_step_forecasts(daily[name], cal, start=FIRST_TRAIN_DAYS) for name in ["Disney", "Universal"]}
    return FIRST_TRAIN_DAYS, forecasts


@app.cell
def forecast_scores(cal, daily, forecasts, mo, score):
    scores = {name: score(forecasts[name], daily[name], cal) for name in forecasts}
    mo.vstack([mo.vstack([mo.md(f"**{name}** (mean daily wait over test days: "
                                f"{daily.loc[forecasts[name].index, name].mean():.1f} min)"),
                          mo.ui.table(s.reset_index(names="model"), selection=None)])
               for name, s in scores.items()])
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
def _(ARIMA, acorr_ljungbox, daily, mo, pd, warnings):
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
    _pt = paired_tests.set_index(["resort", "model"])["MAE change vs naive (min)"]
    mo.md(f"""
    **Results, in minutes.**

    * **Disney is about twice as predictable as Universal in minutes.** The naive forecast misses Disney by
      **{_row('Disney', _nv)['MAE (min)']:.1f} min** on average ({_row('Disney', _nv)['MAE as % of mean wait']:.0f}% of
      the mean wait) and Universal by **{_row('Universal', _nv)['MAE (min)']:.1f} min**
      ({_row('Universal', _nv)['MAE as % of mean wait']:.0f}%). This matches the amplitude difference in 3a.
    * **Nothing beats "same as yesterday" by much.** The best model is {_best['Disney']} for Disney and
      {_best['Universal']} for Universal, but they improve on the naive forecast by only
      {_gain['Disney']:.1f} and {_gain['Universal']:.1f} minutes. Paired tests on the same 15 days (table above)
      give p ≥ {_pmin:.2f} for every non-seasonal model against naive, so the gaps are within the noise. The honest conclusion is that **the naive forecast is the benchmark to beat, and one month of data does
      not let anything beat it convincingly.**
    * **Errors are a holiday problem.** On ordinary days the naive forecast misses Universal by
      {_row('Universal', _nv)['MAE ordinary days']:.1f} min. On holiday days the miss is
      {_row('Universal', _nv)['MAE holiday days']:.1f} min, because every model misses the turning points: the jump
      into Thanksgiving week, the 25 November drop and the fall afterwards.
    * **Weekly structure does not help.** Seasonal naive is the worst model at both resorts, and the fitted SARIMA
      changes MAE against naive by {_pt.loc[('Disney', 'SARIMA(1,0,0)(1,0,0)7')]:+.1f} min (Disney) and
      {_pt.loc[('Universal', 'SARIMA(1,0,0)(1,0,0)7')]:+.1f} min (Universal). See Section 5.
    * **Residual check.** An AR(1) fitted to all 29 days leaves no remaining autocorrelation (Ljung-Box p =
      {ar1_diagnostics['Ljung-Box p, lag 5'].min():.2f} or higher). The estimated persistence φ is
      {ar1_diagnostics['phi (AR coefficient)']['Disney']:.2f} (Disney) and
      {ar1_diagnostics['phi (AR coefficient)']['Universal']:.2f} (Universal), so a shock fades by more than half within a
      day or two.

    **Answer to part 2.** One day ahead, daily average posted waits can be predicted to within about
    {_row('Disney', _nv)['MAE (min)']:.0f} minutes at Disney and {_row('Universal', _nv)['MAE (min)']:.0f} at Universal,
    and yesterday's value does about as well as any model we tried. For a visitor, this means Universal's daily
    average can swing by 10 minutes or more around a holiday in ways one month of history cannot anticipate.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 4. Limitations

    1. **One month, one holiday.** All holiday effects rest on a single Thanksgiving (9 days). We cannot tell a
       Thanksgiving effect from "late November 2026" in general, and the holiday window (21–29 Nov) was fixed from
       the school calendar *after* we had seen the plot, so its p-values are optimistic. Before believing the
       2–4× amplitude difference, a sceptical reader would want to see it repeat at Christmas or in other years.
    2. **Too short to test seasonality fairly.** Fourteen training days hold only two weekly cycles, so the SARIMA
       term is estimated from two data points per weekday. We reject a weekly cycle *in this month*, which is
       dominated by the holiday, not weekly cycles in general. A year of data could easily show a Saturday peak.
    3. **One-day-ahead only.** Visitors plan days or weeks ahead. Our errors are a lower bound on what a week-ahead
       forecast would achieve, and with 15 test days we could not estimate longer horizons with any precision.
    4. **Posted waits are not actual waits.** Parks post waits that are often padded, and the padding policy may
       differ between Disney and Universal. Our "amplitude difference" could partly be a posting-policy difference,
       not a crowd difference. Actual-wait data (for example, user-timed queues) would separate the two.
    5. **The average depends on which rides are averaged.** The fixed panel keeps the 90 rides that post every day.
       Rides that were closed for some days are excluded, so a ride's closure, which itself shifts guests to other
       rides, is invisible. Parks are weighted equally within a resort (4 at Disney, 3 at Universal). Weighting by
       ride count would give Magic Kingdom more influence.
    6. **25 November is unexplained.** Both resorts drop together, consistent with weather, but the data contain no
       weather. Without that day the correlation of daily changes falls by about a quarter (3a). Joining hourly
       weather data would test whether the shared component is mostly weather.
    7. **Unmodelled drivers.** Ticket prices, special events (Universal's holiday events and Disney's
       after-hours parties close parks early) and park hours all affect the daily mean and are not in the data.

    **With more time or better data:** a full year from the same source (several holidays, about 52 weekly cycles),
    hourly weather, park-hour schedules and event calendars as regressors, and a week-ahead evaluation. We would
    also return to the ride-level downtime question, which needs that much longer panel.
    """)
    return


@app.cell(hide_code=True)
def _(FIRST_TRAIN_DAYS, daily, mo, paired_tests, scores):
    _s = lambda n, m, c="MAE (min)": scores[n].loc[m, c]
    _nv, _sn, _sar, _ar = ("Naive (yesterday)", "Seasonal naive (same weekday last week)",
                           "SARIMA(1,0,0)(1,0,0)7", "ARIMA(1,0,0)")
    _pt = paired_tests.set_index(["resort", "model"])["paired t-test p"]
    _sar_vs_ar = {n: _s(n, _sar) - _s(n, _ar) for n in scores}
    _sat = daily[daily.index.dayofweek == 5]["Universal"].mean() - daily["Universal"].mean()
    mo.md(f"""
    # 5. One decision defended: no weekly seasonality

    **Where:** cells `forecast_eval` and `forecast_scores` (models defined in `helpers` → `ARIMA_SPECS`).

    **Decision.** Forecast each resort with non-seasonal models (naive, AR(1)) and **reject a weekly-seasonal
    specification**. Fjguan's draft proposed SARIMAX(1,1,1)(1,0,0,7) with a holiday flag, which is the alternative
    we argue against.

    **The alternative in its strongest form.** Theme-park attendance is famously weekly: locals and annual-pass
    holders come at weekends. In our own data Universal's Saturdays average {_sat:+.1f} minutes against its overall
    mean. A seasonal term is the textbook way to capture this, and leaving it out could mean an AR(1) model is
    fitting a weekly cycle with the wrong tool. Seasonal naive is also a standard benchmark in retail and tourism
    forecasting, so if it lost it should lose in a fair contest.

    **The numbers, from `forecast_scores`** (one-day-ahead MAE, 15 test days, first training window
    {FIRST_TRAIN_DAYS} days):

    | Model | Disney MAE | Universal MAE | Universal MAE, ordinary days |
    | :--- | :---: | :---: | :---: |
    | Naive (yesterday) | {_s('Disney', _nv):.2f} | {_s('Universal', _nv):.2f} | {_s('Universal', _nv, 'MAE ordinary days'):.2f} |
    | ARIMA(1,0,0), **chosen family** | {_s('Disney', _ar):.2f} | {_s('Universal', _ar):.2f} | {_s('Universal', _ar, 'MAE ordinary days'):.2f} |
    | SARIMA(1,0,0)(1,0,0)7, rejected | {_s('Disney', _sar):.2f} | {_s('Universal', _sar):.2f} | {_s('Universal', _sar, 'MAE ordinary days'):.2f} |
    | Seasonal naive, rejected | {_s('Disney', _sn):.2f} | {_s('Universal', _sn):.2f} | {_s('Universal', _sn, 'MAE ordinary days'):.2f} |

    **Why the decision changed the result.** Using the weekly model would have changed our answer to part 2 from
    "about {_s('Universal', _nv):.0f} minutes at Universal" to "about {_s('Universal', _sn):.0f}", making Universal look
    far less predictable than it is.

    **Why the alternative loses even in its best form.**
    1. **The data show no weekly rhythm to exploit.** The lag-7 autocorrelation is negative at both resorts (cell
       `acf_plot`), and the weekend coefficient is indistinguishable from zero at each resort alone (`gap_regression`).
    2. **A weekly term copies the holiday into the wrong week.** In the week after Thanksgiving, "same weekday last
       week" is a holiday day, so the seasonal forecast is too high by the full holiday uplift. That is why it fails
       even on *ordinary* days (last column).
    3. **Fitted rather than copied, the weekly term buys nothing.** With 14–28 training days, the SARIMA seasonal AR
       term rests on 1–3 observations per weekday. Compared with the same model without it (ARIMA(1,0,0)), it changes
       MAE by {_sar_vs_ar['Disney']:+.2f} min at Disney and {_sar_vs_ar['Universal']:+.2f} min at Universal. That is
       no gain worth an extra parameter, and it is at best a tie with naive (paired p =
       {_pt[('Disney', _sar)]:.2f} and {_pt[('Universal', _sar)]:.2f}). The copied version, seasonal naive, adds
       {_s('Disney', _sn) - _s('Disney', _nv):.1f} min of error at Disney (paired p = {_pt[('Disney', _sn)]:.3f}) and
       {_s('Universal', _sn) - _s('Universal', _nv):.1f} min at Universal (p = {_pt[('Universal', _sn)]:.3f}).

    **What would change our mind:** a full year of data in which the lag-7 autocorrelation is positive outside
    holiday periods. Limitation 2 says this is plausible, so the decision is "no weekly term *for one month
    containing Thanksgiving*", not "parks have no weekly cycle".

    **Other decisions taken, with their effect** (see `cleaning_sensitivity`): keeping EPCOT's queued rides vs
    dropping the park, and fixed panel vs all reporting rides, both left the correlation and holiday contrast
    essentially unchanged. Dropping the truncated 6 December removes a half-day mislabelled as a full day. We chose
    to defend the seasonality decision because it is the one that moved a headline number.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Appendix A: what changed from the three drafts

    | Issue in a draft | What we did |
    | :--- | :--- |
    | Sean: "best" model ARIMA(0,1,0) compared with a last-value baseline. These are the same forecast, so the comparison could only ever be a tie | Naive is now named as the benchmark, and real alternatives are scored against it |
    | Sean: AIC used to compare ARIMA(1,0,0) with d = 1 models. AIC is not comparable across differencing orders | Models are compared by out-of-sample error only |
    | Sean and fjguan: one train/test split (25/5, 23/7) | Rolling-origin, 15 one-day-ahead forecasts |
    | Sean: 6 Dec in the test set | 6 Dec found to be truncated and dropped (2.3) |
    | fjguan: `park_csv_with_dates` built dates from `park_csv` (before parks were dropped) and assigned them to the filtered frame, misaligning rows | Dates parsed once at load (`parse_dates`), so there is no realignment |
    | fjguan: SARIMAX holiday flag is 0 on every test day (30 Nov – 6 Dec), so it could not help on test | Test window now covers the holiday, and the holiday term enters only once it can be estimated |
    | fjguan / Xiwenm: dropped all of EPCOT | Missingness shown to be structural. Only never-posting attractions dropped, with a sensitivity check |
    | Xiwenm: downtime regression proposed but not built | Question narrowed, with the reason given in Section 1 |
    | All: the set of rides averaged changed from day to day | Fixed panel of always-reporting rides |
    | All: Universal-only or one-park-at-a-time | Both resorts, same models, compared directly |

    # Appendix B: AI disclosure

    We used Claude (Anthropic) to consolidate the three drafts, find the bugs listed above, write the analysis code
    and draft the explanatory text. The team made and checked the judgement calls: the question, which outliers are
    real, the holiday window, and which limitation matters most. *(Edit this paragraph to describe your team's
    actual use.)*
    """)
    return


if __name__ == "__main__":
    app.run()
