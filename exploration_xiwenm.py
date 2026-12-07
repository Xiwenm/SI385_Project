import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    from pathlib import Path
    from io import BytesIO
    import zipfile

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import statsmodels.formula.api as smf
    from getpass import getpass
    import requests
    import os
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo
    import seaborn as sns

    return ZoneInfo, datetime, mo, pd, plt, requests, sns, timedelta


@app.cell
def _(mo, requests):
    api_url = "https://api.themeparks.wiki/v1"

    orlando_resorts = {
        "universalresort_orlando",
        "waltdisneyworldresort"
    }

    def themeparks_get(path, *, params=None, headers=None):
        response = requests.get(
            f"{api_url}/{path}",
            params=params,
            headers=headers,
            timeout=60,
        )
        response.raise_for_status()
        return response.json()

    orlando_parks = sorted(
        [
            (destination["name"], park["name"], park["id"])
            for destination in themeparks_get("destinations")["destinations"]
            if destination["slug"] in orlando_resorts
            for park in destination["parks"]
        ],
        key=lambda park: (park[0], park[1]),
    )

    mo.stop(not orlando_parks, mo.md("No matching Orlando-area parks were found."))
    return orlando_parks, themeparks_get


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    API key: tpw_oj4-wWLf_9Zm9YGX3LYNdeA33Mt1bsP8C3d6XUtmM
    """)
    return


@app.cell
def _(mo):
    history_key_input = mo.ui.text(
        label="ThemeParks.wiki API key",
        kind="password",
    ).form(submit_button_label="Load 30 days")

    history_key_input
    return (history_key_input,)


@app.cell
def _(
    ZoneInfo,
    datetime,
    history_key_input,
    mo,
    orlando_parks,
    pd,
    requests,
    themeparks_get,
    timedelta,
):
    # Block 1 — Extract historical data without computing statistics

    history_key = (history_key_input.value or "").strip()
    mo.stop(not history_key, mo.md("Enter your API key."))

    history_end = datetime.now(ZoneInfo("America/New_York")).date()
    history_start = history_end - timedelta(days=29)

    history_rows = []
    history_errors = []

    for _resort, _park_name, _park_id in orlando_parks:
        try:
            _payload = themeparks_get(
                f"entity/{_park_id}/history/daily",
                params={
                    "from": history_start.isoformat(),
                    "to": history_end.isoformat(),
                },
                headers={"x-api-key": history_key},
            )

            for _entity in _payload["entities"]:
                if _entity["entityType"] == "ATTRACTION":
                    for _day in _entity["days"]:
                        history_rows.append({
                            **_day,
                            "resort": _resort,
                            "park": _park_name,
                            "park_id": _park_id,
                            "attraction": _entity["name"],
                            "attraction_id": _entity["id"],
                        })

        except (requests.RequestException, ValueError, KeyError) as _error:
            history_errors.append({"park": _park_name, "error": str(_error)})

    # Retains all columns returned in daily attraction records.
    # Statistics such as mean and median come directly from the API.
    # This endpoint does not include individual wait-time observations.

    # At the end of your historical data cell
    orlando_history = pd.json_normalize(history_rows)
    return history_end, history_errors, history_start, orlando_history


@app.cell
def _(history_end, history_errors, history_start, mo, orlando_history):
    # New Marimo cell
    mo.stop(
        orlando_history.empty,
        mo.md("No historical records were loaded. Check `history_errors`.")
    )

    history_csv_name = (
        f"orlando_attraction_history_{history_start}_{history_end}.csv"
    )

    mo.vstack([
        mo.md(
            f"**{len(orlando_history):,} daily attraction records** "
            f"from **{orlando_history['park_id'].nunique()} parks**."
        ),
        mo.md(f"**Park requests that failed:** {len(history_errors)}"),
        mo.download(
            data=orlando_history.to_csv(index=False).encode("utf-8-sig"),
            filename=history_csv_name,
            mimetype="text/csv",
            label="Download all Orlando history as CSV",
        ),
    ])
    return


@app.cell
def _(mo, orlando_history):
    park_slider = mo.ui.dropdown(
        options=["All parks"] + sorted(
            orlando_history["park"].dropna().unique().tolist()
        ),
        value="All parks",
        label="Select park"
    )

    park_slider
    return (park_slider,)


@app.cell
def _(history_errors, mo, orlando_history, park_slider, pd):
    # Block 3 — Display all extracted columns

    history_view = (
        orlando_history
        if park_slider.value == "All parks" or orlando_history.empty
        else orlando_history.loc[
            orlando_history["park"] == park_slider.value
        ]
    )

    mo.vstack([
        mo.md(f"### {park_slider.value}"),
        mo.ui.table(history_view, pagination=True, page_size=20),
        mo.ui.table(pd.DataFrame(history_errors))
        if history_errors else mo.md("")
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # EDA
    """)
    return


@app.cell
def _(mo, orlando_history):
    park_summary = orlando_history.groupby("park").agg(
        Records=("date", "size"),
        Attractions=("attraction_id", "nunique"),
        Days=("date", "nunique"),
        Start_Date=("date", "min"),
        End_Date=("date", "max")
    ).reset_index()

    mo.ui.table(park_summary)
    return


@app.cell
def _(mo, orlando_history):
    missing_by_park = (
        orlando_history.isna()
        .groupby(orlando_history["park"])
        .mean()
        .mul(100)
        .drop(columns="park")
        .round(2)
    )

    mo.ui.table(missing_by_park.reset_index())
    return


@app.cell
def _(orlando_history):
    parks_to_drop = [
        "Disney's Blizzard Beach Water Park",
        "Disney's Typhoon Lagoon Water Park",
        "EPCOT"
    ]

    orlando_history_ = orlando_history[~orlando_history["park"].isin(parks_to_drop)].reset_index(drop=True)
    orlando_history_
    return (orlando_history_,)


@app.cell
def _(mo, orlando_history_):
    missing_by_park_ = (
        orlando_history_.isna()
        .groupby(orlando_history_["park"])
        .mean()
        .mul(100)
        .drop(columns="park")
        .round(2)
    )

    mo.ui.table(missing_by_park_.reset_index())
    return


@app.cell
def _(comparison_df):
    comparison_df.columns.tolist()
    return


@app.cell
def _(orlando_history_):
    comparison_df = orlando_history_.copy()

    comparison_df["brand"] = comparison_df["park"].apply(
        lambda x: "Universal" if x.startswith("Universal") else "Disney"
    )
    return (comparison_df,)


@app.cell
def _(comparison_df, mo):
    brand_summary = comparison_df.groupby("brand").agg(
        Parks=("park", "nunique"),
        Attractions=("attraction_id", "nunique"),
        Mean_Wait=("inParkHours.standby.mean", "mean"),
        Median_Wait=("inParkHours.standby.p50", "median"),
        Mean_P90=("inParkHours.standby.p90", "mean"),
        Wait_Variability=("inParkHours.standby.mean", "std"),
        Scheduled_Minutes=("inParkHours.scheduledMinutes", "sum"),
        Operating_Minutes=("inParkHours.operatingMinutes", "sum"),
        Down_Minutes=("inParkHours.downMinutes", "sum"),
        Unknown_Minutes=("inParkHours.unknownMinutes", "sum")
    )

    brand_summary["Operating_Pct"] = (
        brand_summary["Operating_Minutes"] /
        brand_summary["Scheduled_Minutes"] * 100
    )

    brand_summary["Downtime_Pct"] = (
        brand_summary["Down_Minutes"] /
        brand_summary["Scheduled_Minutes"] * 100
    )

    mo.ui.table(brand_summary.round(2).reset_index())
    return


@app.cell
def _(comparison_df, plt, sns):
    fig_brand, ax_brand = plt.subplots(figsize=(10, 5))

    sns.boxplot(
        data=comparison_df,
        x="standby.mean",
        y="brand",
        ax=ax_brand
    )

    ax_brand.set_title("Disney vs. Universal: Daily Mean Wait Times")
    ax_brand.set_xlabel("Wait Time (Minutes)")

    fig_brand
    return


@app.cell
def _(comparison_df, plt, sns):
    daily_brand = (
        comparison_df
        .groupby(["brand", "park", "date"])["standby.mean"]
        .mean()
        .reset_index()
        .groupby(["brand", "date"])["standby.mean"]
        .mean()
        .reset_index()
    )

    fig_daily, ax_daily = plt.subplots(figsize=(14, 5))

    sns.lineplot(
        data=daily_brand,
        x="date",
        y="standby.mean",
        hue="brand",
        ax=ax_daily
    )

    ax_daily.tick_params(axis="x", rotation=45)
    ax_daily.set_ylabel("Average Wait Time (Minutes)")

    fig_daily
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
