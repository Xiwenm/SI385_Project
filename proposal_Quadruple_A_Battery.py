import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # SI385 Project Proposal
    ## Group Name: Quadruple A Battery
    Group Members: Faye Guan, Jessica Moon, Sean Park, Xiwen Mark
    """)
    return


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

    return ZoneInfo, datetime, mo, pd, requests, timedelta


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Question

    To what extent do time of day, day of week, and individual rides predict posted standby wait times at Walt Disney World and Universal Orlando between June and September 2026?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Dataset

    We will use the Chart the Magic open wait-time dataset (chartthemagic.com/open-data, CC BY 4.0). The data comes from ThemeParks.wiki and records posted wait times for major rides at Walt Disney World and Universal Orlando every 10 minutes.

    We will use four months of data from June to September 2026, including two types of files. The daily file includes information such as park, ride, average wait time, peak posted wait time, and number of readings for each day. We will use this to compare wait times across days of the week and different attractions. The hourly file shows average wait times for each ride by hour, averaged over each month. We will use this to look at how wait times change throughout the day.

    We can connect the two files using the ride ID. However, since the hourly data is averaged by month, we cannot directly compare time of day and day of week together. Instead, we will analyze them separately.
    """)
    return


@app.cell
def _():
    # API key: tpw_oj4-wWLf_9Zm9YGX3LYNdeA33Mt1bsP8C3d6XUtmM
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Data 1
    """)
    return


@app.cell
def _(mo, requests):
    api_url = "https://api.themeparks.wiki/v1"

    orlando_resorts = {
        "universalresort_orlando",
        "waltdisneyworldresort",
        "seaworldorlandoresort",
        "legolandorlandoresort",
        "peppapigthemeparkfloridadestination",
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
    history_key = (history_key_input.value or "").strip()
    mo.stop(not history_key, mo.md("Enter your API key and click **Load 30 days**."))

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
            _entities = _payload["entities"]
        except requests.HTTPError as _error:
            history_errors.append({
                "park": _park_name,
                "error": f"HTTP {_error.response.status_code}",
            })
            continue
        except (requests.RequestException, ValueError, KeyError) as _error:
            history_errors.append({
                "park": _park_name,
                "error": type(_error).__name__,
            })
            continue

        for _entity in _entities:
            if _entity["entityType"] != "ATTRACTION":
                continue
            for _day in _entity["days"]:
                history_rows.append({
                    **_day,
                    "resort": _resort,
                    "park": _park_name,
                    "park_id": _park_id,
                    "attraction": _entity["name"],
                    "attraction_id": _entity["id"],
                })

    orlando_history = (
        pd.json_normalize(history_rows)
        if history_rows
        else pd.DataFrame(columns=["date", "park", "park_id", "attraction"])
    )
    return history_end, history_errors, history_start, orlando_history


@app.cell
def _(mo, orlando_parks):
    park_slider = mo.ui.slider(
        start=0,
        stop=len(orlando_parks),
        step=1,
        value=0,
        label="Park (0 = all parks)",
        show_value=True,
    )
    park_slider
    return (park_slider,)


@app.cell
def _(
    history_end,
    history_errors,
    history_start,
    mo,
    orlando_history,
    orlando_parks,
    park_slider,
):
    if park_slider.value == 0:
        selected_park = "All parks"
        history_view = orlando_history
    else:
        _, selected_park, _selected_id = orlando_parks[park_slider.value - 1]
        history_view = orlando_history.loc[
            orlando_history["park_id"].eq(_selected_id)
        ]

    _front = [
        "date",
        "park",
        "attraction",
        "standby.median",
        "standby.mean",
        "standby.p90",
        "operatingMinutes",
    ]
    _columns = [col for col in _front if col in history_view.columns]
    _columns += [col for col in history_view.columns if col not in _columns]

    _outputs = [
        mo.md(f"### {selected_park}"),
        mo.md(
            f"{history_start} to {history_end} · "
            f"{len(history_view):,} attraction-day records"
        ),
    ]

    if history_errors:
        _outputs.append(mo.md("**Parks with loading errors**"))
        _outputs.append(mo.ui.table(history_errors))

    if history_view.empty:
        _outputs.append(mo.md("No attraction history was returned for this selection."))
    else:
        _outputs.append(
            mo.ui.table(
                history_view[_columns].sort_values(
                    ["date", "park", "attraction"],
                    ascending=[False, True, True],
                ),
                pagination=True,
            )
        )

    mo.vstack(_outputs)
    return


@app.cell
def _():
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Motivation

    Theme park visitors often spend a significant amount of time waiting in lines at Walt Disney World and Universal Orlando, which can make it difficult to plan the day efficiently. Understanding how wait times vary by time of day, day of week, and attraction could help visitors decide when to visit the park, when to go on certain rides, and reduce unnecessary waiting. These findings could also help theme park operators better understand demand patterns and improve crowd management.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Division of Labour

    * **Jessica:** Analyze how wait times change throughout the day and identify which hours have the longest wait times.
    * **Faye:** Analyze how wait times differ across days of the week and compare weekdays and weekends.
    * **Sean:** Compare wait times across individual rides and identify which rides tend to have longer wait times.
    * **Xiwen:** Develop and evaluate regression models predicting posted standby wait times: one using day of week and attraction (daily file), and one using time of day and attraction (hourly file), and compare how much each factor explains.

    All team members will contribute to data cleaning, interpreting the results, and reviewing the final notebook.
    """)
    return


if __name__ == "__main__":
    app.run()
