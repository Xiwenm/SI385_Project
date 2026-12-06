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

    return mo, pd, requests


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
    # API key: pqt_live_ZC6SNkheNOkJ321qyS949l5aqsEpqeIB3J0sk24Z0m2
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Data 1
    """)
    return


@app.cell
def _(pd, requests):
    api_key = "pqt_live_ZC6SNkheNOkJ321qyS949l5aqsEpqeIB3J0sk24Z0m2"

    base_url = "https://api.parkqueuetimes.com/v1"
    headers = {"x-api-key": api_key}

    response = requests.get(f"{base_url}/parks", headers=headers)
    response.raise_for_status()

    parks = pd.DataFrame(response.json()["data"])

    print(parks[["id", "name"]].to_string(index=False))
    return base_url, headers, parks


@app.cell
def _(parks):
    park_names = [
        "Magic Kingdom",
        "Epcot",
        "Hollywood Studios",
        "Animal Kingdom",
        "Universal Studios Florida",
        "Islands of Adventure",
        "Epic Universe"
    ]

    selected_parks = parks[
        parks["name"].str.contains(
            "|".join(park_names), case=False, na=False
        )
    ]

    print(selected_parks[["id", "name"]])
    return (selected_parks,)


@app.cell
def _(base_url, headers, mo, pd, requests, selected_parks):
    coverage_list = []

    for _, park in selected_parks.iterrows():
        r = requests.get(
            f"{base_url}/parks/{park['id']}/history/coverage",
            headers=headers,
            timeout=30
        )
        r.raise_for_status()
        result = r.json()

        coverage_list.append({
            "park": park["name"],
            "first_date": result["data"].get("firstDate"),
            "last_date": result["data"].get("lastDate"),
            "accessible_from": result["meta"]["access"].get("from")
        })

    coverage_table = pd.DataFrame(coverage_list)

    mo.ui.table(coverage_table)
    return


@app.cell
def _():
    start_date = "2026-12-02"
    end_date = "2026-12-03"
    return end_date, start_date


@app.cell
def _(base_url, end_date, headers, pd, requests, selected_parks, start_date):
    def load_wait_times(granularity):
        frames = []

        for _, park in selected_parks.iterrows():

            params = {
                "from": start_date,
                "to": (
                    pd.Timestamp(end_date) + pd.Timedelta(days=1)
                ).strftime("%Y-%m-%d"),
                "granularity": granularity,
                "groupBy": "ride"
            }

            while True:
                r = requests.get(
                    f"{base_url}/parks/{park['id']}/history",
                    headers=headers,
                    params=params,
                    timeout=60
                )

                if not r.ok:
                    raise RuntimeError(f"{r.status_code}: {r.text}")

                result = r.json()

                frame = pd.DataFrame(result["data"]["rows"])
                frame["park_id"] = park["id"]
                frame["park_name"] = park["name"]

                frames.append(frame)

                cursor = result["meta"].get("nextCursor")

                if not cursor:
                    break

                params["cursor"] = cursor

        return pd.concat(frames, ignore_index=True)

    return (load_wait_times,)


@app.cell
def _(load_wait_times):
    hourly_raw = load_wait_times("hour")
    daily_raw = load_wait_times("day")

    print("Hourly data:", hourly_raw.shape)
    print("Daily data:", daily_raw.shape)
    return daily_raw, hourly_raw


@app.cell
def _(daily_raw, hourly_raw, mo):
    mo.ui.tabs({
        "Hourly Data": mo.ui.table(hourly_raw, page_size=10),
        "Daily Data": mo.ui.table(daily_raw, page_size=10)
    })
    return


@app.cell
def _(daily_raw, hourly_raw, pd):
    def clean_wait_times(df):
        df = df.copy()

        df["date"] = pd.to_datetime(df["date"])
        df["weekday"] = df["date"].dt.day_name()
        df["month"] = df["date"].dt.month

        df = df.rename(columns={
            "rideId": "ride_id",
            "rideName": "ride_name",
            "avgWait": "wait_time",
            "peakWait": "peak_wait"
        })

        df = df[
            (df["openReadings"] > 0) &
            (df["waitReadings"] > 0) &
            (df["wait_time"].notna())
        ].copy()

        df["resort"] = df["park_id"].map(
            lambda x: "Universal Orlando"
            if x in [53, 54, 56]
            else "Walt Disney World"
        )

        return df

    hourly_wait = clean_wait_times(hourly_raw)
    daily_wait = clean_wait_times(daily_raw)
    return daily_wait, hourly_wait


@app.cell
def _(daily_wait, hourly_wait, mo, pd):
    data_overview = pd.DataFrame({
        "Dataset": ["Hourly", "Daily"],
        "Observations": [len(hourly_wait), len(daily_wait)],
        "Variables": [
            hourly_wait.shape[1],
            daily_wait.shape[1]
        ],
        "Parks": [
            hourly_wait["park_id"].nunique(),
            daily_wait["park_id"].nunique()
        ],
        "Rides": [
            hourly_wait["ride_id"].nunique(),
            daily_wait["ride_id"].nunique()
        ],
        "Days": [
            hourly_wait["date"].nunique(),
            daily_wait["date"].nunique()
        ]
    })

    mo.ui.table(data_overview)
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
