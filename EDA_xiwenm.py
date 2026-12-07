import marimo

__generated_with = "0.24.0"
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
    return


@app.cell
def _(mo):
    mo.md(r"""
    # EDA
    """)
    return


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
    return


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
    return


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
    return


@app.cell
def _(park_csv_dropped):
    park_csv_dropped.columns.tolist()
    return


@app.cell
def _(park_csv_dropped):
    drop_now = ['firstOperatingAt', 'lastClosedAt', "showCount"]
    park_csv_cleaned = park_csv_dropped.drop(columns=drop_now)
    return


@app.cell
def _(park_csv, pd):
    _park_dates = pd.to_datetime(
        park_csv["date"].astype("string").str.strip().str[:10],
        format="%Y-%m-%d",
        errors="coerce",
    )

    park_csv_with_dates = park_csv.assign(
        day_of_week=_park_dates.dt.day_name(),
        is_thanksgiving=(
            _park_dates.dt.month.eq(11)
            & _park_dates.dt.dayofweek.eq(3)
            & _park_dates.dt.day.between(22, 28)
        ).astype("boolean").mask(_park_dates.isna()),
    )
    park_csv_with_dates
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Time Series
    Measure how often and how long each ride breaks down, test whether days with more downtime have longer posted waits at that ride and at other rides in the same park, and fit a regression of daily posted wait on downtime, day of week and park to see whether the downtime effect holds after controlling for them.
    """)
    return


if __name__ == "__main__":
    app.run()
