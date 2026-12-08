import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")


@app.cell
def _():
    from io import BytesIO

    import marimo as mo
    import plotly.express as px
    import plotly.graph_objects as go
    import pandas as pd

    return go, mo, pd, px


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
def _(park_csv_dropped, pd):
    _park_dates = pd.to_datetime(
        park_csv_dropped["date"].astype("string").str.strip().str[:10],
        format="%Y-%m-%d",
        errors="coerce",
    )

    park_csv_with_dates = park_csv_dropped.assign(
        day_of_week=_park_dates.dt.day_name(),
        is_thanksgiving=(
            _park_dates.dt.month.eq(11)
            & _park_dates.dt.dayofweek.eq(3)
            & _park_dates.dt.day.between(22, 28)
        ).astype("boolean").mask(_park_dates.isna()),
    )
    park_csv_with_dates
    return (park_csv_with_dates,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Time Series
    Measure how often and how long each ride breaks down, test whether days with more downtime have longer posted waits at that ride and at other rides in the same park, and fit a regression of daily posted wait on downtime, day of week and park to see whether the downtime effect holds after controlling for them.
    """)
    return


@app.cell
def _(park_csv_with_dates, pd):
    wait_columns = {
        "Median wait (p50)": "inParkHours.standby.p50",
        "Mean wait": "inParkHours.standby.mean",
        "Long wait (p90)": "inParkHours.standby.p90",
    }

    wait_data = park_csv_with_dates.assign(
        wait_date=pd.to_datetime(
            park_csv_with_dates["date"], errors="coerce"
        ).dt.normalize()
    ).dropna(subset=["wait_date", "resort", "park", "attraction_id"]).copy()

    for _column in wait_columns.values():
        _minutes = pd.to_numeric(wait_data[_column], errors="coerce")
        wait_data[_column] = _minutes.where(_minutes.ge(0))

    wait_data["park_label"] = wait_data["resort"] + " / " + wait_data["park"]
    wait_data["ride_label"] = (
        wait_data["park"] + " / "
        + wait_data["attraction"].fillna(wait_data["attraction_id"].astype(str))
    )
    return wait_columns, wait_data


@app.cell
def _(mo, wait_columns, wait_data):
    wait_view = mo.ui.dropdown(
        options=["Daily trend", "Daily spread", "Attraction heatmap"],
        value="Daily trend",
        label="View",
    )

    wait_metric = mo.ui.dropdown(
        options=list(wait_columns),
        value="Median wait (p50)",
        label="Wait metric",
    )

    wait_scope = mo.ui.dropdown(
        options={
            "All parks": (None, None),
            **{
                f"Resort — {name}": ("resort", name)
                for name in sorted(wait_data["resort"].unique())
            },
            **{
                f"Park — {name}": ("park_label", name)
                for name in sorted(wait_data["park_label"].unique())
            },
        },
        value="All parks",
        searchable=True,
        label="Park or resort",
    )

    wait_group = mo.ui.dropdown(
        options={"Park": "park_label", "Resort": "resort"},
        value="Park",
        label="Compare by (daily trend)",
    )

    mo.hstack([wait_view, wait_metric, wait_scope, wait_group], wrap=True)
    return wait_group, wait_metric, wait_scope, wait_view


@app.cell
def _(
    go,
    mo,
    pd,
    px,
    wait_columns,
    wait_data,
    wait_group,
    wait_metric,
    wait_scope,
    wait_view,
):
    _scope_column, _scope_value = wait_scope.value
    _wait_source = wait_columns[wait_metric.value]

    _wait_subset = wait_data
    if _scope_column is not None:
        _wait_subset = _wait_subset.loc[_wait_subset[_scope_column].eq(_scope_value)]

    mo.stop(
        not _wait_subset[_wait_source].notna().any(),
        mo.md("No usable wait times for this selection."),
    )

    _wait_dates = pd.date_range(
        _wait_subset["wait_date"].min(),
        _wait_subset["wait_date"].max(),
    )
    _wait_fig = go.Figure()

    if wait_view.value == "Daily trend":
        _daily_wait = (
            _wait_subset.groupby(["wait_date", wait_group.value])[_wait_source]
            .median()
            .unstack()
            .reindex(_wait_dates)
        )

        for _name in _daily_wait.columns:
            _wait_fig.add_scatter(
                x=_daily_wait.index,
                y=_daily_wait[_name],
                name=_name,
                mode="lines+markers",
            )

    elif wait_view.value == "Daily spread":
        _daily_spread = (
            _wait_subset.groupby("wait_date")[_wait_source]
            .quantile([0.25, 0.50, 0.75])
            .unstack()
            .reindex(_wait_dates)
        )

        _wait_fig.add_scatter(
            x=_daily_spread.index,
            y=_daily_spread[0.25],
            mode="lines",
            line=dict(width=0),
            hoverinfo="skip",
            showlegend=False,
        )
        _wait_fig.add_scatter(
            x=_daily_spread.index,
            y=_daily_spread[0.75],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(31, 119, 180, 0.20)",
            name="Middle 50% of attractions",
        )
        _wait_fig.add_scatter(
            x=_daily_spread.index,
            y=_daily_spread[0.50],
            mode="lines+markers",
            line=dict(color="#1f77b4"),
            name="Median across attractions",
        )

    else:
        _wait_heat = _wait_subset.pivot_table(
            index="ride_label",
            columns="wait_date",
            values=_wait_source,
            aggfunc="median",
        ).reindex(columns=_wait_dates)

        _top_rides = _wait_heat.median(axis=1).nlargest(20).index
        _wait_fig = px.imshow(
            _wait_heat.loc[_top_rides],
            aspect="auto",
            color_continuous_scale="Viridis",
            labels={"x": "Date", "y": "Attraction", "color": "Wait (min)"},
        )
        _wait_fig.update_coloraxes(
            colorbar=dict(orientation="h", x=0.5, xanchor="center", y=-0.20)
        )
        _wait_fig.update_layout(height=700)

    for _day in _wait_dates:
        if _day.month == 11 and _day.dayofweek == 3 and 22 <= _day.day <= 28:
            _wait_fig.add_vline(x=_day.to_pydatetime(), line_dash="dash", line_color="gray")
            _wait_fig.add_annotation(
                x=_day.to_pydatetime(), y=1, yref="paper",
                text="Thanksgiving", showarrow=False, yshift=10,
            )

    _wait_fig.update_layout(
        title=f"{wait_view.value} · {wait_metric.value}",
        xaxis_title="Date",
        yaxis_title="Attraction" if wait_view.value == "Attraction heatmap" else "Wait (min)",
        legend=dict(
            orientation="h", x=0.5, xanchor="center", y=-0.20, yanchor="top"
        ),
        margin=dict(b=140),
    )
    _wait_fig.update_traces(connectgaps=False, selector=dict(type="scatter"))

    mo.ui.plotly(_wait_fig)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
