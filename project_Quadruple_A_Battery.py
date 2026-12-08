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
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.stattools import adfuller
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
    from statsmodels.stats.diagnostic import acorr_ljungbox

    return (mo,)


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
    ## 1. Question and Context

    **Research Question:** What temporal patterns exist in daily average posted standby wait times at Walt Disney World and Universal Orlando between November 7 and December 6, 2026, and to what extent are these patterns shared across resorts and predictable from historical observations?

    Understanding these patterns could help visitors identify periods with shorter wait times and make more informed decisions when planning their trips. Theme park operators could also benefit from understanding fluctuations in wait times when planning staffing and operations.

    Our original research question focused on how time of day, day of week, and individual attractions influence standby wait times. However, our available dataset contains daily attraction-level summaries covering only 30 days, limiting our ability to investigate hourly patterns and longer-term trends. We therefore narrowed our research question to examine short-term temporal patterns and the predictability of daily wait times at the resort level.
    """)
    return


if __name__ == "__main__":
    app.run()
