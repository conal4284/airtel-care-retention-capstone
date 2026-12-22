from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from charts import chart_city_bar, chart_corr_heatmap, chart_resolution_hist  # noqa: E402
from part_c_stats import load_closed_tickets  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TICKETS_CSV = ROOT / "data" / "clean" / "tickets.csv"
FEATURES_CSV = ROOT / "outputs" / "subscriber_features.csv"


@pytest.fixture(scope="module")
def closed_tickets():
    return load_closed_tickets(TICKETS_CSV)


@pytest.fixture(scope="module")
def features():
    return pd.read_csv(FEATURES_CSV)


def test_city_bar_title_has_a_digit(closed_tickets):
    fig = chart_city_bar(closed_tickets)
    try:
        assert isinstance(fig, Figure)
        title = fig.axes[0].get_title()
        assert any(ch.isdigit() for ch in title)
        assert "slowest metro city" in title.lower()
    finally:
        plt.close(fig)


def test_resolution_hist_title_has_a_digit(closed_tickets):
    fig = chart_resolution_hist(closed_tickets)
    try:
        assert isinstance(fig, Figure)
        title = fig.axes[0].get_title()
        assert any(ch.isdigit() for ch in title)
        expected_shape = "right-skewed" if closed_tickets["resolution_hours"].skew() > 0 else "left-skewed"
        assert expected_shape in title.lower()
    finally:
        plt.close(fig)


def test_corr_heatmap_title_has_a_digit(features):
    fig = chart_corr_heatmap(features)
    try:
        assert isinstance(fig, Figure)
        title = fig.axes[0].get_title()
        assert any(ch.isdigit() for ch in title)
        assert "strongest correlation with churned" in title.lower()
    finally:
        plt.close(fig)


def test_city_bar_y_axis_starts_at_zero(closed_tickets):
    fig = chart_city_bar(closed_tickets)
    try:
        assert fig.axes[0].get_ylim()[0] == 0
    finally:
        plt.close(fig)


def test_city_bar_has_no_legend(closed_tickets):
    fig = chart_city_bar(closed_tickets)
    try:
        assert fig.axes[0].get_legend() is None
    finally:
        plt.close(fig)


def test_resolution_hist_has_more_than_5_bars(closed_tickets):
    fig = chart_resolution_hist(closed_tickets)
    try:
        assert len(fig.axes[0].patches) > 5
    finally:
        plt.close(fig)
