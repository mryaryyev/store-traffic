from datetime import date

import pandas as pd

from counter import analytics


def events(*timestamps):
    return pd.DataFrame({"ts": pd.to_datetime(list(timestamps))})


def test_hourly_counts_fills_all_24_hours():
    df = events("2026-10-26 09:10", "2026-10-26 09:50",
                "2026-10-26 18:00", "2026-10-25 09:00")
    hourly = analytics.hourly_counts(df, date(2026, 10, 26))
    assert list(hourly.index) == list(range(24))
    assert hourly[9] == 2 and hourly[18] == 1 and hourly.sum() == 3


def test_average_hourly_uses_only_previous_days_with_data():
    df = events("2026-10-24 12:00", "2026-10-24 12:30",
                "2026-10-25 12:00", "2026-10-26 12:00")
    avg = analytics.average_hourly(df, date(2026, 10, 26))
    assert avg[12] == 1.5  # (2 + 1) / 2 days, the selected day itself excluded


def test_daily_counts_includes_empty_days():
    df = events("2026-10-24 12:00", "2026-10-26 12:00", "2026-10-26 13:00")
    daily = analytics.daily_counts(df)
    assert list(daily.values) == [1, 0, 2]


def test_heatmap_averages_per_weekday():
    # two Mondays: 2 visits at 10:00, then 0 visits at 10:00 but 1 at 11:00
    df = events("2026-10-19 10:00", "2026-10-19 10:30", "2026-10-26 11:00")
    matrix = analytics.heatmap_matrix(df)
    assert matrix.loc["Mon", 10] == 1.0
    assert matrix.loc["Mon", 11] == 0.5


def test_percent_change():
    assert analytics.percent_change(120, 100) == 20
    assert analytics.percent_change(5, 0) is None


def test_insights_find_busiest_day_and_peak_hour():
    df = events("2026-10-24 18:00", "2026-10-24 18:10", "2026-10-24 18:20",  # Saturday
                "2026-10-26 12:00")                                          # Monday
    text = " ".join(analytics.insights(df))
    assert "Sat" in text
    assert "18:00-19:00" in text


def test_insights_with_weekend_visits_only():
    # Saturday and the next Saturday: weekdays in between have zero visits
    found = analytics.insights(events("2026-10-24T12:00", "2026-10-31T12:00"))
    assert len(found) == 2
    assert not any("Weekends" in text for text in found)


def test_hour_label_uses_24_hour_clock():
    labels = [analytics.hour_label(h) for h in (9, 13, 21, 22, 24)]
    assert labels == ["9:00", "13:00", "21:00", "22:00", "0:00"]
    assert analytics.hour_range(21) == "21:00-22:00"


def test_visible_hours_widen_for_visits_outside_opening_hours():
    assert analytics.visible_hours(events()) == range(9, 21)
    assert analytics.visible_hours(events("2026-10-26 12:00")) == range(9, 21)
    assert analytics.visible_hours(
        events("2026-10-26 22:40", "2026-10-26 07:10")) == range(7, 23)
