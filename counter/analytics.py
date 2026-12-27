"""Business metrics computed from raw events. Pure functions, no UI.

All functions take a DataFrame of entry events with a datetime column "ts".
"""
from datetime import timedelta

import pandas as pd

from counter import config

HOURS = range(24)
STORE_HOURS = range(config.OPEN_HOUR, config.CLOSE_HOUR)
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def hour_label(hour):
    """24-hour clock label: 9 -> '9:00', 24 -> '0:00'."""
    return f"{hour % 24}:00"


def hour_range(hour):
    return f"{hour_label(hour)}-{hour_label(hour + 1)}"


def visible_hours(events):
    """Opening hours, widened to include any hour that has visits.

    Visits outside opening hours (e.g. staff, late customers, testing)
    stay visible instead of silently disappearing from the charts.
    """
    if events.empty:
        return STORE_HOURS
    hours = events["ts"].dt.hour
    return range(min(config.OPEN_HOUR, hours.min()), max(config.CLOSE_HOUR, hours.max() + 1))


def on_day(events, day):
    return events[events["ts"].dt.date == day]


def hourly_counts(events, day):
    """Customers per hour (0-23) on one day; missing hours are 0."""
    day_events = on_day(events, day)
    counts = day_events.groupby(day_events["ts"].dt.hour).size()
    return counts.reindex(HOURS, fill_value=0)


def average_hourly(events, day, days=7):
    """Average customers per hour over the `days` days before `day`.

    Only days that have any data are averaged, so a new installation
    is not dragged down by empty days.
    """
    start = day - timedelta(days=days)
    past = events[(events["ts"].dt.date >= start)
                  & (events["ts"].dt.date < day)]
    if past.empty:
        return pd.Series(0.0, index=HOURS)
    per_day_hour = past.groupby(
        [past["ts"].dt.date, past["ts"].dt.hour]).size()
    n_days = past["ts"].dt.date.nunique()
    return (per_day_hour.groupby(level=1).sum() / n_days).reindex(HOURS, fill_value=0.0)


def daily_counts(events):
    """Customers per calendar day, including days with zero visits."""
    if events.empty:
        return pd.Series(dtype=int)
    counts = events.groupby(events["ts"].dt.date).size()
    full_range = pd.date_range(min(counts.index), max(counts.index)).date
    return counts.reindex(full_range, fill_value=0)


def heatmap_matrix(events):
    """Average customers per (weekday, hour). Rows Mon..Sun, columns 0..23."""
    matrix = pd.DataFrame(0.0, index=WEEKDAYS, columns=list(HOURS))
    if events.empty:
        return matrix
    ts = events["ts"]
    totals = events.groupby([ts.dt.day_of_week, ts.dt.hour]).size()
    # how many times each weekday occurs in the data, to turn totals into averages
    days = pd.Series(ts.dt.normalize().unique())
    occurrences = days.dt.day_of_week.value_counts()
    for (weekday, hour), total in totals.items():
        matrix.iloc[weekday, hour] = total / occurrences[weekday]
    return matrix


def percent_change(current, previous):
    """Percent change, or None when there is nothing to compare against."""
    if not previous:
        return None
    return (current - previous) / previous * 100


def insights(events):
    """Short plain-language findings for the business owner."""
    daily = daily_counts(events)
    if len(daily) < 2:
        return []

    found = []
    by_weekday = pd.Series(daily.values, index=[
                           d.weekday() for d in daily.index])
    weekday_avg = by_weekday.groupby(level=0).mean()
    busiest = weekday_avg.idxmax()
    found.append(f"Busiest day of the week is <b>{WEEKDAYS[busiest]}</b> "
                 f"with {weekday_avg[busiest]:.0f} customers on average.")

    hourly_total = events.groupby(events["ts"].dt.hour).size()
    peak = hourly_total.idxmax()
    share = hourly_total[peak] / hourly_total.sum() * 100
    found.append(f"<b>{hour_range(peak)}</b> is the peak hour, "
                 f"bringing {share:.0f}% of all customers.")

    weekend = weekday_avg[weekday_avg.index >= 5]
    weekdays = weekday_avg[weekday_avg.index < 5]
    if not weekend.empty and not weekdays.empty:
        change = percent_change(weekend.mean(), weekdays.mean())
        if change is not None:  # None: no visits on weekdays to compare with
            word = "busier" if change >= 0 else "quieter"
            found.append(
                f"Weekends are <b>{abs(change):.0f}% {word}</b> than weekdays.")
    return found
