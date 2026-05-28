"""
Conditional probability of consecutive La Nina years from the NOAA ONI record.

Computes P(La Nina in year Y+1 | La Nina in year Y) using NOAA CPC's Oceanic
Nino Index (ONI), 1950-present.

Data source
-----------
Primary:  https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt
Episodes: https://origin.cpc.ncep.noaa.gov/products/analysis_monitoring/ensostuff/ONI_v5.php

Year-classification convention
------------------------------
Year Y is labeled "La Nina" when the DJF season centered on January Y
(i.e. Dec[Y-1]-Jan[Y]-Feb[Y]) is part of a >=5 consecutive overlapping-season
run where ONI <= -0.5 C. Symmetric definition for El Nino with ONI >= +0.5 C.
This matches NOAA's cold/warm episode rule used on the ONI v5 page.

The script attempts to fetch the live ONI table; if outbound network is blocked,
it falls back to the embedded NOAA classification and DJF values.
"""

from __future__ import annotations

import urllib.error
import urllib.request

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

ONI_URL = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"

# Overlapping 3-month seasons in chronological order within a calendar year.
# DJF[Y] is centered on Jan Y and its December comes from year Y-1.
SEASONS = ["DJF", "JFM", "FMA", "MAM", "AMJ", "MJJ",
           "JJA", "JAS", "ASO", "SON", "OND", "NDJ"]
SEASON_ORDER = {s: i for i, s in enumerate(SEASONS)}

LA_NINA_THRESHOLD = -0.5
EL_NINO_THRESHOLD = 0.5
MIN_RUN = 5

# DJF ONI anomaly (deg C), one per year. Mirrors NOAA CPC ONI v5
# (1991-2020 base period). Used only when the live fetch is unavailable.
EMBEDDED_DJF_ANOM = {
    1950: -1.5, 1951: -0.8, 1952:  0.4, 1953:  0.2, 1954:  0.6,
    1955: -0.7, 1956: -1.0, 1957: -0.5, 1958:  1.7, 1959:  0.6,
    1960: -0.1, 1961: -0.1, 1962: -0.4, 1963: -0.4, 1964:  1.0,
    1965: -0.8, 1966:  1.5, 1967: -0.4, 1968: -0.7, 1969:  1.0,
    1970:  0.5, 1971: -1.3, 1972: -0.7, 1973:  1.7, 1974: -1.9,
    1975: -0.7, 1976: -1.6, 1977:  0.7, 1978:  0.6, 1979: -0.1,
    1980:  0.5, 1981: -0.4, 1982: -0.1, 1983:  2.1, 1984: -0.4,
    1985: -0.9, 1986: -0.4, 1987:  1.2, 1988:  0.8, 1989: -1.7,
    1990:  0.1, 1991:  0.4, 1992:  1.7, 1993:  0.3, 1994:  0.1,
    1995:  1.0, 1996: -0.8, 1997: -0.4, 1998:  2.2, 1999: -1.5,
    2000: -1.7, 2001: -0.7, 2002: -0.1, 2003:  0.9, 2004:  0.4,
    2005:  0.7, 2006: -0.7, 2007:  0.7, 2008: -1.6, 2009: -0.8,
    2010:  1.5, 2011: -1.5, 2012: -0.8, 2013: -0.4, 2014: -0.4,
    2015:  0.6, 2016:  2.5, 2017: -0.3, 2018: -0.9, 2019:  0.8,
    2020:  0.5, 2021: -1.0, 2022: -1.0, 2023: -0.7, 2024:  1.8,
}

# Years whose DJF season is part of a NOAA-recognized >=5-consecutive-cold-
# season La Nina event (per NOAA CPC ONI v5 cold/warm episode list).
EMBEDDED_LA_NINA_YEARS = frozenset({
    1950, 1951, 1955, 1956, 1965, 1971, 1972, 1974, 1975, 1976,
    1985, 1989, 1996, 1999, 2000, 2001, 2006, 2008, 2009, 2011,
    2012, 2018, 2021, 2022, 2023,
})

EMBEDDED_EL_NINO_YEARS = frozenset({
    1958, 1959, 1964, 1966, 1969, 1973, 1977, 1978, 1983, 1987,
    1988, 1992, 1995, 1998, 2003, 2005, 2007, 2010, 2016, 2019,
    2020, 2024,
})


def fetch_oni(timeout: float = 10.0) -> list[tuple[str, int, float]] | None:
    """Fetch the live ONI table. Returns rows (season, year, anom) or None."""
    try:
        with urllib.request.urlopen(ONI_URL, timeout=timeout) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError, OSError):
        return None

    rows: list[tuple[str, int, float]] = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 4:
            continue
        season, yr, _total, anom = parts
        if season not in SEASON_ORDER:
            continue
        try:
            rows.append((season, int(yr), float(anom)))
        except ValueError:
            continue
    return rows or None


def _mark_runs(flags: list[bool], min_run: int) -> list[bool]:
    """Return a parallel list flagging members of runs with length >= min_run."""
    out = [False] * len(flags)
    i = 0
    while i < len(flags):
        if flags[i]:
            j = i
            while j < len(flags) and flags[j]:
                j += 1
            if j - i >= min_run:
                for k in range(i, j):
                    out[k] = True
            i = j
        else:
            i += 1
    return out


def classify_years(
    rows: list[tuple[str, int, float]],
) -> tuple[dict[int, str], dict[int, float]]:
    """Apply NOAA's >=5-consecutive-season rule to raw ONI rows.

    Returns (labels, djf) where labels[year] in {"la_nina","el_nino","neutral"}
    based on whether DJF[year] sits inside a qualifying cold/warm run.
    """
    ordered = sorted(rows, key=lambda r: (r[1], SEASON_ORDER[r[0]]))
    anoms = [r[2] for r in ordered]

    cold_in_event = _mark_runs([a <= LA_NINA_THRESHOLD for a in anoms], MIN_RUN)
    warm_in_event = _mark_runs([a >= EL_NINO_THRESHOLD for a in anoms], MIN_RUN)

    labels: dict[int, str] = {}
    djf: dict[int, float] = {}
    for idx, (season, year, anom) in enumerate(ordered):
        if season != "DJF":
            continue
        djf[year] = anom
        if cold_in_event[idx]:
            labels[year] = "la_nina"
        elif warm_in_event[idx]:
            labels[year] = "el_nino"
        else:
            labels[year] = "neutral"
    return labels, djf


def labels_from_embedded() -> tuple[dict[int, str], dict[int, float]]:
    labels: dict[int, str] = {}
    for year in EMBEDDED_DJF_ANOM:
        if year in EMBEDDED_LA_NINA_YEARS:
            labels[year] = "la_nina"
        elif year in EMBEDDED_EL_NINO_YEARS:
            labels[year] = "el_nino"
        else:
            labels[year] = "neutral"
    return labels, dict(EMBEDDED_DJF_ANOM)


def conditional_probability(labels: dict[int, str]) -> dict:
    years = sorted(labels)
    last_year = years[-1]
    la_nina_years = [y for y in years if labels[y] == "la_nina"]

    pairs: list[tuple[int, int]] = []
    denom = 0
    for y in la_nina_years:
        if y + 1 > last_year:
            continue
        denom += 1
        if labels.get(y + 1) == "la_nina":
            pairs.append((y, y + 1))

    total = len(years)
    n_la_nina = len(la_nina_years)
    return {
        "numerator": len(pairs),
        "denominator": denom,
        "probability": (len(pairs) / denom) if denom else float("nan"),
        "pairs": pairs,
        "la_nina_years": la_nina_years,
        "baseline_count": n_la_nina,
        "baseline_total": total,
        "baseline_prob": n_la_nina / total,
        "first_year": years[0],
        "last_year": last_year,
    }


def _consecutive_runs(years: list[int]) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    if not years:
        return runs
    start = prev = years[0]
    for y in years[1:]:
        if y == prev + 1:
            prev = y
        else:
            runs.append((start, prev))
            start = prev = y
    runs.append((start, prev))
    return runs


def plot(
    labels: dict[int, str],
    djf: dict[int, float],
    stats: dict,
    out_path: str,
) -> None:
    years = sorted(djf)
    vals = [djf[y] for y in years]
    color_map = {
        "la_nina": "#1f77b4",
        "el_nino": "#d62728",
        "neutral": "#bbbbbb",
    }
    colors = [color_map[labels[y]] for y in years]

    fig, ax = plt.subplots(figsize=(13, 5.8))
    ax.bar(years, vals, color=colors, edgecolor="black", linewidth=0.3, width=0.85)
    ax.axhline(EL_NINO_THRESHOLD, color="#d62728", ls="--", lw=0.8, alpha=0.7)
    ax.axhline(LA_NINA_THRESHOLD, color="#1f77b4", ls="--", lw=0.8, alpha=0.7)
    ax.axhline(0.0, color="black", lw=0.5)

    p = stats["probability"]
    k, n = stats["numerator"], stats["denominator"]
    base = stats["baseline_prob"]
    yr0, yr1 = stats["first_year"], stats["last_year"]

    ax.set_title(
        f"Probability of consecutive La Nina years, NOAA ONI {yr0}-{yr1}\n"
        f"P(La Nina$_{{Y+1}}$ | La Nina$_Y$) = {p:.2f}  ({k}/{n} pairs)   "
        f"baseline P(La Nina) = {base:.2f}"
    )
    ax.set_xlabel("Year (DJF centered on January)")
    ax.set_ylabel("ONI anomaly, DJF (deg C)")

    y_min = min(vals)
    y_bracket = y_min - 0.55
    for (a, b) in _consecutive_runs(sorted(stats["la_nina_years"])):
        if a == b:
            continue
        ax.annotate(
            "",
            xy=(a - 0.4, y_bracket),
            xytext=(b + 0.4, y_bracket),
            arrowprops=dict(arrowstyle="-", color="#1f77b4", lw=2.6),
        )
        ax.text(
            (a + b) / 2.0,
            y_bracket - 0.18,
            f"{a}-{b}",
            ha="center",
            va="top",
            color="#1f77b4",
            fontsize=8,
        )

    ax.set_ylim(y_min - 1.3, max(vals) + 0.5)
    ax.set_xlim(years[0] - 0.7, years[-1] + 0.7)

    handles = [
        mpatches.Patch(color=color_map["la_nina"], label="La Nina year"),
        mpatches.Patch(color=color_map["el_nino"], label="El Nino year"),
        mpatches.Patch(color=color_map["neutral"], label="Neutral year"),
    ]
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    rows = fetch_oni()
    if rows is not None:
        print(f"fetched ONI from {ONI_URL} ({len(rows)} rows)")
        labels, djf = classify_years(rows)
    else:
        print("live fetch unavailable; using embedded NOAA ONI v5 classification")
        labels, djf = labels_from_embedded()

    print()
    print(f"{'year':>6} {'DJF ANOM':>10}  class")
    print("-" * 30)
    for year in sorted(labels):
        marker = {"la_nina": "L", "el_nino": "E", "neutral": "."}[labels[year]]
        print(f"{year:>6} {djf.get(year, float('nan')):>10.2f}  {marker}")

    stats = conditional_probability(labels)
    print()
    print(f"sample window: {stats['first_year']}-{stats['last_year']}  "
          f"({stats['baseline_total']} years)")
    print(f"La Nina years (n={stats['baseline_count']}): "
          f"baseline P(La Nina) = {stats['baseline_prob']:.3f}")
    print()
    print(f"consecutive La Nina (Y, Y+1) pairs ({stats['numerator']}):")
    for (a, b) in stats["pairs"]:
        print(f"  {a} -> {b}")
    print()
    p = stats["probability"]
    k, n = stats["numerator"], stats["denominator"]
    print(f"P(La Nina next year | La Nina this year) = {p:.3f}  ({k}/{n} pairs)")
    lift = p / stats["baseline_prob"] if stats["baseline_prob"] else float("nan")
    print(f"lift over baseline: {lift:.2f}x")

    out_path = "enso_consecutive_la_nina.png"
    plot(labels, djf, stats, out_path)
    print(f"chart written to {out_path}")


if __name__ == "__main__":
    main()
