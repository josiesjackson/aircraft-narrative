"""
airline_viz.py
==============
Everything the Quarto site needs in one place:

  1. CONFIG & THEME   - file paths, source line, colors, fonts (change colors HERE)
  2. DATA CLEANING    - clean_data() rebuilds every table from the three raw files
  3. FIGURES          - one function per graphic; each returns a figure
  4. show()           - displays a figure inside a Quarto page

Typical use in a .qmd chunk:

    from airline_viz import *
    frames = clean_data()
    show(fig_top_families(frames["route_equip"]))

Run `python airline_viz.py` from the project folder to rebuild the cleaned CSVs.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import matplotlib.pyplot as plt


# =============================================================================
# 1. CONFIG & THEME
# =============================================================================

# Raw files (paths are relative to the folder containing your .qmd files)
DATA_DIR = Path("data")
AIRPORTS_CSV = DATA_DIR / "airports.csv"
ROUTES_CSV = DATA_DIR / "routes.csv"
EQUIPMENT_CSV = DATA_DIR / "equipment_groups.csv"
AIRLINES_CSV = DATA_DIR / "airlines.csv"

# One source line, printed at the bottom of every graphic
SOURCE_NOTE = (
    "Source: OpenFlights airport and route data (openflights.org/data), "
    "last updated June 2014. Codeshare listings excluded. "
)

# ---- Colors & fonts: edit this block when you restyle the site --------------
COLORS = {
    "primary": "#173F5F",       # deep navy
    "blue": "#3282B8",          # medium blue
    "accent": "#F28E2B",        # warm orange
    "light_accent": "#F4B183",
    "dark": "#102A43",
    "text": "#263238",
    "muted": "#65727C",
    "land": "#EEF2F5",
    "country_line": "#C5CED6",
    "coast_line": "#9AA8B4",
}

# Order here = order of stacked bars / legend / dropdown
CATEGORY_ORDER = [
    "Narrowbody jet",
    "Widebody jet",
    "Regional jet",
    "Turboprop",
    "Light piston / small",
    "Legacy Soviet-era",
    "Helicopter",
]
CATEGORY_COLORS = {
    "Narrowbody jet": "#173F5F",
    "Widebody jet": "#F28E2B",
    "Regional jet": "#3282B8",
    "Turboprop": "#F4B183",
    "Light piston / small": "#7895AA",
    "Legacy Soviet-era": "#A8B8C5",
    "Helicopter": "#526D82",
}

# Used when many items need their own color (e.g. A380 airlines)
QUALITATIVE = [
    "#173F5F", "#F28E2B", "#3282B8", "#F4B183", "#526D82",
    "#D97706", "#7895AA", "#B85C00", "#A8B8C5", "#8A4B08",
]

HEATMAP_SCALE = [
    [0.0, "#F3F6F8"],
    [0.25, "#C9DCE9"],
    [0.55, "#6FA6C8"],
    [0.8, "#3282B8"],
    [1.0, "#173F5F"],
]
FONT_FAMILY = "Nunito Sans, Helvetica, Arial, sans-serif"  # Lux's font first

# Matplotlib look (applies to all static graphics)
plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": COLORS["muted"],
    "axes.labelcolor": COLORS["text"],
    "text.color": COLORS["text"],
})


# =============================================================================
# 2. DATA CLEANING
# =============================================================================

AIRPORT_COLUMNS = [
    "id", "name", "city", "country", "iata", "icao", "lat", "lon",
    "altitude", "tz_offset", "dst", "tz_name", "type", "source",
]
ROUTE_COLUMNS = [
    "airline", "airline_id", "src", "src_id",
    "dst", "dst_id", "codeshare", "stops", "equip",
]
COORD_COLUMNS = ["src_lat", "src_lon", "dst_lat", "dst_lon"]


def _read_airports(path):
    """Read airports.csv whether or not the file has a header row."""
    with open(path, encoding="utf-8") as f:
        first_field = f.readline().split(",")[0].strip().strip('"')
    has_header = not first_field.isdigit()  # real data rows start with a number
    airports = pd.read_csv(
        path,
        header=0 if has_header else None,
        names=AIRPORT_COLUMNS,
        na_values=["\\N"],
        keep_default_na=False,
    )
    airports["lat"] = pd.to_numeric(airports["lat"], errors="coerce")
    airports["lon"] = pd.to_numeric(airports["lon"], errors="coerce")
    return airports


def _attach_airports(routes, airports):
    """Add coordinates/names for both ends of each route; drop routes lacking them."""
    ap = airports[["iata", "name", "city", "country", "lat", "lon"]]
    geo = (
        routes
        .merge(ap.add_prefix("src_"), left_on="src", right_on="src_iata", how="left")
        .merge(ap.add_prefix("dst_"), left_on="dst", right_on="dst_iata", how="left")
    )
    return geo.dropna(subset=COORD_COLUMNS)



def _read_airlines(path):
    """Read an OpenFlights-style airlines.csv with or without column headers."""
    with open(path, encoding="utf-8-sig") as f:
        first_line = f.readline().strip()

    first_cell = first_line.split(",")[0].strip().strip('"')
    has_header = not first_cell.lstrip("-").isdigit()

    if has_header:
        airlines = pd.read_csv(path, na_values=["\\N"], keep_default_na=False)
        normalized = {
            str(col).strip().lower().replace("_", "").replace(" ", "").replace("-", ""): col
            for col in airlines.columns
        }

        def find_column(*candidates):
            for candidate in candidates:
                key = candidate.lower().replace("_", "").replace(" ", "").replace("-", "")
                if key in normalized:
                    return normalized[key]
            return None

        id_col = find_column("airlineid", "id")
        name_col = find_column("name", "airlinename")
        iata_col = find_column("iata", "iata_code", "iata code")

        if name_col is None:
            raise ValueError(
                "Could not find an airline name column in airlines.csv. "
                "Expected a column such as 'Name' or 'Airline Name'."
            )

        result = pd.DataFrame({
            "airline_name": airlines[name_col].astype(str).str.strip(),
        })
        result["airline_id"] = (
            pd.to_numeric(airlines[id_col], errors="coerce") if id_col else np.nan
        )
        result["airline_iata"] = (
            airlines[iata_col].astype(str).str.strip() if iata_col else ""
        )
    else:
        columns = [
            "airline_id", "airline_name", "alias", "airline_iata",
            "icao", "callsign", "country", "active"
        ]
        airlines = pd.read_csv(
            path, header=None, names=columns, na_values=["\\N"],
            keep_default_na=False
        )
        result = airlines[["airline_id", "airline_name", "airline_iata"]].copy()
        result["airline_id"] = pd.to_numeric(result["airline_id"], errors="coerce")

    result["airline_name"] = result["airline_name"].replace(
        {"": np.nan, "nan": np.nan, "None": np.nan}
    )
    result["airline_iata"] = result["airline_iata"].replace(
        {"": np.nan, "nan": np.nan, "None": np.nan}
    )
    result = result.dropna(subset=["airline_name"])
    return result.drop_duplicates(subset=["airline_id", "airline_iata"])


def _add_airline_names(routes, airlines):
    """Attach full airline names, preferring the numeric OpenFlights airline ID."""
    routes = routes.copy()
    routes["airline_id"] = pd.to_numeric(routes["airline_id"], errors="coerce")
    by_id = (
        airlines.dropna(subset=["airline_id"])
        .drop_duplicates("airline_id")
        .set_index("airline_id")["airline_name"]
    )
    by_iata = (
        airlines.dropna(subset=["airline_iata"])
        .drop_duplicates("airline_iata")
        .set_index("airline_iata")["airline_name"]
    )
    routes["airline_name"] = routes["airline_id"].map(by_id)
    routes["airline_name"] = routes["airline_name"].fillna(
        routes["airline"].map(by_iata)
    )
    routes["airline_name"] = routes["airline_name"].fillna(routes["airline"])
    routes["airline_label"] = routes["airline_name"] + " (" + routes["airline"] + ")"
    return routes


def _classify_manufacturer(family):
    """Classify aircraft families for the Airbus/Boeing comparison."""
    value = str(family).lower()
    if "airbus" in value or value.startswith((
        "a220", "a300", "a310", "a318", "a319", "a320", "a321",
        "a330", "a340", "a350", "a380"
    )):
        return "Airbus"
    if "boeing" in value or value.startswith((
        "707", "717", "727", "737", "747", "757", "767", "777", "787"
    )):
        return "Boeing"
    return "Other"


def clean_data():
    """
    Rebuild every analysis table from the three raw files.

    Returns a dict with:
      routes_geo   - every route with coordinates (includes codeshares)
      operated_geo - same, but codeshare listings removed
      route_equip  - operated_geo with one row per aircraft type per route,
                     plus aircraft family/category  <-- used by all figures
      counts       - the row counts to report in your appendix
    """
    airports = _read_airports(AIRPORTS_CSV)
    airlines = _read_airlines(AIRLINES_CSV)

    routes = pd.read_csv(ROUTES_CSV, na_values=["\\N"], keep_default_na=False)
    routes.columns = ROUTE_COLUMNS
    routes = _add_airline_names(routes, airlines)

    aircraft = pd.read_csv(EQUIPMENT_CSV)

    # Codeshare rows are flown by a different airline, so they would
    # double-count aircraft usage. Keep a "operated only" version.
    operated = routes[routes["codeshare"] != "Y"]

    routes_geo = _attach_airports(routes, airports)
    operated_geo = _attach_airports(operated, airports)

    # One row per aircraft type: a route listing "319 320" becomes two rows
    route_equip = operated_geo.copy()
    route_equip["equip_code"] = route_equip["equip"].str.split()
    route_equip = route_equip.explode("equip_code")
    route_equip = route_equip[
        route_equip["equip_code"].notna() & (route_equip["equip_code"] != "")
    ]

    # Add aircraft family and category
    route_equip = route_equip.merge(aircraft, on="equip_code", how="left")
    route_equip["manufacturer"] = route_equip["family"].apply(_classify_manufacturer)

    # Safety check: every aircraft code should have been grouped
    missing = route_equip["family"].isna().sum()
    assert missing == 0, f"{missing} rows have no aircraft family - update equipment_groups.csv"

    counts = {
        "original_routes": len(routes),
        "operated_routes": len(operated),
        "routes_with_coordinates": len(routes_geo),
        "operated_routes_with_coordinates": len(operated_geo),
        "route_equipment_rows": len(route_equip),
        "rows_flagged_check": int((route_equip["confidence"] == "check").sum()),
    }

    return {
        "routes_geo": routes_geo,
        "operated_geo": operated_geo,
        "route_equip": route_equip,
        "counts": counts,
    }


def save_clean_data(frames):
    """Write the cleaned tables to data/ so they ship with your source code."""
    for name in ["routes_geo", "operated_geo", "route_equip"]:
        frames[name].to_csv(DATA_DIR / f"{name}.csv", index=False)


def key_facts(frames):
    """Headline numbers for the narrative (computed, so they never go stale)."""
    og, re_ = frames["operated_geo"], frames["route_equip"]
    a380 = _a380(re_)
    return {
        "airlines": og["airline"].nunique(),
        "airports": len(set(og["src"]) | set(og["dst"])),
        "aircraft_families": re_["family"].nunique(),
        "aircraft_codes": re_["equip_code"].nunique(),
        "a380_listings": len(a380),
        "a380_airlines": a380["airline"].nunique(),
        "a380_airports": len(set(a380["src"]) | set(a380["dst"])),
    }


# =============================================================================
# 3. FIGURE HELPERS
# =============================================================================

def _style(fig, title, height, margin=None):
    """Shared Plotly look: title, font, size, margins, and the source line."""
    m = dict(l=20, r=20, t=90, b=60)
    if margin:
        m.update(margin)
    fig.update_layout(
        title=dict(text=title, x=0.01, xanchor="left", font=dict(size=20)),
        font=dict(family=FONT_FAMILY, size=13, color=COLORS["text"]),
        height=height,
        autosize=True,
        margin=m,
        paper_bgcolor="white",
        plot_bgcolor="white",
    )
    # Place the source line near the bottom edge of the whole figure
    plot_h = max(height - m["t"] - m["b"], 1)
    fig.add_annotation(
        text=SOURCE_NOTE,
        xref="paper", yref="paper",
        x=0, y=-(m["b"] - 8) / plot_h,
        xanchor="left", yanchor="bottom",
        showarrow=False,
        font=dict(size=11, color=COLORS["muted"]),
    )
    return fig


def _style_map(fig):
    fig.update_geos(
        projection_type="natural earth",
        showland=True, landcolor=COLORS["land"],
        showcountries=True, countrycolor=COLORS["country_line"],
        showcoastlines=True, coastlinecolor=COLORS["coast_line"],
    )


def _route_lines(df):
    """
    Flatten routes into the lon/lat lists Plotly needs to draw many separate
    lines in one trace: [src, dst, None, src, dst, None, ...]
    """
    n = len(df)
    lon = np.empty(n * 3, dtype=object)
    lat = np.empty(n * 3, dtype=object)
    lon[0::3], lon[1::3], lon[2::3] = df["src_lon"].to_numpy(), df["dst_lon"].to_numpy(), None
    lat[0::3], lat[1::3], lat[2::3] = df["src_lat"].to_numpy(), df["dst_lat"].to_numpy(), None
    return lon.tolist(), lat.tolist()


def _mpl_finish(fig, ax, title, xlabel, ylabel):
    """Shared Matplotlib finishing: title, axis labels, source line."""
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.text(0.01, 0.01, SOURCE_NOTE, fontsize=8, color=COLORS["muted"], ha="left")
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    return fig


# The OpenFlights data contains some codeshare listings that are NOT flagged as
# codeshares (e.g. JetBlue "operating" Dubai-New York on an A380 - that is an
# Emirates flight). For the A380 we can check against the airlines that actually
# flew it by mid-2014. 
A380_OPERATORS_2014 = {
    "SQ",  # Singapore Airlines
    "EK",  # Emirates
    "QF",  # Qantas
    "AF",  # Air France
    "LH",  # Lufthansa
    "KE",  # Korean Air
    "CZ",  # China Southern
    "MH",  # Malaysia Airlines
    "TG",  # Thai Airways
    "BA",  # British Airways
}


def _a380(route_equip):
    """A380 listings, limited to airlines that really operated the A380."""
    a380 = route_equip[route_equip["family"].str.contains("A380", case=False, na=False)]
    return a380[a380["airline"].isin(A380_OPERATORS_2014)]


# =============================================================================
# 4. THE GRAPHICS
#    STATIC (Matplotlib): fig_top_families, fig_airline_categories,
#                         fig_manufacturer_mix, fig_a380_airlines
#    INTERACTIVE (Plotly): fig_route_map, fig_family_network,
#                          fig_family_heatmap, fig_a380_map
# =============================================================================

# ---- Static 1: most common aircraft families --------------------------------
def fig_top_families(route_equip, n=12):
    counts = route_equip["family"].value_counts().head(n).sort_values()
    fig, ax = plt.subplots(figsize=(8, 6))
    bar_colors = [
        COLORS["accent"] if ("a320" in str(name).lower() or "737" in str(name).lower())
        else COLORS["primary"] for name in counts.index
    ]
    bars = ax.barh(counts.index, counts.values, color=bar_colors)
    ax.bar_label(bars, labels=[f"{v:,}" for v in counts.values], padding=3, fontsize=9)
    ax.set_xlim(0, counts.max() * 1.10)
    return _mpl_finish(
        fig, ax,
        "Most Common Aircraft Families in the 2014 Route Data",
        "Route-equipment listings (one per aircraft type per route)",
        "Aircraft family",
    )


# ---- Interactive 1: route map by aircraft category --------------------------
def fig_route_map(route_equip):
    title = "Global Airline Routes by Aircraft Category"
    map_data = route_equip[
        ["src", "dst", "src_lon", "src_lat", "dst_lon", "dst_lat", "category"]
    ].drop_duplicates()
    present = set(map_data["category"].dropna())
    cats = [c for c in CATEGORY_ORDER if c in present]

    fig = go.Figure()
    for c in cats:
        lon, lat = _route_lines(map_data[map_data["category"] == c])
        fig.add_trace(go.Scattergeo(
            lon=lon, lat=lat, mode="lines", name=c,
            line=dict(width=0.6, color=CATEGORY_COLORS[c]),
            opacity=0.55, hoverinfo="skip",
        ))

    buttons = [dict(label="All categories", method="update",
                    args=[{"visible": [True] * len(cats)}, {"title.text": title}])]
    buttons += [
        dict(label=c, method="update",
             args=[{"visible": [x == c for x in cats]},
                   {"title.text": f"Global Routes: {c}"}])
        for c in cats
    ]

    _style(fig, title, height=700, margin=dict(t=110, b=50))
    _style_map(fig)
    fig.update_layout(
        margin=dict(t=140, b=100),
        legend=dict(
            orientation="h",
            y=-0.12,
            x=0.5,
            xanchor="center",
            yanchor="top",
            font=dict(size=11)
        ),
        updatemenus=[dict(
            buttons=buttons,
            direction="down",
            x=0.01,
            y=1.08,
            xanchor="left",
            yanchor="top"
        )],
    )
    return fig


# ---- Static 2: aircraft categories at the biggest airlines ------------------
def fig_airline_categories(route_equip, n=10):
    airline_categories = (
        route_equip.groupby(["airline", "category"]).size().reset_index(name="listings")
    )
    top = (
        airline_categories.groupby("airline")["listings"].sum()
        .sort_values(ascending=False).head(n).index
    )
    pivot = (
        airline_categories[airline_categories["airline"].isin(top)]
        .pivot(index="airline", columns="category", values="listings")
        .fillna(0)
    )
    pivot = pivot[[c for c in CATEGORY_ORDER if c in pivot.columns]]
    pivot = pivot.loc[pivot.sum(axis=1).sort_values().index]  # biggest on top
    name_map = route_equip.drop_duplicates("airline").set_index("airline")["airline_label"]
    pivot.index = [name_map.get(code, code) for code in pivot.index]

    fig, ax = plt.subplots(figsize=(8, 6))
    pivot.plot(kind="barh", stacked=True, ax=ax, width=0.75,
               color=[CATEGORY_COLORS[c] for c in pivot.columns])
    ax.set_xlim(0, pivot.sum(axis=1).max() * 1.10)
    ax.legend(title="Aircraft category", bbox_to_anchor=(1.02, 1),
              loc="upper left", frameon=False)
    return _mpl_finish(
        fig, ax,
        "Aircraft Categories Across the Ten Biggest Airlines",
        "Route-equipment listings",
        "Airline",
    )


# ---- Interactive 2: airline <-> aircraft family "network" -------------------
def fig_family_network(route_equip, n_airlines=10, n_families=10):
    airline_family = (
        route_equip.groupby(["airline", "family"]).size().reset_index(name="listings")
    )
    airlines = list(route_equip.groupby("airline").size()
                    .sort_values(ascending=False).head(n_airlines).index)
    families = list(route_equip.groupby("family").size()
                    .sort_values(ascending=False).head(n_families).index)

    net = airline_family[
        airline_family["airline"].isin(airlines) & airline_family["family"].isin(families)
    ]

    name_map = route_equip.drop_duplicates("airline").set_index("airline")["airline_label"].to_dict()
    airline_y = dict(zip(airlines, np.linspace(1, 0, len(airlines))))
    family_y = dict(zip(families, np.linspace(1, 0, len(families))))

    line_x, line_y = [], []
    for _, row in net.iterrows():
        line_x.extend([0, 1, None])
        line_y.extend([airline_y[row["airline"]], family_y[row["family"]], None])

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=line_x, y=line_y, mode="lines",
        line=dict(color="lightgray", width=1.5),
        hoverinfo="skip", showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=[0] * len(airlines), y=[airline_y[a] for a in airlines],
        mode="markers+text", name="Airlines",
        text=[name_map.get(a, a) for a in airlines], textposition="middle left",
        marker=dict(size=15, color=COLORS["primary"]),
        hovertext=[f"{name_map.get(a, a)}: {len(net[net['airline'] == a])} aircraft families"
                   for a in airlines],
        hoverinfo="text",
    ))
    fig.add_trace(go.Scatter(
        x=[1] * len(families), y=[family_y[f] for f in families],
        mode="markers+text", name="Aircraft families",
        text=families, textposition="middle right",
        marker=dict(size=15, color=COLORS["accent"]),
        hovertext=[f"{f}: {len(net[net['family'] == f])} airlines" for f in families],
        hoverinfo="text",
    ))

    _style(fig, "Airlines and Their Aircraft Families", height=700,
           margin=dict(l=150, r=180, t=100, b=60))
    fig.update_layout(
        xaxis=dict(visible=False, range=[-0.35, 1.35]),
        yaxis=dict(visible=False, range=[-0.08, 1.08]),
        showlegend=False,
    )
    return fig


# ---- Interactive 3: airline x family heatmap --------------------------------
def fig_family_heatmap(route_equip, n=12):
    airline_family = (
        route_equip.groupby(["airline", "family"]).size().reset_index(name="listings")
    )
    top_airlines = (route_equip.groupby("airline").size()
                    .sort_values(ascending=False).head(n).index)
    top_families = (route_equip.groupby("family").size()
                    .sort_values(ascending=False).head(n).index)

    data = airline_family[
        airline_family["airline"].isin(top_airlines)
        & airline_family["family"].isin(top_families)
    ]
    pivot = data.pivot(index="airline", columns="family", values="listings").fillna(0)
    pivot = pivot.loc[
        pivot.sum(axis=1).sort_values(ascending=False).index,
        pivot.sum(axis=0).sort_values(ascending=False).index,
    ]

    name_map = route_equip.drop_duplicates("airline").set_index("airline")["airline_label"]
    pivot.index = [name_map.get(code, code) for code in pivot.index]

    fig = go.Figure(go.Heatmap(
        z=pivot.values, x=pivot.columns, y=pivot.index,
        colorscale=HEATMAP_SCALE,
        hovertemplate=("Airline: %{y}<br>Aircraft family: %{x}<br>"
                       "Listings: %{z}<extra></extra>"),
        colorbar=dict(title="Route-equipment<br>listings"),
    ))
    _style(fig, "Aircraft Family Composition Across Major Airlines", height=750,
           margin=dict(l=100, r=50, t=100, b=190))
    fig.update_layout(
        xaxis=dict(title="Aircraft family", tickangle=-40),
        yaxis=dict(title="Airline", autorange="reversed"),
    )
    return fig


# ---- Static 3: manufacturer mix at major airlines ---------------------------
def fig_manufacturer_mix(route_equip, n=15):
    """
    Compare the Airbus/Boeing/other composition of the largest airlines.
    Percentages describe route-equipment listings, not fleet ownership or orders.
    """
    counts = (
        route_equip.groupby(["airline", "airline_label", "manufacturer"])
        .size().reset_index(name="listings")
    )
    top_codes = (
        route_equip.groupby("airline").size()
        .sort_values(ascending=False).head(n).index
    )
    counts = counts[counts["airline"].isin(top_codes)]
    pivot = counts.pivot(
        index="airline_label", columns="manufacturer", values="listings"
    ).fillna(0)
    order = [c for c in ["Airbus", "Boeing", "Other"] if c in pivot.columns]
    pivot = pivot[order]
    pivot = pivot.div(pivot.sum(axis=1), axis=0) * 100
    pivot = pivot.loc[pivot.sum(axis=1).sort_values().index]

    palette = {
        "Airbus": COLORS["blue"],
        "Boeing": COLORS["accent"],
        "Other": "#A8B8C5",
    }
    fig, ax = plt.subplots(figsize=(10, 8))
    pivot.plot(
        kind="barh", stacked=True, ax=ax, width=0.75,
        color=[palette[c] for c in pivot.columns]
    )
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Share of route-equipment listings")
    ax.set_ylabel("Airline")
    ax.legend(title="Manufacturer", bbox_to_anchor=(1.02, 1),
              loc="upper left", frameon=False)
    return _mpl_finish(
        fig, ax,
        "Aircraft Manufacturer Mix Across Major Airlines",
        "Share of route-equipment listings",
        "Airline",
    )


# ---- Static 3: who flies the A380 -------------------------------------------
def fig_a380_airlines(route_equip):
    a380 = _a380(route_equip)
    counts = a380.groupby("airline").size().sort_values()
    name_map = a380.drop_duplicates("airline").set_index("airline")["airline_label"]
    counts.index = [name_map.get(code, code) for code in counts.index]
    fig, ax = plt.subplots(figsize=(8, 5))
    bar_colors = [COLORS["accent"] if "Emirates" in name else COLORS["primary"]
                  for name in counts.index]
    bars = ax.barh(counts.index, counts.values, height=0.8, color=bar_colors)
    ax.bar_label(bars, padding=3, fontsize=9)
    ax.set_xlim(0, counts.max() * 1.12)
    return _mpl_finish(
        fig, ax,
        "Airline Adoption of the Airbus A380",
        "A380 route-equipment listings",
        "Airline",
    )


# ---- Interactive 4: A380 route map ------------------------------------------
def fig_a380_map(route_equip):
    title = ("Airbus A380 Routes by Airline"
             "<br><sup>Pick an airline to highlight it. Dot size shows how many "
             "A380 routes touch each airport.</sup>")
    routes = (
        _a380(route_equip)[
            ["airline", "airline_name", "airline_label", "src", "dst",
             "src_lon", "src_lat", "dst_lon", "dst_lat",
             "src_name", "dst_name", "src_city", "dst_city"]
        ].drop_duplicates(subset=["airline", "src", "dst"])
    )

    # Airport marker sizes = number of A380 route connections touching it
    def _ends(prefix):
        return (routes.groupby([prefix, f"{prefix}_name", f"{prefix}_city",
                                f"{prefix}_lon", f"{prefix}_lat"])
                .size().reset_index(name="connections")
                .set_axis(["airport", "name", "city", "lon", "lat", "connections"], axis=1))

    airports = (pd.concat([_ends("src"), _ends("dst")])
                .groupby(["airport", "name", "city", "lon", "lat"])["connections"]
                .sum().reset_index())

    airline_codes = sorted(routes["airline"].unique())
    name_map = routes.drop_duplicates("airline").set_index("airline")["airline_label"].to_dict()
    airline_labels = {code: name_map.get(code, code) for code in airline_codes}
    n = len(airline_codes)  # airline traces come first; the airports trace is last

    # Every airline's routes start in the same blue; the dropdown highlights one
    fig = go.Figure()
    for a in airline_codes:
        lon, lat = _route_lines(routes[routes["airline"] == a])
        fig.add_trace(go.Scattergeo(
            lon=lon, lat=lat, mode="lines", name=airline_labels[a],
            line=dict(color=COLORS["primary"], width=1.6),
            opacity=0.5, hoverinfo="skip",
        ))
    fig.add_trace(go.Scattergeo(
        lon=airports["lon"], lat=airports["lat"], mode="markers", name="Airports",
        marker=dict(size=airports["connections"] ** 0.5 * 4, color=COLORS["dark"],
                    opacity=0.85, line=dict(width=1, color="white")),
        text=airports["name"],
        customdata=airports[["airport", "city", "connections"]].values,
        hovertemplate=("<b>%{text}</b><br>Airport: %{customdata[0]}<br>"
                       "City: %{customdata[1]}<br>"
                       "Route connections: %{customdata[2]}<extra></extra>"),
    ))

    # Dropdown: selected airline in orange and thick, the others faded
    def restyle(selected=None):
        return [{
            "line.color": [COLORS["accent"] if a == selected else COLORS["primary"]
                           for a in airline_codes],
            "line.width": [3.2 if a == selected else 1.4 for a in airline_codes],
            "opacity":    [1.0 if a == selected else (0.12 if selected else 0.5)
                           for a in airline_codes],
        }, list(range(n))]  # apply to the airline traces only, not the airports

    buttons = [dict(label="All airlines", method="restyle", args=restyle(None))]
    buttons += [dict(label=airline_labels[a], method="restyle", args=restyle(a))
                for a in airline_codes]

    _style(fig, title, height=620, margin=dict(t=120, b=50))
    _style_map(fig)
    fig.update_geos(lataxis_range=[-52, 80], showframe=False)  # crop Antarctica
    fig.update_layout(
        showlegend=False,   # the dropdown does the job of the legend
        updatemenus=[dict(
            buttons=buttons,
            direction="down",
            x=0.01, xanchor="left",
            y=1.0, yanchor="bottom",
            bgcolor="white", bordercolor="#C9CFD8",
            font=dict(size=13), pad=dict(t=0, b=6),
        )],
    )
    return fig


# =============================================================================
# 5. DISPLAY HELPER FOR QUARTO
# =============================================================================

def write_plotlyjs(path="plotly.min.js"):
    """
    Save a local copy of the plotly.js library. Run this ONCE (see the Quarto
    setup notes); _quarto.yml then loads it for every page so the site works
    offline.
    """
    from plotly.offline import get_plotlyjs
    Path(path).write_text(get_plotlyjs(), encoding="utf-8")


def show(fig, first_interactive_on_page=None):
    """
    Display any figure from this file inside a Quarto page.

    Plotly figures: the plotly.js library is loaded once for the whole site
    from plotly.min.js (see write_plotlyjs), NOT inside each figure. Embedding
    it in a figure makes Quarto move that figure to the top of the page.
    Matplotlib figures: shown as a normal image.

    `first_interactive_on_page` is ignored; it is only kept so older calls
    don't break.
    """
    from IPython.display import HTML, display

    if isinstance(fig, go.Figure):
        fig.update_layout(
            autosize=True,
            width=None
        )

        html = fig.to_html(
            full_html=False,
            include_plotlyjs=False,
            config={"responsive": True, "displaylogo": False},
        )
        display(HTML(
            f'<div style="width:100%; max-width:100%; overflow:hidden;">{html}</div>'
        ))


# =============================================================================
# Run `python airline_viz.py` to rebuild + save the cleaned data
# =============================================================================
if __name__ == "__main__":
    frames = clean_data()
    save_clean_data(frames)
    write_plotlyjs()
    for k, v in frames["counts"].items():
        print(f"{k}: {v:,}")
    print(key_facts(frames))