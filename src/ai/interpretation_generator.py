from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


# =====================================================
# CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"

PROCESSED_DIR = DATA_DIR / "processed" / "bahrain_2024"

RAW_DIR = DATA_DIR / "raw" / "bahrain_2024"

st.set_page_config(
    page_title="F1 Telemetry Intelligence",
    page_icon="🏎️",
    layout="wide"
)


# =====================================================
# STYLING
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #0b0f19;
    color: #ffffff;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

.metric-card {
    background-color: #151d2e;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #263247;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
}

.subtitle {
    color: #9ca3af;
    font-size: 14px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# DATA LOADING
# =====================================================

@st.cache_data
def load_telemetry():

    datasets = []

    # Prefer processed datasets containing track coordinates.
    processed_files = list(
        PROCESSED_DIR.rglob("*_telemetry_with_location.csv")
    )

    # Also discover additional multi-lap CSV files.
    multi_lap_dirs = [
        RAW_DIR / "multi_lap",
        PROCESSED_DIR / "multi_lap"
    ]

    multi_lap_files = []

    for directory in multi_lap_dirs:

        if directory.exists():

            multi_lap_files.extend(
                directory.rglob("*.csv")
            )

    files = processed_files + multi_lap_files

    # Fall back to original telemetry if no processed
    # or multi-lap files are available.
    if not files:

        files = list(
            RAW_DIR.glob("*_telemetry.csv")
        )

    files = list(dict.fromkeys(files))

    for file in files:

        try:

            df = pd.read_csv(file)

            if df.empty:
                continue

            if "driver_acronym" not in df.columns:
                continue

            if "lap_number" not in df.columns:
                continue

            datasets.append(df)

        except Exception as error:

            st.warning(
                f"Could not load {file.name}: {error}"
            )

    if not datasets:
        return pd.DataFrame()

    telemetry = pd.concat(
        datasets,
        ignore_index=True
    )

    telemetry = telemetry.drop_duplicates(
        subset=[
            "driver_acronym",
            "lap_number",
            "date"
        ]
    )

    telemetry["lap_number"] = pd.to_numeric(
        telemetry["lap_number"],
        errors="coerce"
    )

    telemetry = telemetry.dropna(
        subset=["lap_number"]
    )

    telemetry["lap_number"] = telemetry[
        "lap_number"
    ].astype(int)

    return telemetry


# =====================================================
# CHART HELPERS
# =====================================================

def create_telemetry_chart(df):

    x_column = (
        "distance_proxy"
        if "distance_proxy" in df.columns
        else "date"
    )

    x_label = (
        "Distance Proxy (m)"
        if x_column == "distance_proxy"
        else "Timestamp"
    )

    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=(
            "Vehicle Speed",
            "Throttle Application",
            "Brake Application",
            "Engine RPM"
        )
    )

    chart_features = [
        ("speed", "Speed (km/h)", 1),
        ("throttle", "Throttle (%)", 2),
        ("brake", "Brake", 3),
        ("rpm", "RPM", 4)
    ]

    for feature, label, row in chart_features:

        if feature not in df.columns:
            continue

        fig.add_trace(
            go.Scatter(
                x=df[x_column],
                y=df[feature],
                mode="lines",
                name=label,
                line=dict(width=2),
                hovertemplate=(
                    f"{label}: %{{y}}"
                    "<extra></extra>"
                )
            ),
            row=row,
            col=1
        )

    fig.update_layout(
        height=850,
        template="plotly_dark",
        paper_bgcolor="#0b0f19",
        plot_bgcolor="#111827",
        font=dict(color="#e5e7eb"),
        showlegend=False,
        margin=dict(l=50, r=30, t=70, b=50)
    )

    fig.update_xaxes(
        title_text=x_label,
        showgrid=True,
        gridcolor="#263247"
    )

    fig.update_yaxes(
        showgrid=True,
        gridcolor="#263247"
    )

    return fig


def create_track_map(df):

    required = ["x", "y"]

    if not all(
        column in df.columns
        for column in required
    ):
        return None

    track = df.dropna(
        subset=["x", "y"]
    )

    if track.empty:
        return None

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=track["x"],
            y=track["y"],
            mode="lines+markers",
            marker=dict(
                size=4,
                color=track["speed"]
                if "speed" in track.columns
                else None,
                colorscale="Turbo",
                showscale=True,
                colorbar=dict(title="Speed")
            ),
            line=dict(width=3),
            name="Track Position",
            hovertemplate=(
                "X: %{x}<br>"
                "Y: %{y}<extra></extra>"
            )
        )
    )

    fig.update_layout(
        title="Track Position",
        template="plotly_dark",
        height=550,
        paper_bgcolor="#0b0f19",
        plot_bgcolor="#111827",
        xaxis_title="X Coordinate",
        yaxis_title="Y Coordinate",
        showlegend=False
    )

    fig.update_yaxes(
        scaleanchor="x",
        scaleratio=1
    )

    return fig


# =====================================================
# LOAD DATA
# =====================================================

df = load_telemetry()


# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.title("🏎️ F1 TELEMETRY")

st.sidebar.markdown(
    "Bahrain Grand Prix 2024"
)

st.sidebar.markdown("---")

if df.empty:

    st.error(
        "No telemetry datasets found. "
        "Please check the data directory."
    )

    st.stop()


drivers = sorted(
    df["driver_acronym"].dropna().unique()
)

selected_driver = st.sidebar.selectbox(
    "Select Driver",
    drivers
)

driver_df = df[
    df["driver_acronym"] == selected_driver
].copy()

laps = sorted(
    driver_df["lap_number"].unique()
)

selected_lap = st.sidebar.selectbox(
    "Select Lap",
    laps
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Data Source: OpenF1 telemetry"
)


# =====================================================
# FILTER DATA
# =====================================================

lap_df = driver_df[
    driver_df["lap_number"] == selected_lap
].copy()

if "distance_proxy" in lap_df.columns:

    lap_df = lap_df.sort_values(
        "distance_proxy"
    )

elif "date" in lap_df.columns:

    lap_df = lap_df.sort_values(
        "date"
    )


# =====================================================
# HEADER
# =====================================================

st.markdown(
    '<div class="main-title">'
    'F1 TELEMETRY INTELLIGENCE'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Interactive Vehicle Telemetry Analysis'
    '</div>',
    unsafe_allow_html=True
)

st.markdown("")


# =====================================================
# SESSION INFORMATION
# =====================================================

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Driver",
        selected_driver
    )

with col2:
    st.metric(
        "Lap Number",
        selected_lap
    )

with col3:
    st.metric(
        "Telemetry Samples",
        len(lap_df)
    )

with col4:

    if "lap_duration" in lap_df.columns:

        duration = lap_df[
            "lap_duration"
        ].iloc[0]

        st.metric(
            "Lap Duration",
            f"{duration:.3f} sec"
        )

    else:

        st.metric(
            "Lap Duration",
            "N/A"
        )


st.markdown("---")


# =====================================================
# TELEMETRY ANALYSIS
# =====================================================

st.subheader("Telemetry Explorer")

st.plotly_chart(
    create_telemetry_chart(lap_df),
    use_container_width=True
)


# =====================================================
# TRACK MAP
# =====================================================

st.markdown("---")

st.subheader("Circuit Position Analysis")

track_fig = create_track_map(lap_df)

if track_fig is not None:

    st.plotly_chart(
        track_fig,
        use_container_width=True
    )

else:

    st.info(
        "Track coordinates are not available "
        "for this dataset."
    )


# =====================================================
# SUMMARY
# =====================================================

st.markdown("---")

st.subheader("Lap Telemetry Summary")

summary_columns = [
    column
    for column in [
        "speed",
        "throttle",
        "brake",
        "rpm"
    ]
    if column in lap_df.columns
]

if summary_columns:

    summary = lap_df[
        summary_columns
    ].describe().round(2)

    st.dataframe(
        summary,
        use_container_width=True
    )


st.caption(
    "F1 Telemetry Intelligence | "
    "Bahrain 2024 | OpenF1"
)