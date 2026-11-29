from pathlib import Path
import json

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.dashboard.session_registry import discover_sessions
from src.dashboard.openf1_controller import (
    discover_openf1_sessions,
    get_aggregate_directory,
    get_or_create_manifest,
    get_session_drivers_from_manifest,
    process_selected_driver,
    is_session_processed,
)

# =====================================================
# CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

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
def load_session_data(
    features_file,
    lap_summary_file,
    driver_summary_file,
    report_file
):

    required_files = [
        features_file,
        lap_summary_file,
        driver_summary_file,
        report_file
    ]

    missing_files = [
        str(path)
        for path in required_files
        if not Path(path).exists()
    ]

    if missing_files:
        raise FileNotFoundError(
            "Required session datasets are missing:\n"
            + "\n".join(missing_files)
        )

    # Load aggregated datasets.
    features = pd.read_csv(features_file)

    lap_summary = pd.read_csv(lap_summary_file)

    driver_summary = pd.read_csv(driver_summary_file)

    # Load session report.
    with open(report_file, "r", encoding="utf-8") as file:
        session_report = json.load(file)

    if features.empty:
        raise ValueError(
            "Session features dataset is empty."
        )

    # Validate essential telemetry columns.
    required_columns = [
        "driver_acronym",
        "lap_number",
        "date",
        "speed",
        "throttle",
        "brake",
        "rpm"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in features.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required telemetry columns: {missing_columns}"
        )

    # Normalize timestamps.
    features["date"] = pd.to_datetime(
        features["date"],
        format="mixed",
        utc=True,
        errors="coerce"
    )

    # Normalize lap numbers.
    features["lap_number"] = pd.to_numeric(
        features["lap_number"],
        errors="coerce"
    )

    features = features.dropna(
        subset=[
            "driver_acronym",
            "lap_number"
        ]
    ).copy()

    features["lap_number"] = (
        features["lap_number"].astype(int)
    )

    if features.empty:
        raise ValueError(
            "No usable telemetry rows remain after validation."
        )

    return {
        "features": features,
        "lap_summary": lap_summary,
        "driver_summary": driver_summary,
        "report": session_report
    }


# =====================================================
# BRAKING EVENT DETECTION
# =====================================================

def extract_braking_events(df, max_gap_seconds=0.5):

    data = df.copy()

    if data.empty:
        return pd.DataFrame(), data

    # -------------------------------------------------
    # 1. CHRONOLOGICAL SORTING
    # -------------------------------------------------

    if "date" in data.columns:

        data["date"] = pd.to_datetime(
            data["date"],
            format="mixed",
            utc=True,
            errors="coerce"
        )

        data = data.sort_values(
            "date"
        ).reset_index(drop=True)

    else:
        data = data.reset_index(drop=True)

    # -------------------------------------------------
    # 2. IDENTIFY BRAKING SAMPLES
    # -------------------------------------------------

    if "brake_active" in data.columns:

        data["is_braking"] = (
            pd.to_numeric(
                data["brake_active"],
                errors="coerce"
            ).fillna(0) > 0
        )

    elif "brake" in data.columns:

        data["is_braking"] = (
            pd.to_numeric(
                data["brake"],
                errors="coerce"
            ).fillna(0) > 0
        )

    else:
        return pd.DataFrame(), data

    # -------------------------------------------------
    # 3. CALCULATE TIMESTAMP GAPS
    # -------------------------------------------------

    if "date" in data.columns:

        data["event_time_gap"] = (
            data["date"].diff().dt.total_seconds()
        )

        gap_break = (
            data["event_time_gap"] > max_gap_seconds
        ).fillna(False)

    else:

        data["event_time_gap"] = None

        gap_break = pd.Series(
            False,
            index=data.index
        )

    # -------------------------------------------------
    # 4. IDENTIFY EVENT BOUNDARIES
    # -------------------------------------------------

    state_change = (
        data["is_braking"]
        .ne(data["is_braking"].shift())
    )

    new_event = state_change | gap_break

    data["braking_group"] = (
        new_event.cumsum()
    )

    braking_data = data[
        data["is_braking"]
    ].copy()

    if braking_data.empty:
        return pd.DataFrame(), data

    # -------------------------------------------------
    # 5. EXTRACT EVENT METRICS
    # -------------------------------------------------

    events = []

    for event_number, (_, group) in enumerate(
        braking_data.groupby("braking_group"),
        start=1
    ):

        group = group.sort_values(
            "date"
        ) if "date" in group.columns else group

        event = {
            "event_number": event_number,
            "samples": len(group)
        }

        # Event timestamps and duration.

        if "date" in group.columns:

            start_time = group["date"].iloc[0]
            end_time = group["date"].iloc[-1]

            event["start_time"] = start_time
            event["end_time"] = end_time

            duration = (
                end_time - start_time
            ).total_seconds()

            event["duration_seconds"] = duration

        else:

            duration = None

            event["duration_seconds"] = None

        # -------------------------------------------------
        # SPEED METRICS
        # -------------------------------------------------

        start_speed = None
        end_speed = None

        if "speed" in group.columns:

            speed = pd.to_numeric(
                group["speed"],
                errors="coerce"
            )

            valid_speed = speed.dropna()

            if not valid_speed.empty:

                start_speed = valid_speed.iloc[0]
                end_speed = valid_speed.iloc[-1]

                event["start_speed"] = start_speed
                event["end_speed"] = end_speed

                event["minimum_speed"] = (
                    valid_speed.min()
                )

                speed_reduction = (
                    start_speed - end_speed
                )

                event["speed_reduction"] = (
                    speed_reduction
                )

                # Event-level average deceleration.
                # Speed is converted from km/h to m/s.

                if (
                    duration is not None
                    and duration > 0
                ):

                    event["average_deceleration"] = (
                        speed_reduction / 3.6 / duration
                    )

                else:

                    event["average_deceleration"] = None

        # -------------------------------------------------
        # DISTANCE SPAN
        # -------------------------------------------------

        if "distance_proxy" in group.columns:

            distance = pd.to_numeric(
                group["distance_proxy"],
                errors="coerce"
            ).dropna()

            event["estimated_distance_span"] = (
                distance.max() - distance.min()
                if not distance.empty
                else None
            )

        # -------------------------------------------------
        # BRAKING INTENSITY PROXY
        # -------------------------------------------------

        if "braking_intensity" in group.columns:

            intensity = pd.to_numeric(
                group["braking_intensity"],
                errors="coerce"
            ).dropna()

            event["maximum_braking_intensity_proxy"] = (
                intensity.max()
                if not intensity.empty
                else None
            )

        # -------------------------------------------------
        # RAW DECELERATION
        # -------------------------------------------------

        if "deceleration" in group.columns:

            deceleration = pd.to_numeric(
                group["deceleration"],
                errors="coerce"
            ).dropna()

            maximum_deceleration = (
                deceleration.max()
                if not deceleration.empty
                else None
            )

            # Preserve the existing dashboard column.

            event["maximum_deceleration_feature"] = (
                maximum_deceleration
            )

            event["maximum_raw_deceleration"] = (
                maximum_deceleration
            )

        # -------------------------------------------------
        # SEVERITY
        # -------------------------------------------------

        if "braking_severity" in group.columns:

            severity = group[
                "braking_severity"
            ].dropna()

            event["severity"] = (
                severity.mode().iloc[0]
                if not severity.empty
                else "Unknown"
            )

        # -------------------------------------------------
        # EVENT CLASSIFICATION
        # -------------------------------------------------

        if len(group) == 1:

            event["event_classification"] = (
                "Isolated observation"
            )

        elif duration is not None and duration < 0.75:

            event["event_classification"] = (
                "Short multi-sample event"
            )

        else:

            event["event_classification"] = (
                "Multi-sample braking event"
            )

        events.append(event)

    return pd.DataFrame(events), data

# =====================================================
# TELEMETRY CHART
# =====================================================

def create_telemetry_chart(df):

    df = df.copy()

    if df.empty:
        return go.Figure()

    # Select horizontal axis.
    if (
        "distance_proxy" in df.columns
        and df["distance_proxy"].notna().sum() > len(df) * 0.5
        and df["distance_proxy"].nunique() > 1
    ):

        x_column = "distance_proxy"
        x_label = "Distance Proxy (estimated)"

    elif (
        "date" in df.columns
        and df["date"].notna().any()
    ):

        df["date"] = pd.to_datetime(
            df["date"],
            format="mixed",
            utc=True,
            errors="coerce"
        )

        df = df.dropna(
            subset=["date"]
        ).copy()

        df = df.sort_values("date")

        if df.empty:
            return go.Figure()

        df["elapsed_time"] = (
            df["date"] - df["date"].iloc[0]
        ).dt.total_seconds()

        x_column = "elapsed_time"
        x_label = "Elapsed Time (seconds)"

    else:

        df = df.reset_index(drop=True)

        df["sample"] = range(len(df))

        x_column = "sample"
        x_label = "Telemetry Sample"

    # Create synchronized charts.
    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        subplot_titles=[
            "Vehicle Speed",
            "Throttle Application",
            "Brake Application",
            "Engine RPM"
        ]
    )

    chart_features = [
        ("speed", "Speed (km/h)", 1),
        ("throttle", "Throttle (%)", 2),
        ("brake", "Brake", 3),
        ("rpm", "Engine RPM", 4)
    ]

    for feature, label, row in chart_features:

        if feature not in df.columns:
            continue

        plot_df = df.dropna(
            subset=[
                x_column,
                feature
            ]
        )

        if plot_df.empty:
            continue

        fig.add_trace(
            go.Scatter(
                x=plot_df[x_column],
                y=plot_df[feature],
                mode="lines",
                name=label,
                line=dict(width=2),
                connectgaps=False,
                hovertemplate=(
                    f"{label}: %{{y}}"
                    "<extra></extra>"
                )
            ),
            row=row,
            col=1
        )

    fig.update_layout(
        height=900,
        template="plotly_dark",
        paper_bgcolor="#0b0f19",
        plot_bgcolor="#111827",
        font=dict(color="#e5e7eb"),
        showlegend=False,
        margin=dict(
            l=60,
            r=30,
            t=80,
            b=60
        )
    )

    fig.update_xaxes(
        showgrid=True,
        gridcolor="#263247"
    )

    fig.update_yaxes(
        showgrid=True,
        gridcolor="#263247"
    )

    fig.update_xaxes(
        title_text=x_label,
        row=4,
        col=1
    )

    return fig


# =====================================================
# TRACK MAP
# =====================================================

def create_track_map(df):

    required = [
        "x",
        "y"
    ]

    if not all(
        column in df.columns
        for column in required
    ):
        return None

    track = df.dropna(
        subset=[
            "x",
            "y"
        ]
    ).copy()

    if len(track) < 2:
        return None

    # Preserve track progression order.
    if "date" in track.columns:
        track = track.sort_values("date")

    fig = go.Figure()

    marker_settings = dict(size=4)

    if "speed" in track.columns:

        marker_settings.update({
            "color": track["speed"],
            "colorscale": "Turbo",
            "showscale": True,
            "colorbar": {
                "title": "Speed (km/h)"
            }
        })

    # Use custom data for reliable speed hover information.
    custom_data = (
        track[["speed"]].to_numpy()
        if "speed" in track.columns
        else None
    )

    hover_template = (
        "X: %{x}<br>"
        "Y: %{y}<br>"
        "Speed: %{customdata[0]:.1f} km/h"
        "<extra></extra>"
        if custom_data is not None
        else "X: %{x}<br>Y: %{y}<extra></extra>"
    )

    fig.add_trace(
        go.Scatter(
            x=track["x"],
            y=track["y"],
            mode="lines+markers",
            marker=marker_settings,
            line=dict(width=3),
            name="Track Position",
            customdata=custom_data,
            hovertemplate=hover_template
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
# UNIVERSAL SESSION DISCOVERY
# =====================================================

# =====================================================
# LOCAL + OPENF1 SESSION DISCOVERY
# =====================================================

available_sessions = discover_sessions()

st.sidebar.markdown("---")
st.sidebar.subheader("🌐 OpenF1 Session Explorer")

enable_openf1 = st.sidebar.checkbox(
    "Discover additional F1 sessions",
    value=False
)

if enable_openf1:

    from datetime import datetime

    @st.cache_data(ttl=3600, show_spinner=False)
    def cached_openf1_sessions(year):
        return discover_openf1_sessions(year=int(year))

    available_openf1_years = list(
        range(2023, datetime.now().year + 1)
    )

    openf1_year = st.sidebar.selectbox(
        "Discover Season",
        available_openf1_years,
        index=len(available_openf1_years) - 1
    )

    try:

        with st.spinner(
            f"Discovering {openf1_year} sessions from OpenF1..."
        ):
            remote_sessions = cached_openf1_sessions(openf1_year)

        st.sidebar.success(
            f"{len(remote_sessions)} sessions discovered"
        )

        for row in remote_sessions.to_dict("records"):

            remote_session = {
                "year": int(row["year"]),
                "country": row["country_name"],
                "session_name": row["session_name"],
                "session_key": int(row["session_key"]),
            }

            # Avoid duplicate local/remote session entries.
            already_exists = any(
                item.get("year") == remote_session["year"]
                and str(item.get("country", "")).lower()
                    == str(remote_session["country"]).lower()
                and str(item.get("session_name", "")).lower()
                    == str(remote_session["session_name"]).lower()
                and (
                    item.get("session_key") is None
                    or item.get("session_key")
                        == remote_session["session_key"]
                )
                for item in available_sessions
            )

            if already_exists:
                continue

            aggregate_dir = get_aggregate_directory(
                remote_session
            )

            available_sessions.append({
                **remote_session,

                "total_drivers": 0,
                "total_laps": 0,
                "total_telemetry_samples": 0,

                "quality_status": (
                    "PASS"
                    if is_session_processed(remote_session)
                    else "NOT_PROCESSED"
                ),

                "session_dir": aggregate_dir,

                "features_file": (
                    aggregate_dir / "session_features.csv"
                ),

                "lap_summary_file": (
                    aggregate_dir / "session_lap_summary.csv"
                ),

                "driver_summary_file": (
                    aggregate_dir / "session_driver_summary.csv"
                ),

                "report_file": (
                    aggregate_dir / "session_report.json"
                ),

                "is_openf1": True,
            })

    except Exception as error:

        st.sidebar.warning(
            f"OpenF1 discovery unavailable: {error}"
        )
if not available_sessions:

    st.error(
        "No dashboard-ready F1 sessions found. "
        "Please complete preprocessing and session aggregation."
    )

    st.stop()


# =====================================================
# SIDEBAR — SESSION SELECTION
# =====================================================

st.sidebar.title("🏎️ F1 TELEMETRY")

st.sidebar.markdown(
    "Universal F1 Telemetry Intelligence"
)

st.sidebar.markdown("---")

st.sidebar.subheader("Session Selection")


# -----------------------------------------------------
# SEASON SELECTION
# -----------------------------------------------------

available_years = sorted(
    {
        session["year"]
        for session in available_sessions
        if session.get("year") is not None
    },
    reverse=True
)

if not available_years:

    st.error("No valid season metadata found.")

    st.stop()


selected_year = st.sidebar.selectbox(
    "Select Season",
    available_years
)


# -----------------------------------------------------
# GRAND PRIX SELECTION
# -----------------------------------------------------

year_sessions = [
    session
    for session in available_sessions
    if session.get("year") == selected_year
]

available_countries = sorted(
    {
        session["country"]
        for session in year_sessions
        if session.get("country")
    }
)

if not available_countries:

    st.error("No Grand Prix data found for this season.")

    st.stop()


selected_country = st.sidebar.selectbox(
    "Select Grand Prix",
    available_countries
)


# -----------------------------------------------------
# SESSION TYPE SELECTION
# -----------------------------------------------------

country_sessions = [
    session
    for session in year_sessions
    if session.get("country") == selected_country
]

available_session_names = sorted(
    {
        session["session_name"]
        for session in country_sessions
        if session.get("session_name")
    }
)

if not available_session_names:

    st.error("No session types found for this Grand Prix.")

    st.stop()


selected_session_name = st.sidebar.selectbox(
    "Select Session",
    available_session_names
)


# -----------------------------------------------------
# RESOLVE SELECTED SESSION
# -----------------------------------------------------

matching_sessions = [
    session
    for session in country_sessions
    if session.get("session_name") == selected_session_name
]

if not matching_sessions:

    st.error("Unable to identify the selected session.")

    st.stop()


# Handle duplicate session identities.
if len(matching_sessions) > 1:

    session_options = {
        (
            f"Session key: {session.get('session_key')}"
            if session.get("session_key") is not None
            else f"Dataset: {index + 1}"
        ): session
        for index, session in enumerate(matching_sessions)
    }

    selected_session_option = st.sidebar.selectbox(
        "Select Session Dataset",
        list(session_options.keys())
    )

    selected_session = session_options[
        selected_session_option
    ]

else:

    selected_session = matching_sessions[0]


st.sidebar.markdown("---")

st.sidebar.caption(
    f"Session Key: {selected_session.get('session_key', 'N/A')}"
)

st.sidebar.caption(
    "Data Source: OpenF1 telemetry"
)
# =====================================================
# PROCESS UNPROCESSED OPENF1 SESSION
# =====================================================

if (
    selected_session.get("is_openf1")
    and not is_session_processed(selected_session)
):

    st.markdown("---")

    st.subheader("📥 Process Selected F1 Session")

    st.info(
        "This session is available through OpenF1, "
        "but its telemetry has not yet been processed locally."
    )

    session_key = selected_session["session_key"]

    manifest_state_key = f"openf1_manifest_{session_key}"

    # -------------------------------------------------
    # DISCOVER DRIVERS AND LAPS
    # -------------------------------------------------

    if manifest_state_key not in st.session_state:

        if st.button(
            "Discover Drivers and Available Laps",
            type="primary"
        ):

            try:

                with st.spinner(
                    "Discovering drivers and eligible laps..."
                ):

                    manifest = get_or_create_manifest(
                        selected_session
                    )

                    st.session_state[manifest_state_key] = manifest

                st.success(
                    "Driver and lap discovery completed."
                )

                st.rerun()

            except Exception as error:

                st.error(
                    f"Session discovery failed: {error}"
                )

        st.stop()

    # -------------------------------------------------
    # DRIVER SELECTION
    # -------------------------------------------------

    manifest = st.session_state[manifest_state_key]

    drivers_df = get_session_drivers_from_manifest(
        manifest
    )

    if drivers_df.empty:

        st.error(
            "No eligible drivers were found for this session."
        )

        st.stop()

    selected_driver_to_process = st.selectbox(
        "Select Driver to Process",
        sorted(drivers_df["driver_acronym"].tolist())
    )

    selected_driver_info = drivers_df[
        drivers_df["driver_acronym"]
        == selected_driver_to_process
    ].iloc[0]

    st.caption(
        f"Driver: {selected_driver_info['driver_acronym']} | "
        f"Available eligible laps: "
        f"{selected_driver_info['total_laps']}"
    )

    # -------------------------------------------------
    # LAP LIMIT
    # -------------------------------------------------

    maximum_laps = int(
        selected_driver_info["total_laps"]
    )

    lap_limit = st.number_input(
        "Number of laps to process",
        min_value=1,
        max_value=maximum_laps,
        value=min(10, maximum_laps),
        step=1
    )

    st.caption(
        "The pipeline processes the first eligible laps "
        "for the selected driver."
    )

    # -------------------------------------------------
    # PROCESS SESSION
    # -------------------------------------------------

    if st.button(
        "Download and Process Telemetry",
        type="primary"
    ):

        try:

            with st.spinner(
                "Downloading, enriching and processing telemetry. "
                "Please wait..."
            ):

                result = process_selected_driver(
                    session=selected_session,
                    driver_acronym=selected_driver_to_process,
                    lap_limit=int(lap_limit)
                )

            st.success(
                "Telemetry processing and aggregation completed."
            )

            st.session_state.pop(
                manifest_state_key,
                None
            )

            st.cache_data.clear()

            st.rerun()

        except Exception as error:

            st.error(
                f"Telemetry processing failed: {error}"
            )

    st.stop()

# =====================================================
# LOAD SELECTED SESSION DATA
# =====================================================

try:

    session_data = load_session_data(
        str(selected_session["features_file"]),
        str(selected_session["lap_summary_file"]),
        str(selected_session["driver_summary_file"]),
        str(selected_session["report_file"])
    )

    df = session_data["features"]

    lap_summary_df = session_data["lap_summary"]

    driver_summary_df = session_data["driver_summary"]

    session_report = session_data["report"]

except Exception as error:

    st.error(
        f"Unable to load selected session: {error}"
    )

    st.stop()


# =====================================================
# SESSION METADATA
# =====================================================

session_metadata = session_report.get(
    "session_metadata", {}
)


# =====================================================
# DRIVER SELECTION
# =====================================================

if df.empty:

    st.error("No telemetry data available.")

    st.stop()


drivers = sorted(
    df["driver_acronym"].dropna().unique()
)

if not drivers:

    st.error("No drivers found in the session dataset.")

    st.stop()


selected_driver = st.sidebar.selectbox(
    "Select Driver",
    drivers
)


driver_df = df[
    df["driver_acronym"] == selected_driver
].copy()


# =====================================================
# LAP SELECTION
# =====================================================

laps = sorted(
    driver_df["lap_number"].dropna().unique()
)

if not laps:

    st.error("No laps available for this driver.")

    st.stop()


selected_lap = st.sidebar.selectbox(
    "Select Lap",
    laps
)


st.sidebar.markdown("---")

st.sidebar.caption(
    "Dashboard: F1 Telemetry Intelligence"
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
# SELECTED DRIVER / LAP INFORMATION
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

    if (
        "lap_duration" in lap_df.columns
        and lap_df["lap_duration"].notna().any()
    ):

        duration = lap_df[
            "lap_duration"
        ].dropna().iloc[0]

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
# SESSION OVERVIEW
# =====================================================

st.subheader("🏁 Session Overview")

dataset_stats = session_report.get(
    "dataset_statistics", {}
)

quality_stats = session_report.get(
    "quality_statistics", {}
)

total_drivers = dataset_stats.get(
    "total_drivers", 0
)

total_laps = dataset_stats.get(
    "total_laps", 0
)

total_samples = dataset_stats.get(
    "total_telemetry_samples", 0
)

passed_reports = quality_stats.get(
    "passed", 0
)

total_reports = quality_stats.get(
    "total_quality_reports", 0
)

quality_percentage = (
    (passed_reports / total_reports) * 100
    if total_reports > 0
    else 0
)

col1, col2, col3, col4 = st.columns(4)


with col1:

    st.metric(
        "Drivers",
        total_drivers
    )


with col2:

    st.metric(
        "Selected Laps",
        total_laps
    )


with col3:

    st.metric(
        "Telemetry Samples",
        f"{total_samples:,}"
    )


with col4:

    st.metric(
        "Quality Passed",
        f"{quality_percentage:.1f}%"
    )


st.markdown("")

st.caption(
    f"{session_metadata.get('year', 'Unknown')} "
    f"{session_metadata.get('country', 'Unknown')} Grand Prix | "
    f"{session_metadata.get('session_name', 'Unknown')} | "
    "Selected telemetry laps"
)

st.markdown("---")


# =====================================================
# DRIVER DATASET SUMMARY
# =====================================================

st.subheader("Driver Dataset Summary")

if not driver_summary_df.empty:

    st.dataframe(
        driver_summary_df,
        use_container_width=True,
        hide_index=True
    )

else:

    st.info(
        "Driver summary is not available."
    )

st.markdown("---")


# =====================================================
# DRIVER COMPARISON
# =====================================================

st.subheader("🏎️ Driver Performance Comparison")

st.caption(
    "Comparison based on the selected telemetry laps. "
    "Statistics are descriptive and do not establish "
    "overall driver performance."
)


# -----------------------------------------------------
# DRIVER SUMMARY COMPARISON
# -----------------------------------------------------

comparison_metrics = [
    ("average_speed", "Average Speed", "km/h"),
    ("maximum_speed", "Maximum Speed", "km/h"),
    ("average_acceleration", "Average Acceleration", "m/s²"),
    ("average_braking_samples", "Braking Samples", "Samples"),
    ("average_heavy_braking_samples", "Heavy-Braking Samples", "Samples"),
    ("average_gear_changes", "Gear Changes", "Changes"),
    ("average_drs_samples", "DRS Samples", "Samples")
]

available_metrics = [
    item
    for item in comparison_metrics
    if item[0] in driver_summary_df.columns
]


for start in range(0, len(available_metrics), 2):

    columns = st.columns(2)

    for column, metric in zip(
        columns,
        available_metrics[start:start + 2]
    ):

        feature, title, unit = metric

        with column:

            fig = go.Figure()

            fig.add_trace(
                go.Bar(
                    x=driver_summary_df["driver_acronym"],
                    y=driver_summary_df[feature],
                    text=driver_summary_df[feature].round(2),
                    textposition="auto",
                    marker=dict(
                        color=[
                            "#636EFA" if index % 2 == 0 else "#EF553B"
                            for index in range(len(driver_summary_df))
                        ]
                    ),
                    name=title
                )
            )

            fig.update_layout(
                title=title,
                template="plotly_dark",
                height=350,
                paper_bgcolor="#0b0f19",
                plot_bgcolor="#111827",
                yaxis_title=unit,
                xaxis_title="Driver",
                showlegend=False
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )


# -----------------------------------------------------
# LAP-BY-LAP SPEED COMPARISON
# -----------------------------------------------------

st.markdown("---")

st.subheader("Lap-by-Lap Speed Comparison")

if {
    "driver_acronym",
    "lap_number",
    "mean_speed"
}.issubset(lap_summary_df.columns):

    speed_fig = go.Figure()

    for driver in sorted(
        lap_summary_df["driver_acronym"].dropna().unique()
    ):

        driver_laps = lap_summary_df[
            lap_summary_df["driver_acronym"] == driver
        ].sort_values("lap_number")

        speed_fig.add_trace(
            go.Scatter(
                x=driver_laps["lap_number"],
                y=driver_laps["mean_speed"],
                mode="lines+markers",
                name=driver
            )
        )

    speed_fig.update_layout(
        title="Average Speed Across Selected Laps",
        xaxis_title="Lap Number",
        yaxis_title="Average Speed (km/h)",
        template="plotly_dark",
        height=450,
        paper_bgcolor="#0b0f19",
        plot_bgcolor="#111827"
    )

    st.plotly_chart(
        speed_fig,
        use_container_width=True
    )

else:

    st.info(
        "Lap-level speed comparison is unavailable."
    )


# -----------------------------------------------------
# LAP-BY-LAP BRAKING COMPARISON
# -----------------------------------------------------

st.subheader("Lap-by-Lap Braking Activity")

if {
    "driver_acronym",
    "lap_number",
    "braking_samples",
    "heavy_braking_samples"
}.issubset(lap_summary_df.columns):

    braking_fig = go.Figure()

    for driver in sorted(
        lap_summary_df["driver_acronym"].dropna().unique()
    ):

        driver_laps = lap_summary_df[
            lap_summary_df["driver_acronym"] == driver
        ].sort_values("lap_number")

        braking_fig.add_trace(
            go.Scatter(
                x=driver_laps["lap_number"],
                y=driver_laps["braking_samples"],
                mode="lines+markers",
                name=f"{driver} - Braking"
            )
        )

        braking_fig.add_trace(
            go.Scatter(
                x=driver_laps["lap_number"],
                y=driver_laps["heavy_braking_samples"],
                mode="lines+markers",
                name=f"{driver} - Heavy Braking",
                line=dict(dash="dot")
            )
        )

    braking_fig.update_layout(
        title="Braking Samples Across Selected Laps",
        xaxis_title="Lap Number",
        yaxis_title="Telemetry Samples",
        template="plotly_dark",
        height=450,
        paper_bgcolor="#0b0f19",
        plot_bgcolor="#111827"
    )

    st.plotly_chart(
        braking_fig,
        use_container_width=True
    )

else:

    st.info(
        "Lap-level braking comparison is unavailable."
    )


# =====================================================
# BRAKING INTELLIGENCE
# =====================================================

st.markdown("---")

st.subheader("🛑 Braking Intelligence")

st.caption(
    f"Braking analysis for {selected_driver}, "
    f"Lap {selected_lap}. "
    "Events are identified from consecutive active-braking "
    "telemetry samples."
)

events_df, braking_data = extract_braking_events(
    lap_df
)


if not events_df.empty:

    # -------------------------------------------------
    # BRAKING SUMMARY METRICS
    # -------------------------------------------------

    total_events = len(events_df)

    total_braking_samples = int(
        events_df["samples"].sum()
    )

    average_event_samples = (
        events_df["samples"].mean()
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Braking Events",
            total_events
        )

    with col2:

        st.metric(
            "Braking Samples",
            total_braking_samples
        )

    with col3:

        st.metric(
            "Average Samples per Event",
            f"{average_event_samples:.1f}"
        )

    st.markdown("---")


    # -------------------------------------------------
    # BRAKING EVENT TABLE
    # -------------------------------------------------

    st.subheader("Detected Braking Events")

    display_columns = [
        "event_number",
        "samples",
        "event_classification",
        "duration_seconds",
        "start_speed",
        "end_speed",
        "speed_reduction",
        "minimum_speed",
        "average_deceleration",
        "maximum_raw_deceleration",
        "maximum_braking_intensity_proxy",
        "estimated_distance_span",
        "severity"
    ]

    display_columns = [
        column
        for column in display_columns
        if column in events_df.columns
    ]

    display_events = events_df[
        display_columns
    ].copy()

    # Improve column names for dashboard presentation.

    display_events = display_events.rename(
        columns={
            "event_number": "Event",
            "samples": "Samples",
            "event_classification": "Event Classification",
            "duration_seconds": "Duration (s)",
            "start_speed": "Start Speed (km/h)",
            "end_speed": "End Speed (km/h)",
            "speed_reduction": "Speed Reduction (km/h)",
            "minimum_speed": "Minimum Speed (km/h)",
            "average_deceleration": "Average Deceleration (m/s²)",
            "maximum_raw_deceleration": "Maximum Raw Deceleration (m/s²)",
            "maximum_braking_intensity_proxy": "Maximum Braking Intensity Proxy",
            "estimated_distance_span": "Estimated Distance Span",
            "severity": "Severity"
        }
    )

    numeric_columns = display_events.select_dtypes(
        include="number"
    ).columns

    display_events[numeric_columns] = (
        display_events[numeric_columns].round(2)
    )

    st.dataframe(
        display_events,
        use_container_width=True,
        hide_index=True
    )

    # -------------------------------------------------
    # BRAKING INTENSITY ANALYSIS
    # -------------------------------------------------

    if "braking_intensity" in braking_data.columns:

        st.markdown("---")

        st.subheader("Braking Intensity Analysis")

        intensity_df = braking_data[
            braking_data["is_braking"]
        ].copy()

        intensity_df["braking_intensity"] = pd.to_numeric(
            intensity_df["braking_intensity"],
            errors="coerce"
        )

        intensity_df = intensity_df.dropna(
            subset=["braking_intensity"]
        )

        if not intensity_df.empty:

            intensity_fig = go.Figure()

            x_column = (
                "distance_proxy"
                if (
                    "distance_proxy" in intensity_df.columns
                    and intensity_df["distance_proxy"].notna().any()
                )
                else "date"
            )

            intensity_fig.add_trace(
                go.Scatter(
                    x=intensity_df[x_column],
                    y=intensity_df["braking_intensity"],
                    mode="lines+markers",
                    name="Braking Intensity Proxy",
                    line=dict(width=2)
                )
            )

            intensity_fig.update_layout(
                title="Braking Intensity Proxy Across the Lap",
                xaxis_title=(
                    "Estimated Distance Proxy"
                    if x_column == "distance_proxy"
                    else "Timestamp"
                ),
                yaxis_title="Braking Intensity Proxy",
                template="plotly_dark",
                height=400,
                paper_bgcolor="#0b0f19",
                plot_bgcolor="#111827"
            )

            st.plotly_chart(
                intensity_fig,
                use_container_width=True
            )


    # -------------------------------------------------
    # DECELERATION ANALYSIS
    # -------------------------------------------------

    if "deceleration" in braking_data.columns:

        st.markdown("---")

        st.subheader("Deceleration Analysis")

        decel_df = braking_data[
            braking_data["is_braking"]
        ].copy()

        decel_df["deceleration"] = pd.to_numeric(
            decel_df["deceleration"],
            errors="coerce"
        )

        decel_df = decel_df.dropna(
            subset=["deceleration"]
        )

        if not decel_df.empty:

            decel_fig = go.Figure()

            decel_x = (
                decel_df["distance_proxy"]
                if "distance_proxy" in decel_df.columns
                else pd.Series(range(len(decel_df)))
            )

            decel_fig.add_trace(
                go.Scatter(
                    x=decel_x,
                    y=decel_df["deceleration"],
                    mode="lines",
                    name="Deceleration Feature"
                )
            )

            decel_fig.update_layout(
                title="Deceleration Feature During Braking",
                xaxis_title="Estimated Distance Proxy",
                yaxis_title="Deceleration Feature",
                template="plotly_dark",
                height=400,
                paper_bgcolor="#0b0f19",
                plot_bgcolor="#111827"
            )

            st.plotly_chart(
                decel_fig,
                use_container_width=True
            )


    # -------------------------------------------------
    # BRAKING DISTRIBUTION
    # -------------------------------------------------

    if "braking_severity" in braking_data.columns:

        st.markdown("---")

        st.subheader("Braking Severity Distribution")

        severity_counts = (
            braking_data.loc[
                braking_data["is_braking"],
                "braking_severity"
            ]
            .fillna("Unknown")
            .value_counts()
            .reset_index()
        )

        severity_counts.columns = [
            "Severity",
            "Samples"
        ]

        severity_fig = go.Figure(
            data=[
                go.Pie(
                    labels=severity_counts["Severity"],
                    values=severity_counts["Samples"],
                    hole=0.45
                )
            ]
        )

        severity_fig.update_layout(
            title="Braking Samples by Existing Severity Classification",
            template="plotly_dark",
            height=400,
            paper_bgcolor="#0b0f19"
        )

        st.plotly_chart(
            severity_fig,
            use_container_width=True
        )

else:

    st.info(
        "No active braking events were detected "
        "for the selected lap."
    )


st.caption(
    "Note: Braking intensity and severity are derived "
    "features from the preprocessing pipeline. "
    "They are not direct measurements of physical braking force."
)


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
# LAP SUMMARY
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


# =====================================================
# FOOTER
# =====================================================

st.caption(
    f"F1 Telemetry Intelligence | "
    f"{session_metadata.get('year', 'Unknown')} "
    f"{session_metadata.get('country', 'Unknown')} | "
    f"{session_metadata.get('session_name', 'Unknown')} | "
    "OpenF1"
)