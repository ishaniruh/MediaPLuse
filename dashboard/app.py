
import requests
import pandas as pd
import streamlit as st
import plotly.express as px


API_URL = "https://mediapulse-api-mvdc.onrender.com"

st.set_page_config(
    page_title="MediaPulse | Audience Analytics",
    page_icon="📊",
    layout="wide"
)


@st.cache_data(ttl=30)
def api_get(endpoint):
    response = requests.get(
        f"{API_URL}{endpoint}",
        timeout=60
    )
    response.raise_for_status()
    return response.json()


st.title("📊 MediaPulse")
st.subheader("Media Audience Analytics & Viewership Insights Platform")

try:
    health = api_get("/health")

    if health["status"] != "healthy":
        st.error("API is not healthy.")
        st.stop()

    st.sidebar.success("API Connected")

except requests.RequestException:
    st.error(
        "Cannot connect to FastAPI. "
        "Start the backend using: uvicorn src.api:app --reload"
    )
    st.stop()


# Sidebar
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Section",
    [
        "Overview",
        "Region Analytics",
        "Genre Analytics",
        "Device Analytics",
        "Viewer Segmentation",
        "Database Explorer"
    ]
)


# Overview
if page == "Overview":

    st.header("Platform Overview")

    kpis = api_get("/kpis")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Views", f"{kpis['total_views']:,}")
    c2.metric("Unique Viewers", f"{kpis['unique_viewers']:,}")
    c3.metric(
        "Watch Time",
        f"{kpis['total_watch_minutes']:,.0f} min"
    )
    c4.metric(
        "Avg Completion",
        f"{kpis['avg_completion_percentage']:.2f}%"
    )

    st.divider()

    st.subheader("Platform Information")

    st.write("Project: MediaPulse")
    st.write("Backend: FastAPI")
    st.write("Database: SQLite")
    st.write("Big Data Processing: PySpark")
    st.write("Visualization: Streamlit + Plotly")


# Region Analytics
elif page == "Region Analytics":

    st.header("Region-wise Audience Analytics")

    data = pd.DataFrame(api_get("/regions"))

    if not data.empty:
        fig = px.bar(
            data,
            x="region",
            y="total_views",
            color="region",
            title="Total Views by Region"
        )

        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(data, use_container_width=True)
    else:
        st.info("No region data available.")


# Genre Analytics
elif page == "Genre Analytics":

    st.header("Genre-wise Content Performance")

    data = pd.DataFrame(api_get("/genres"))

    if not data.empty:
        fig = px.bar(
            data.head(10),
            x="genre",
            y="total_views",
            color="total_views",
            title="Top 10 Genres by Viewership"
        )

        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(data, use_container_width=True)
    else:
        st.info("No genre data available.")


# Device Analytics
elif page == "Device Analytics":

    st.header("Device-wise Analytics")

    data = pd.DataFrame(api_get("/devices"))

    if not data.empty:
        fig = px.pie(
            data,
            names="device",
            values="total_views",
            hole=0.4,
            title="Viewership by Device"
        )

        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(data, use_container_width=True)
    else:
        st.info("No device data available.")


# Viewer Segmentation
elif page == "Viewer Segmentation":

    st.header("Viewer Segmentation")

    data = pd.DataFrame(api_get("/segments"))

    if not data.empty:
        st.metric("Viewers Displayed", len(data))

        segment_columns = [
            col for col in data.columns
            if "cluster" in col.lower()
            or "segment" in col.lower()
        ]

        if segment_columns:
            column = segment_columns[0]

            counts = (
                data[column]
                .value_counts()
                .rename_axis("segment")
                .reset_index(name="viewers")
            )

            fig = px.bar(
                counts,
                x="segment",
                y="viewers",
                color="segment",
                title="Viewer Distribution"
            )

            st.plotly_chart(fig, use_container_width=True)

        st.dataframe(data, use_container_width=True)

        summary = api_get("/segments/summary")
        st.subheader("Segment Summary")
        st.dataframe(
            pd.DataFrame(summary),
            use_container_width=True
        )

    else:
        st.info("No segmentation data available.")


# Database Explorer
elif page == "Database Explorer":

    st.header("Database Explorer")

    tables = api_get("/tables")["tables"]

    if tables:
        selected = st.selectbox("Select database table", tables)

        result = api_get(f"/tables/{selected}?limit=1000")
        data = pd.DataFrame(result["data"])

        st.write(f"Table: {selected}")
        st.write(f"Rows displayed: {len(data)}")

        st.dataframe(data, use_container_width=True)
    else:
        st.info("No database tables available.")


st.sidebar.divider()
st.sidebar.caption("MediaPulse | Data Science & Analytics Platform")
