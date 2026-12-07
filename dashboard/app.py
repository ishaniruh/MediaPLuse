
import requests
import pandas as pd
import streamlit as st
import plotly.express as px

from pathlib import Path


# =========================================================
# 1. CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

API_URL = "https://mediapulse-api-mvdc.onrender.com"

ML_DATA_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "ml_completion_dataset.csv"
)

st.set_page_config(
    page_title="MediaPulse | Audience Analytics",
    page_icon=" ",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. CUSTOM DARK + RED + GREEN THEME
# =========================================================

st.markdown(
    """
    <style>

    /* MAIN BACKGROUND */

    .stApp {
        background-color: #0B1120;
        color: #E2E8F0;
    }

    [data-testid="stHeader"] {
        background-color: #0B1120;
    }

    [data-testid="stDecoration"] {
        display: none;
    }

    .block-container {
        max-width: 1500px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    /* SIDEBAR */

    [data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #334155;
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.5rem;
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #F87171 !important;
    }

    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label {
        color: #CBD5E1 !important;
    }

    /* HEADINGS */

    h1 {
        color: #F87171 !important;
        font-weight: 800 !important;
    }

    h2 {
        color: #F87171 !important;
        font-weight: 750 !important;
    }

    h3, h4 {
        color: #FCA5A5 !important;
        font-weight: 700 !important;
    }

    p {
        color: #CBD5E1;
    }

    label {
        color: #E2E8F0 !important;
        font-weight: 500 !important;
    }

    [data-testid="stCaptionContainer"] p {
        color: #94A3B8 !important;
    }

    /* KPI CARDS */

    [data-testid="stMetric"] {
        background: linear-gradient(
            145deg,
            #172338,
            #111B2E
        );
        border: 1px solid #334761;
        border-radius: 14px;
        padding: 20px;
        min-height: 120px;
    }

    [data-testid="stMetricLabel"] {
        color: #CBD5E1 !important;
        font-size: 13px !important;
    }

    [data-testid="stMetricValue"] {
        color: #FFFFFF !important;
        font-size: 27px !important;
        font-weight: 750 !important;
    }

    [data-testid="stMetricDelta"] {
        color: #22C55E !important;
    }

    /* SELECTBOX */

    div[data-baseweb="select"] > div {
        background-color: #172338 !important;
        border: 1px solid #526782 !important;
        border-radius: 9px !important;
        min-height: 46px;
    }

    div[data-baseweb="select"] span {
        color: #FFFFFF !important;
        opacity: 1 !important;
        font-size: 14px !important;
    }

    div[data-baseweb="select"] input {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
    }

    div[data-baseweb="select"] svg {
        fill: #CBD5E1 !important;
    }

    /* DROPDOWN POPUP */

    div[data-baseweb="popover"],
    div[data-baseweb="menu"],
    div[role="listbox"] {
        background-color: #172338 !important;
    }

    div[role="option"] {
        background-color: #172338 !important;
        color: #FFFFFF !important;
        font-size: 14px !important;
    }

    div[role="option"] * {
        color: #FFFFFF !important;
    }

    div[role="option"]:hover {
        background-color: #29415E !important;
    }

    /* NUMBER INPUT */

    div[data-baseweb="input"] > div {
        background-color: #172338 !important;
        border: 1px solid #526782 !important;
        border-radius: 9px !important;
    }

    div[data-baseweb="input"] input {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        font-size: 14px !important;
    }

    div[data-testid="stNumberInput"] button {
        background-color: #263B56 !important;
        color: #FFFFFF !important;
        border-color: #526782 !important;
    }

    /* BUTTONS */

    .stButton > button,
    .stFormSubmitButton > button {
        background: linear-gradient(
            90deg,
            #B91C1C,
            #EF4444
        ) !important;

        color: #FFFFFF !important;
        border: none !important;
        border-radius: 9px !important;
        min-height: 43px;
        font-weight: 650 !important;
        transition: 0.2s ease;
    }

    .stButton > button:hover,
    .stFormSubmitButton > button:hover {
        background: #991B1B !important;
        color: #FFFFFF !important;
    }

    /* API CONNECTED - GREEN CHECKBOX */

    .api-status {
        display: flex;
        align-items: center;
        gap: 10px;
        background: #123D2B;
        border: 1px solid #22C55E;
        border-radius: 9px;
        padding: 11px 13px;
        margin: 12px 0;
        color: #86EFAC !important;
        font-size: 14px;
        font-weight: 700;
    }

    .api-checkbox {
        display: flex;
        align-items: center;
        justify-content: center;
        width: 21px;
        height: 21px;
        min-width: 21px;
        border-radius: 5px;
        background: #22C55E;
        color: #052E16 !important;
        font-size: 16px;
        font-weight: 900;
    }

    /* PREDICTION SUCCESS - GREEN */

    .prediction-success {
        display: flex;
        align-items: center;
        gap: 10px;
        background: #123D2B;
        border: 1px solid #22C55E;
        border-left: 5px solid #22C55E;
        border-radius: 9px;
        padding: 14px 16px;
        margin: 12px 0;
        color: #86EFAC !important;
        font-size: 15px;
        font-weight: 700;
    }

    .prediction-success span {
        color: #86EFAC !important;
    }

    /* TABLES */

    [data-testid="stDataFrame"] {
        background-color: #111B2E !important;
        border: 1px solid #475569 !important;
        border-radius: 10px !important;
        overflow: hidden !important;
    }

    [data-testid="stDataFrame"] > div {
        background-color: #111B2E !important;
    }

    [data-testid="stTable"] {
        background-color: #111B2E !important;
    }

    /* EXPANDERS */

    [data-testid="stExpander"] {
        background-color: #111B2E;
        border: 1px solid #334761;
        border-radius: 10px;
    }

    [data-testid="stExpander"] summary {
        color: #FCA5A5 !important;
    }

    /* PROGRESS BAR */

    .stProgress > div > div > div {
        background-color: #EF4444 !important;
    }

    /* DIVIDERS */

    hr {
        border-color: #334155 !important;
    }

    /* HIDE STREAMLIT MENU AND FOOTER */

    #MainMenu,
    footer {
        visibility: hidden;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# 3. CUSTOM TABLE FUNCTION
# =========================================================

def show_table(data):

    if data.empty:
        st.info("No records available.")
        return

    styled_data = (
        data.style
        .set_properties(
            **{
                "background-color": "#111B2E",
                "color": "#E2E8F0",
                "border-color": "#334761",
                "font-size": "13px",
                "padding": "10px"
            }
        )
        .set_table_styles(
            [
                {
                    "selector": "th",
                    "props": [
                        ("background-color", "#7F1D1D"),
                        ("color", "#FFFFFF"),
                        ("font-weight", "bold"),
                        ("border-color", "#475569"),
                        ("padding", "12px")
                    ]
                },
                {
                    "selector": "td",
                    "props": [
                        ("border-color", "#334761"),
                        ("padding", "10px")
                    ]
                },
                {
                    "selector": "tr:hover td",
                    "props": [
                        ("background-color", "#263B56"),
                        ("color", "#FFFFFF")
                    ]
                }
            ]
        )
    )

    st.dataframe(
        styled_data,
        use_container_width=True,
        hide_index=True
    )


# =========================================================
# 4. PLOTLY CHART DESIGN
# =========================================================

CHART_CONFIG = {
    "displayModeBar": False,
    "responsive": True
}


def style_chart(fig, height=420):

    fig.update_layout(
        template="plotly_dark",
        height=height,

        paper_bgcolor="#111B2E",
        plot_bgcolor="#111B2E",

        font=dict(
            family="Arial",
            size=13,
            color="#E2E8F0"
        ),

        title=dict(
            font=dict(
                size=19,
                color="#F87171"
            ),
            x=0.02
        ),

        margin=dict(
            l=45,
            r=30,
            t=75,
            b=55
        ),

        legend=dict(
            font=dict(
                size=12,
                color="#E2E8F0"
            ),
            bgcolor="rgba(0,0,0,0)"
        ),

        coloraxis_colorbar=dict(
            tickfont=dict(color="#E2E8F0"),
            title_font=dict(color="#FFFFFF")
        )
    )

    fig.update_xaxes(
        title_font=dict(
            size=14,
            color="#FCA5A5"
        ),
        tickfont=dict(
            size=12,
            color="#CBD5E1"
        ),
        showgrid=False,
        zeroline=False,
        automargin=True
    )

    fig.update_yaxes(
        title_font=dict(
            size=14,
            color="#FCA5A5"
        ),
        tickfont=dict(
            size=12,
            color="#CBD5E1"
        ),
        gridcolor="#293A52",
        zeroline=False,
        automargin=True
    )

    return fig


# =========================================================
# 5. API FUNCTIONS
# =========================================================

@st.cache_data(ttl=30)
def api_get(endpoint):

    response = requests.get(
        f"{API_URL}{endpoint}",
        timeout=60
    )

    response.raise_for_status()

    return response.json()


@st.cache_data
def load_ml_data():

    return pd.read_csv(ML_DATA_PATH)


# =========================================================
# 6. MAIN HEADER
# =========================================================

st.title("MediaPulse")

st.caption(
    "Media Audience Analytics & Viewership Insights Platform"
)

st.divider()


# =========================================================
# 7. API HEALTH CHECK
# =========================================================

try:

    health = api_get("/health")

    if health.get("status") != "healthy":
        st.error("API is not healthy.")
        st.stop()

except requests.RequestException as error:

    st.error("Cannot connect to FastAPI backend.")

    st.code(
        "python -m uvicorn src.api:app --reload"
    )

    st.caption(str(error))

    st.stop()


# =========================================================
# 8. SIDEBAR NAVIGATION
# =========================================================

st.sidebar.title("MediaPulse")

st.sidebar.caption("ANALYTICS WORKSPACE")

st.sidebar.divider()

st.sidebar.markdown("### NAVIGATION")

page = st.sidebar.radio(
    "Select Section",
    [
        "Overview",
        "Region Analytics",
        "Genre Analytics",
        "Device Analytics",
        "Viewer Segmentation",
        "Database Explorer",
        "ML Prediction"
    ],
    label_visibility="collapsed"
)

st.sidebar.divider()

# Custom API status instead of default white success box

st.sidebar.markdown(
    """
    <div class="api-status">
        <div class="api-checkbox">✓</div>
        <span>API Connected</span>
    </div>
    """,
    unsafe_allow_html=True
)

st.sidebar.caption("Backend: FastAPI")
st.sidebar.caption("Database: SQLite")
st.sidebar.caption("Processing: PySpark")
st.sidebar.caption("ML: Gradient Boosting")


# =========================================================
# 9. OVERVIEW
# =========================================================

if page == "Overview":

    st.header("Platform Overview")

    st.caption(
        "Monitor audience engagement and platform performance."
    )

    kpis = api_get("/kpis")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric(
            "Total Views",
            f"{kpis['total_views']:,}"
        )

    with c2:
        st.metric(
            "Unique Viewers",
            f"{kpis['unique_viewers']:,}"
        )

    with c3:
        st.metric(
            "Total Watch Time",
            f"{kpis['total_watch_minutes']:,.0f} min"
        )

    with c4:
        st.metric(
            "Avg Completion",
            f"{kpis['avg_completion_percentage']:.2f}%"
        )

    st.divider()

    st.subheader("Platform Information")

    col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):

            st.markdown("#### Technology Stack")

            st.write("**Backend:** FastAPI")
            st.write("**Database:** SQLite")
            st.write("**Big Data:** Apache PySpark")
            st.write("**Visualization:** Streamlit + Plotly")
            st.write("**Machine Learning:** Scikit-learn")

    with col2:

        with st.container(border=True):

            st.markdown("#### Platform Modules")

            st.write("Audience and regional analytics")
            st.write("Genre-wise content performance")
            st.write("Device-wise viewership")
            st.write("Viewer segmentation")
            st.write("Machine learning predictions")


# =========================================================
# 10. REGION ANALYTICS
# =========================================================

elif page == "Region Analytics":

    st.header("Regional Audience Analytics")

    st.caption(
        "Explore viewership distribution across different regions."
    )

    data = pd.DataFrame(api_get("/regions"))

    if not data.empty:

        fig = px.bar(
            data,
            x="region",
            y="total_views",
            color="region",
            title="Total Views by Region",
            labels={
                "region": "Audience Region",
                "total_views": "Total Viewership"
            }
        )

        fig = style_chart(fig)

        fig.update_layout(
            xaxis_title="Audience Region",
            yaxis_title="Total Viewership",
            showlegend=False
        )

        fig.update_traces(
            marker_line_width=0,
            opacity=0.9
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            config=CHART_CONFIG
        )

        st.subheader("Regional Data")

        show_table(data)

    else:

        st.info("No regional data available.")


# =========================================================
# 11. GENRE ANALYTICS
# =========================================================

elif page == "Genre Analytics":

    st.header("Genre Analytics")

    st.caption(
        "Understand which content genres attract the most viewers."
    )

    data = pd.DataFrame(api_get("/genres"))

    if not data.empty:

        top_genres = data.nlargest(
            10,
            "total_views"
        )

        fig = px.bar(
            top_genres.sort_values("total_views"),
            x="total_views",
            y="genre",
            orientation="h",
            color="total_views",
            color_continuous_scale=[
                "#7F1D1D",
                "#DC2626",
                "#F87171"
            ],
            title="Top 10 Genres by Viewership",
            labels={
                "genre": "Content Genre",
                "total_views": "Total Viewership"
            }
        )

        fig = style_chart(fig, height=480)

        fig.update_layout(
            xaxis_title="Total Viewership",
            yaxis_title="Content Genre"
        )

        fig.update_traces(
            marker_line_width=0,
            opacity=0.95
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            config=CHART_CONFIG
        )

        st.subheader("Genre Performance")

        show_table(data)

    else:

        st.info("No genre data available.")


# =========================================================
# 12. DEVICE ANALYTICS
# =========================================================

elif page == "Device Analytics":

    st.header("Device Analytics")

    st.caption(
        "Analyze how audiences access and consume content."
    )

    data = pd.DataFrame(api_get("/devices"))

    if not data.empty:

        col1, col2 = st.columns([1.2, 1])

        with col1:

            fig = px.pie(
                data,
                names="device",
                values="total_views",
                hole=0.55,
                title="Viewership Distribution by Device",
                color_discrete_sequence=[
                    "#EF4444",
                    "#F97316",
                    "#FBBF24",
                    "#DC2626",
                    "#991B1B"
                ],
                labels={
                    "device": "Viewing Device",
                    "total_views": "Total Views"
                }
            )

            fig.update_traces(
                textposition="inside",
                textinfo="percent+label",
                textfont=dict(
                    color="#FFFFFF",
                    size=13
                ),
                marker=dict(
                    line=dict(
                        color="#0B1120",
                        width=2
                    )
                )
            )

            fig = style_chart(fig)

            fig.update_layout(
                legend_title_text="Viewing Device"
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
                config=CHART_CONFIG
            )

        with col2:

            st.subheader("Device Breakdown")

            show_table(data)

    else:

        st.info("No device data available.")


# =========================================================
# 13. VIEWER SEGMENTATION
# =========================================================

elif page == "Viewer Segmentation":

    st.header("Viewer Segmentation")

    st.caption(
        "Explore audience groups identified through clustering."
    )

    data = pd.DataFrame(api_get("/segments"))

    if not data.empty:

        st.metric(
            "Viewers Displayed",
            f"{len(data):,}"
        )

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
                title="Viewer Distribution Across Segments",
                labels={
                    "segment": "Audience Segment",
                    "viewers": "Number of Viewers"
                }
            )

            fig = style_chart(fig)

            fig.update_layout(
                xaxis_title="Audience Segment",
                yaxis_title="Number of Viewers"
            )

            fig.update_traces(
                marker_line_width=0
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
                config=CHART_CONFIG
            )

        st.subheader("Viewer Records")

        show_table(data)

        summary = api_get("/segments/summary")

        st.subheader("Segment Summary")

        show_table(pd.DataFrame(summary))

    else:

        st.info("No viewer segmentation data available.")


# =========================================================
# 14. DATABASE EXPLORER
# =========================================================

elif page == "Database Explorer":

    st.header("Database Explorer")

    st.caption(
        "Explore tables and records stored in the MediaPulse database."
    )

    tables = api_get("/tables")["tables"]

    if tables:

        selected = st.selectbox(
            "Select Database Table",
            tables
        )

        result = api_get(
            f"/tables/{selected}?limit=1000"
        )

        data = pd.DataFrame(result["data"])

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Rows Displayed",
                f"{len(data):,}"
            )

        with col2:

            st.metric(
                "Columns",
                f"{len(data.columns):,}"
            )

        st.subheader("Table Records")

        show_table(data)

    else:

        st.info("No database tables available.")


# =========================================================
# 15. ML PREDICTION
# =========================================================

elif page == "ML Prediction":

    st.header("Completion Rate Prediction")

    st.caption(
        "Estimate expected content completion using the trained "
        "Gradient Boosting regression model."
    )

    st.divider()

    try:

        ml_data = load_ml_data()

    except Exception as error:

        st.error(
            f"Could not load ML dataset: {error}"
        )

        st.stop()

    st.subheader("Audience and Content Information")

    st.write(
        "Select the audience and content characteristics "
        "to generate a completion rate prediction."
    )

    with st.form("ml_prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("#### Audience Details")

            genre = st.selectbox(
                "Genre",
                sorted(
                    ml_data["genre"]
                    .dropna()
                    .unique()
                    .tolist()
                )
            )

            region = st.selectbox(
                "Region",
                sorted(
                    ml_data["region"]
                    .dropna()
                    .unique()
                    .tolist()
                )
            )

            age_group = st.selectbox(
                "Age Group",
                sorted(
                    ml_data["age_group"]
                    .dropna()
                    .unique()
                    .tolist()
                )
            )

            device = st.selectbox(
                "Device",
                sorted(
                    ml_data["device"]
                    .dropna()
                    .unique()
                    .tolist()
                )
            )

        with col2:

            st.markdown("#### Content Details")

            content_type = st.selectbox(
                "Content Type",
                sorted(
                    ml_data["content_type"]
                    .dropna()
                    .unique()
                    .tolist()
                )
            )

            platform = st.selectbox(
                "Platform",
                sorted(
                    ml_data["platform"]
                    .dropna()
                    .unique()
                    .tolist()
                )
            )

            content_duration = st.number_input(
                "Content Duration (Minutes)",
                min_value=1.0,
                max_value=600.0,
                value=120.0,
                step=1.0
            )

            is_weekend = st.selectbox(
                "Viewing Day",
                [0, 1],
                format_func=lambda x: (
                    "Weekend" if x == 1 else "Weekday"
                )
            )

        st.divider()

        submitted = st.form_submit_button(
            "Predict Completion Rate",
            use_container_width=True
        )

    # PREDICTION REQUEST

    if submitted:

        payload = {
            "genre": genre,
            "content_type": content_type,
            "region": region,
            "age_group": age_group,
            "device": device,
            "content_duration_minutes": content_duration,
            "is_weekend": is_weekend,
            "platform": platform
        }

        try:

            with st.spinner(
                "Generating completion rate prediction..."
            ):

                response = requests.post(
                    f"{API_URL}/predict",
                    json=payload,
                    timeout=30
                )

            if response.status_code == 200:

                result = response.json()

                prediction = float(
                    result["predicted_completion_rate"]
                )

                percentage = float(
                    result["predicted_completion_percentage"]
                )

                # CUSTOM GREEN SUCCESS MESSAGE
                # No default white Streamlit success box

                st.markdown(
                    """
                    <div class="prediction-success">
                        <span>✓</span>
                        <span>Prediction Generated Successfully</span>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.divider()

                st.subheader("Prediction Results")

                col1, col2 = st.columns(2)

                with col1:

                    st.metric(
                        "Predicted Completion Rate",
                        f"{percentage:.2f}%"
                    )

                with col2:

                    st.metric(
                        "Model Used",
                        result["model"]
                    )

                st.progress(
                    max(0.0, min(1.0, prediction))
                )

                st.caption(
                    f"Estimated completion: {percentage:.2f}%"
                )

                with st.expander(
                    "View Prediction Input Details"
                ):

                    st.json(payload)

            else:

                st.error(
                    f"API Error {response.status_code}: "
                    f"{response.text}"
                )

        except requests.exceptions.ConnectionError:

            st.error(
                "Cannot connect to FastAPI. "
                "Make sure the backend is running."
            )

        except requests.exceptions.Timeout:

            st.error(
                "API request timed out."
            )

        except Exception as error:

            st.error(
                f"Unexpected error: {error}"
            )

    st.divider()

    st.subheader("Model Information")

    col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):

            st.markdown("#### Gradient Boosting")

            st.write(
                "The trained regression model estimates "
                "expected content completion rate."
            )

    with col2:

        with st.container(border=True):

            st.markdown("#### Model Evaluation")

            st.write("**Cross-validation R²:** 0.7581")
            st.write("**Test R²:** 0.7598")
            st.write("**Test MAE:** 0.034975")

    st.caption(
        "Note: Model training and evaluation use synthetic viewing data. "
        "Predictions represent patterns in this generated dataset, "
        "not actual Netflix audience behavior."
    )


# =========================================================
# 16. FOOTER
# =========================================================

st.divider()

st.caption(
    "MediaPulse | Media Audience Analytics Platform"
)

st.caption(
    "Built with Python, FastAPI, PySpark, SQLite and Scikit-learn"
)
