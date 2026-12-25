
# This file creates the Streamlit dashboard for the Patent Intelligence System.

import os

import requests
import pandas as pd
import streamlit as st
from requests.adapters import HTTPAdapter
from streamlit.errors import StreamlitSecretNotFoundError
from urllib3.util.retry import Retry


# Configure the dashboard page.
st.set_page_config(
    page_title="Patent Intelligence System",
    page_icon="📑",
    layout="wide"
)

try:
    BACKEND_URL = st.secrets.get("BACKEND_URL")
except StreamlitSecretNotFoundError:
    BACKEND_URL = None

API_URL = (
    BACKEND_URL
    or os.getenv("BACKEND_URL")
    or "http://127.0.0.1:8000"
).rstrip("/")

retry_strategy = Retry(
    total=3,
    backoff_factor=2,
    status_forcelist=[502, 503, 504],
    allowed_methods=frozenset(["GET", "POST"]),
    raise_on_status=False
)

api_session = requests.Session()
api_session.mount(
    "https://",
    HTTPAdapter(max_retries=retry_strategy)
)


# This function sends requests to the FastAPI backend.
def call_api(endpoint, method="GET", payload=None):

    try:
        url = f"{API_URL}{endpoint}"

        if method == "POST":
            response = api_session.post(
                url,
                json=payload,
                timeout=60
            )
        else:
            response = api_session.get(
                url,
                timeout=60
            )

        response.raise_for_status()
        return response.json()

    except requests.exceptions.RequestException as error:
        st.error(f"Backend connection failed: {error}")
        return None


# This section displays the dashboard heading.
st.title("📑 Patent & Innovation Intelligence System")

st.write(
    "An NLP and Machine Learning based platform "
    "for patent classification, similarity search, "
    "technology trend analysis and innovation landscape analysis."
)

st.divider()


# This section creates navigation tabs for all four features.
tab1, tab2, tab3, tab4 = st.tabs([
    "Patent Classification",
    "Similar Patent Search",
    "Technology Trends",
    "Innovation Landscape"
])


# TAB 1: Patent Classification
with tab1:

    st.header("Patent Classification")

    st.write(
        "Enter a patent title and abstract to predict "
        "its Cooperative Patent Classification (CPC) category."
    )

    patent_title = st.text_input(
        "Patent Title",
        placeholder="Example: Automatic Vegetable Cutting Machine"
    )

    patent_abstract = st.text_area(
        "Patent Abstract",
        placeholder=(
            "A machine with adjustable blades "
            "for cutting vegetables into different shapes and sizes."
        ),
        height=150
    )

    if st.button("Predict CPC Category"):

        if not patent_title.strip() or not patent_abstract.strip():
            st.warning("Please enter both title and abstract.")

        else:

            payload = {
                "title": patent_title,
                "abstract": patent_abstract
            }

            result = call_api(
                "/predict-cpc",
                method="POST",
                payload=payload
            )

            if result:
                st.success("Classification completed!")

                st.subheader("Prediction Result")

                st.write("Patent Title:", result.get("title"))

                st.metric(
                    "Predicted CPC Category",
                    result.get("predicted_cpc", "Not available")
                )

                st.info(result.get("message", ""))


# TAB 2: Similar Patent Search
with tab2:

    st.header("Similar Patent Search")

    st.write(
        "Find existing patent applications that have "
        "similar technical descriptions."
    )

    search_title = st.text_input(
        "Search Patent Title",
        placeholder="Example: Automatic Vegetable Cutting Machine",
        key="search_title"
    )

    search_abstract = st.text_area(
        "Search Patent Abstract",
        placeholder="Describe the technical invention...",
        height=150,
        key="search_abstract"
    )

    top_k = st.slider(
        "Number of similar patents",
        min_value=1,
        max_value=20,
        value=10
    )

    if st.button("Search Similar Patents"):

        if not search_title.strip() or not search_abstract.strip():
            st.warning("Please enter both title and abstract.")

        else:

            payload = {
                "title": search_title,
                "abstract": search_abstract,
                "top_k": top_k
            }

            result = call_api(
                "/similarity-search",
                method="POST",
                payload=payload
            )

            if result:

                st.success("Similarity search completed!")

                st.metric(
                    "Total Similar Patents",
                    result.get("total_results", 0)
                )

                similar_patents = result.get("similar_patents", [])

                if similar_patents:

                    similarity_df = pd.DataFrame(similar_patents)

                    st.subheader("Search Results")

                    st.dataframe(
                        similarity_df,
                        width="stretch",
                        hide_index=True
                    )

                else:
                    st.info("No similar patents were found.")


# TAB 3: Technology Trend Analysis
with tab3:

    st.header("Technology Trend Analysis")

    st.write(
        "Explore patent filing counts and the most "
        "frequent CPC technology categories."
    )

    if st.button("Load Technology Trends"):

        result = call_api(
            "/technology-trends?top_k=10"
        )

        if result:

            yearly_counts = result.get(
                "yearly_patent_counts", []
            )

            top_categories = result.get(
                "top_cpc_categories", []
            )

            st.metric(
                "Total Usable Patent Records",
                result.get("total_patents", "Not provided")
            )

            st.metric(
                "Available Filing Years",
                result.get("number_of_years", len(yearly_counts))
            )

            if yearly_counts:

                yearly_df = pd.DataFrame(yearly_counts)

                st.subheader("Yearly Patent Filings")

                st.bar_chart(
                    yearly_df.set_index("filing_year")["patent_count"]
                )

            if top_categories:

                cpc_df = pd.DataFrame(top_categories)

                st.subheader("Top Technology Categories")

                st.bar_chart(
                    cpc_df.set_index("cpc_category")["total_patents"]
                )

                st.dataframe(
                    cpc_df,
                    width="stretch",
                    hide_index=True
                )


# TAB 4: Innovation Landscape
with tab4:

    st.header("Innovation Landscape Analysis")

    st.write(
        "Explore the inventors, their patent contributions "
        "and the geographical distribution of innovation."
    )

    # Select how many top inventors and locations to display.
    innovation_top_k = st.slider(
        "Number of top results",
        min_value=5,
        max_value=20,
        value=10,
        key="innovation_top_k"
    )

    # Fetch innovation landscape data from FastAPI.
    if st.button("Load Innovation Landscape"):

        result = call_api(
            f"/innovation-landscape?top_k={innovation_top_k}"
        )

        if result:

            st.success("Innovation landscape analysis completed!")

            # Display the main innovation statistics.
            st.subheader("Innovation Overview")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Patent Records",
                f"{result.get('total_patent_records', 0):,}"
            )

            col2.metric(
                "Inventor Records",
                f"{result.get('total_inventor_records', 0):,}"
            )

            col3.metric(
                "Unique Inventors",
                f"{result.get('unique_inventors', 0):,}"
            )

            st.divider()

            # Convert the API response into DataFrames.
            top_inventors_df = pd.DataFrame(
                result.get("top_inventors", [])
            )

            top_countries_df = pd.DataFrame(
                result.get("top_countries", [])
            )

            top_cities_df = pd.DataFrame(
                result.get("top_cities", [])
            )

            # Display the most active inventors.
            st.subheader("🏆 Top Inventors")

            if not top_inventors_df.empty:

                inventor_chart_df = top_inventors_df.set_index(
                    "inventor_name"
                )

                st.bar_chart(
                    inventor_chart_df["patent_count"]
                )

                st.write("Inventor Details")

                st.dataframe(
                    top_inventors_df,
                    width="stretch",
                    hide_index=True
                )

            else:
                st.info("No inventor records are available.")

            st.divider()

            # Display countries with the most inventor records.
            # Display countries with the most inventor records.
            st.subheader("🌍 Innovation by Country")

            if (
                not top_countries_df.empty
                and {"country", "inventor_records"}.issubset(top_countries_df.columns)
            ):

                # Set country as the index only once.
                country_chart_df = top_countries_df.set_index("country")

                st.bar_chart(
                    country_chart_df["inventor_records"],
                    horizontal=True
                )

                st.write("Country Details")

                st.dataframe(
                    top_countries_df,
                    width="stretch",
                    hide_index=True
                )

            else:
                st.info("Country information is not available.")

            st.divider()

            # Display cities with the most inventor records.
            # Display cities with the most inventor records.
            st.subheader("🏙️ Innovation by City")

            if (
                not top_cities_df.empty
                and {"city", "inventor_records"}.issubset(top_cities_df.columns)
            ):

                # Set city as the index only once.
                city_chart_df = top_cities_df.set_index("city")

                st.bar_chart(
                    city_chart_df["inventor_records"],
                    horizontal=True
                )

                st.write("City Details")

                st.dataframe(
                    top_cities_df,
                    width="stretch",
                    hide_index=True
                )

            else:
                st.info("City information is not available.")
            st.divider()

            st.caption(
                "Note: Inventor location counts represent inventor-patent "
                "records, not necessarily distinct people in each location."
            )


# This section displays the dashboard footer.
st.divider()

st.caption(
    "Patent & Innovation Intelligence System | "
    "Powered by NLP, Machine Learning, FastAPI and Streamlit"
)
