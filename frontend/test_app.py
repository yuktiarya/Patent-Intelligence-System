# This file checks whether Streamlit can render a basic page.

import streamlit as st

st.set_page_config(page_title="Streamlit Test")

st.title("Patent Intelligence System")

st.success("Streamlit is working successfully!")

st.write("This is a test dashboard.")