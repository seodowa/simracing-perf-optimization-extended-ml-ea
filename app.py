import streamlit as st

st.set_page_config(page_title="Sim racing coach", layout="wide")
st.navigation([
    st.Page("home_page.py", title="Home / Train model", default=True),
    st.Page("coach_page.py", title="Coach"),
    st.Page("track_page.py", title="Track"),
]).run()
