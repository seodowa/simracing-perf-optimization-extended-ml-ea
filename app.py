import streamlit as st

st.set_page_config(page_title="Sim racing coach", layout="wide")
st.html("<style>"
        "a:focus-visible, button:focus-visible, summary:focus-visible,"
        "[data-testid='stNumberInputContainer']:has(input:focus-visible),"
        "[data-baseweb='input']:has(input:focus-visible),"
        "[data-testid='stSelectbox'] div:has(> input:focus-visible),"
        "[data-testid='stMultiSelect'] div:has(> [data-testid='stMultiSelectTagsContainer'] input:focus-visible)"
        "{outline: 2px solid #18181B !important; outline-offset: 2px !important}"
        "[data-testid='stNumberInputContainer'], [data-testid='stTextInput'] [data-baseweb='input'],"
        "[data-testid='stSelectbox'] div:has(> input),"
        "[data-testid='stMultiSelect'] div:has(> [data-testid='stMultiSelectTagsContainer'])"
        "{border: 1px solid #71717A !important}"
        "</style>")
st.navigation([
    st.Page("home_page.py", title="Home / Train model", default=True),
    st.Page("coach_page.py", title="Coach"),
], position="top").run()
