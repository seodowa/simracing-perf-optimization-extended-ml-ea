import datetime
import os

import streamlit as st

BUNDLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "prototype_bundle.pkl")

st.title("Sim racing coach")
st.caption("Prototype for Chapter III: microsector-chained surrogate model and coupled fitness.")
st.markdown(
    "1. **Train model** (this page): runs `main.py`, which trains the surrogate model and "
    "saves `results/prototype_bundle.pkl`.\n"
    "2. **Coach**: upload one driver's laps and get a coaching report from the trained model."
)

if os.path.exists(BUNDLE):
    saved = datetime.datetime.fromtimestamp(os.path.getmtime(BUNDLE)).strftime("%Y-%m-%d %H:%M")
    st.success(f"Trained model found: results/prototype_bundle.pkl (saved {saved}).")
else:
    st.warning("No trained model yet. Train it first (see below).")

st.subheader("Train model")
st.info("Not built yet. For now, run main.py in the terminal (about 10 minutes):")
st.code('python main.py --data "segment level data behaviour.csv" --out results')
