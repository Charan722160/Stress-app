"""Student Stress Manager. Run with: streamlit run app.py"""
import time
from datetime import datetime

import pandas as pd
import streamlit as st

from ml_model import (FEATURES, TARGET, make_synthetic_data, predict,
                      top_factors, train, validate)

st.set_page_config(page_title="Student Stress Manager", page_icon="🧘")

HELP_TEXT = ("**Need to talk to someone now?** In India, call Tele-MANAS at "
             "**14416** (free, 24x7). In an emergency call **112**. "
             "Outside India, contact your local crisis line.")


COLOURS = {"Low": "#2e9e6b", "Moderate": "#e8a33d", "High": "#d9534f",
           "Sleep": "#5b6ee1", "Study": "#e8a33d", "Screen": "#d9534f",
           "Everything else": "#9aa5b1"}


def donut(title, values):
    """Pie chart with a hole, drawn with Streamlit's built-in Vega-Lite."""
    data = pd.DataFrame({"part": list(values), "value": list(values.values())})
    st.markdown(f"**{title}**")
    st.vega_lite_chart(data, {
        "mark": {"type": "arc", "innerRadius": 55},
        "encoding": {
            "theta": {"field": "value", "type": "quantitative"},
            "color": {"field": "part", "type": "nominal",
                      "scale": {"domain": list(values),
                                "range": [COLOURS[k] for k in values]},
                      "legend": {"title": None, "orient": "bottom"}},
            "tooltip": [{"field": "part", "title": "Part"},
                        {"field": "value", "title": "Value"}],
        },
    }, use_container_width=True)


@st.cache_resource
def get_demo_model():
    return train(make_synthetic_data())


st.session_state.setdefault("history", [])
bundle = st.session_state.get("custom_model") or get_demo_model()

st.title("🧘 Student Stress Manager")
st.caption("A self-reflection tool. It does not diagnose any condition.")
st.sidebar.info(HELP_TEXT)

check, progress, relax, model_tab = st.tabs(
    ["Check-in", "Progress", "Relax", "Model"])

with check:
    with st.form("checkin"):
        inputs = {}
        columns = st.columns(2)
        for i, (name, spec) in enumerate(FEATURES.items()):
            label, lo, hi, default, step = spec[:5]
            inputs[name] = columns[i % 2].slider(label, lo, hi, default, step)
        submitted = st.form_submit_button("Check my stress", type="primary",
                                          use_container_width=True)
    if submitted:
        label, probs, score = predict(bundle["model"], inputs)
        st.session_state.history.append(
            {"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
             "score": score, "level": label, **inputs})
        left, right = st.columns(2)
        left.metric("Stress score (0-100)", score)
        right.metric("Stress level", label)
        show = {"Low": st.success, "Moderate": st.warning, "High": st.error}
        show[label](f"Estimated stress level: **{label}**")
        st.progress(score / 100)

        left, right = st.columns(2)
        with left:
            donut("Model's chance for each level (%)",
                  {k: round(100 * float(probs[k]), 1) for k in COLOURS if k in probs})
        with right:
            day = {"Sleep": inputs["sleep_hours"], "Study": inputs["study_hours"],
                   "Screen": inputs["screen_time"]}
            day["Everything else"] = max(0.0, 24 - sum(day.values()))
            donut("Your day (hours)", day)
            if sum(day.values()) > 24:
                st.caption("These hours add up to more than 24. Please check them.")

        factors = top_factors(bundle["model"], inputs)
        if factors:
            st.subheader("What may help most")
            for name, drop in factors:
                question, tip = FEATURES[name][0], FEATURES[name][6]
                note = f" *(model score about {drop} points lower)*" if drop > 0 else ""
                st.markdown(f"- **{question}**: {tip}{note}")
        else:
            st.write("No single habit stands out. Keep your routine going.")
        if label == "High":
            st.info("If this has lasted a while, please speak to a college "
                    "counsellor or a doctor.\n\n" + HELP_TEXT)

with progress:
    if st.session_state.history:
        hist = pd.DataFrame(st.session_state.history)
        left, middle, right = st.columns(3)
        left.metric("Check-ins", len(hist))
        middle.metric("Average score", round(hist["score"].mean()))
        right.metric("Latest score", int(hist["score"].iloc[-1]))
        st.line_chart(hist, x="time", y="score")
        counts = hist["level"].value_counts()
        donut("Check-ins by stress level",
              {k: int(counts[k]) for k in ["Low", "Moderate", "High"] if k in counts})
        st.dataframe(hist, hide_index=True)
        st.download_button("Download my history (CSV)",
                           hist.to_csv(index=False), "stress_history.csv")
    else:
        st.write("Do a check-in to start your history.")
    old = st.file_uploader("Load an earlier history file", type="csv", key="old")
    if old:
        try:
            past = pd.read_csv(old)
            st.line_chart(past, x="time", y="score")
        except Exception:
            st.error("That file is not a history file from this app.")

with relax:
    st.subheader("Box breathing (about 1 minute)")
    st.write("Breathe in, hold, breathe out, hold: 4 seconds each.")
    if st.button("Start breathing", use_container_width=True):
        box, bar = st.empty(), st.progress(0.0)
        steps = ["Breathe in", "Hold", "Breathe out", "Hold"] * 4
        for i, step in enumerate(steps):
            for s in range(4, 0, -1):
                box.header(f"{step}... {s}")
                time.sleep(1)
            bar.progress((i + 1) / len(steps))
        box.success("Done. Notice how your shoulders feel.")

    st.subheader("5-4-3-2-1 grounding")
    st.write("Name 5 things you see, 4 you can touch, 3 you hear, "
             "2 you smell and 1 you taste.")

    st.subheader("Study planner")
    task = st.text_input("Big task", placeholder="Revise physics unit 3")
    days = st.number_input("Days left", 1, 30, 5)
    hours = st.number_input("Total hours needed", 1, 100, 8)
    if task:
        st.write(f"Do about **{hours / days:.1f} hours a day** on *{task}*, "
                 "with a 5 minute break every 25 minutes.")

with model_tab:
    st.write(f"Model in use: **{bundle['name']}**")
    if "custom_model" not in st.session_state:
        st.warning("Trained on synthetic (made-up) data for demonstration. "
                   "The accuracy below says nothing about real students.")
    st.dataframe(pd.DataFrame(bundle["results"]).T)
    st.write("Confusion matrix (test data)")
    st.dataframe(bundle["matrix"])

    st.subheader("Train on your own data")
    st.write("CSV columns: " + ", ".join(list(FEATURES) + [TARGET]))
    st.download_button("Download sample CSV",
                       make_synthetic_data(150).to_csv(index=False),
                       "sample_data.csv")
    upload = st.file_uploader("Upload CSV", type="csv", key="train")
    if upload and st.button("Train model"):
        try:
            st.session_state.custom_model = train(validate(pd.read_csv(upload)))
            st.rerun()
        except Exception as e:
            st.error(str(e))
