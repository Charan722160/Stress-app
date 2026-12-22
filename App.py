"""Student Stress Manager. Run with: streamlit run app.py"""
from datetime import datetime

import pandas as pd
import streamlit as st

from ml_model import (FEATURES, TARGET, make_synthetic_data, predict,
                      top_factors, train, validate)

st.set_page_config(page_title="Student Stress Manager", page_icon="🧘",
                   layout="centered")

HELP_TEXT = ("**Need to talk to someone now?** In India, call Tele-MANAS at "
             "**14416** (free, 24x7). In an emergency call **112**. "
             "Outside India, contact your local crisis line.")


CSS = """
<style>
.block-container {padding-top: 1.5rem; max-width: 900px;}
.stApp {background:
  radial-gradient(circle at 12% 8%, rgba(167,139,250,.35) 0, transparent 38%),
  radial-gradient(circle at 90% 20%, rgba(244,114,182,.28) 0, transparent 40%),
  radial-gradient(circle at 20% 90%, rgba(56,189,248,.28) 0, transparent 42%),
  linear-gradient(135deg, #eef2ff 0%, #fdf2f8 50%, #ecfeff 100%);
  background-attachment: fixed;}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stSidebar"] {background: rgba(255,255,255,.65); backdrop-filter: blur(8px);}
.card, div[data-testid="stMetric"] {backdrop-filter: blur(6px);}
.card {background: rgba(255,255,255,.88);}
.hero {background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 55%, #ec4899 100%);
  border-radius: 20px; padding: 28px 26px; color: #fff; margin-bottom: 18px;
  box-shadow: 0 8px 24px rgba(99,102,241,.30);}
.hero h1 {margin: 0; font-size: 2rem; color: #fff; padding: 0;}
.hero p {margin: 6px 0 0; opacity: .92; font-size: 1.02rem;}
.hero .chips span {display: inline-block; background: rgba(255,255,255,.20);
  border-radius: 999px; padding: 3px 12px; margin: 12px 6px 0 0; font-size: .82rem;}
.card {background: #fff; border: 1px solid #e8eaf3; border-radius: 16px;
  padding: 16px 18px; margin: 10px 0; box-shadow: 0 2px 8px rgba(30,41,59,.06);
  color: #1e293b;}
.result {display: flex; gap: 22px; align-items: center; flex-wrap: wrap;}
.gauge {width: 140px; height: 140px; border-radius: 50%; flex: none;
  background: conic-gradient(var(--col) calc(var(--pct) * 1%), #e6e9f2 0);
  display: flex; align-items: center; justify-content: center;}
.gauge-in {width: 106px; height: 106px; border-radius: 50%; background: #fff;
  display: flex; flex-direction: column; align-items: center; justify-content: center;}
.gauge-in b {font-size: 2.2rem; line-height: 1; color: #1e293b;}
.gauge-in small {color: #64748b;}
.pill {display: inline-block; color: #fff; border-radius: 999px; padding: 4px 14px;
  font-weight: 600; font-size: .9rem;}
.tip {display: flex; gap: 14px; align-items: flex-start;}
.tip .ico {font-size: 1.7rem; line-height: 1;}
.tip b {color: #1e293b;} .tip span {color: #475569;}
.tip small {color: #6366f1;}
.breathe {position: relative; width: 190px; height: 190px; margin: 14px auto;}
.breathe .orb {position: absolute; inset: 0; border-radius: 50%;
  background: radial-gradient(circle at 35% 30%, #a5b4fc, #6366f1);
  animation: orb 16s ease-in-out infinite; box-shadow: 0 0 40px rgba(99,102,241,.45);}
.breathe .word {position: absolute; inset: 0; display: flex; align-items: center;
  justify-content: center; color: #fff; font-weight: 700; font-size: 1.25rem; opacity: 0;
  animation: show 16s linear infinite;}
.breathe .w2 {animation-delay: 4s;} .breathe .w3 {animation-delay: 8s;}
.breathe .w4 {animation-delay: 12s;}
@keyframes orb {0% {transform: scale(.55);} 25%, 50% {transform: scale(1);}
  75%, 100% {transform: scale(.55);}}
@keyframes show {0%, 24% {opacity: 1;} 25%, 100% {opacity: 0;}}
.stTabs [data-baseweb="tab-list"] {gap: 6px; flex-wrap: wrap;}
.stTabs [data-baseweb="tab"] {border-radius: 999px; padding: 8px 18px;
  background: #eef0fb; height: auto;}
.stTabs [aria-selected="true"] {background: #6366f1; color: #fff !important;}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {display: none;}
div[data-testid="stMetric"] {background: #f6f7fe; border-radius: 14px; padding: 12px 16px;
  border: 1px solid #e8eaf3;}
.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button
  {border-radius: 12px; font-weight: 600;}
.foot {text-align: center; color: #94a3b8; font-size: .8rem; margin-top: 28px;}
</style>
"""

ICONS = {"sleep_hours": "😴", "study_hours": "📚", "screen_time": "📱",
         "exercise_days": "🏃", "deadlines": "📅", "academic_pressure": "🎯",
         "social_support": "🤝", "money_worry": "💰"}
MESSAGES = {"Low": "You seem to be coping well. Keep up the habits that work.",
            "Moderate": "Some stress is building up. Small changes can help now.",
            "High": "Stress looks high. Be kind to yourself and reach out for support."}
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


def gauge(score, label):
    """Round dial showing the score, drawn with plain CSS."""
    colour = COLOURS[label]
    st.markdown(
        f'<div class="card result"><div class="gauge" style="--pct:{score};--col:{colour}">'
        f'<div class="gauge-in"><b>{score}</b><small>out of 100</small></div></div>'
        f'<div><span class="pill" style="background:{colour}">{label} stress</span>'
        f'<p style="margin:10px 0 0;color:#475569">{MESSAGES[label]}</p></div>
