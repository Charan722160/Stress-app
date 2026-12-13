"""ML part of the app: data, training, prediction and simple explanations."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# name: (question, min, max, default, step, healthier reference value, tip)
FEATURES = {
    "sleep_hours": ("Sleep per night (hours)", 0.0, 12.0, 7.0, 0.5, 8.0,
                    "Aim for a fixed bedtime and put the phone away 30 minutes before it."),
    "study_hours": ("Study per day (hours)", 0.0, 16.0, 5.0, 0.5, 5.0,
                    "Study in 25-50 minute blocks with short breaks."),
    "screen_time": ("Non-study screen time (hours)", 0.0, 14.0, 4.0, 0.5, 2.0,
                    "Set app timers and keep one screen-free hour each day."),
    "exercise_days": ("Exercise days per week", 0, 7, 2, 1, 4,
                      "Even a 20 minute walk counts. Add one day this week."),
    "deadlines": ("Exams or deadlines in the next 2 weeks", 0, 10, 2, 1, 1,
                  "List every deadline, then break the nearest one into small tasks."),
    "academic_pressure": ("Academic pressure (1-10)", 1, 10, 5, 1, 3,
                          "Tell a teacher or mentor early if the workload feels too much."),
    "social_support": ("Support from friends and family (1-10)", 1, 10, 6, 1, 8,
                       "Message or call one person you trust today."),
    "money_worry": ("Money worries (1-10)", 1, 10, 4, 1, 2,
                    "Ask your college about scholarships, fee plans or student aid."),
}
LABELS = ["Low", "Moderate", "High"]
TARGET = "stress_level"


def make_synthetic_data(n=3000, seed=42):
    """Demo data built from hand-written rules. It is NOT real student data."""
    rng = np.random.default_rng(seed)
    data = {}
    for name, (_, lo, hi, _, step, _, _) in FEATURES.items():
        data[name] = rng.integers(0, int((hi - lo) / step) + 1, n) * step + lo
    df = pd.DataFrame(data)
    score = (
        -0.55 * (df.sleep_hours - 7)
        + 0.12 * (df.study_hours - 6)
        + 0.18 * (df.screen_time - 4)
        - 0.25 * (df.exercise_days - 3)
        + 0.30 * (df.deadlines - 3)
        + 0.35 * (df.academic_pressure - 5)
        - 0.30 * (df.social_support - 5)
        + 0.20 * (df.money_worry - 5)
        + rng.normal(0, 0.8, n)
    )
    df[TARGET] = pd.qcut(score, [0, 0.35, 0.70, 1], labels=LABELS).astype(str)
    return df


def validate(df):
    """Check an uploaded CSV. Returns a clean copy or raises ValueError."""
    needed = list(FEATURES) + [TARGET]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    df = df[needed].copy()
    for name, spec in FEATURES.items():
        df[name] = pd.to_numeric(df[name], errors="coerce")
        df.loc[~df[name].between(spec[1], spec[2]), name] = np.nan
    df[TARGET] = df[TARGET].astype(str).str.strip().str.capitalize()
    df = df[df[TARGET].isin(LABELS)].dropna()
    counts = df[TARGET].value_counts()
    if len(counts) < 3 or counts.min() < 10:
        raise ValueError("Need at least 10 valid rows each of Low, Moderate and High.")
    return df


def train(df):
    """Train two models, keep the one with the better macro F1 on a test split."""
    X, y = df[list(FEATURES)], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    candidates = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=3, random_state=42),
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)),
    }
    results, best = {}, None
    for name, model in candidates.items():
        pred = model.fit(X_tr, y_tr).predict(X_te)
        results[name] = {"accuracy": accuracy_score(y_te, pred),
                         "macro_f1": f1_score(y_te, pred, average="macro")}
        if best is None or results[name]["macro_f1"] > results[best[0]]["macro_f1"]:
            best = (name, model, pred)
    name, model, pred = best
    matrix = pd.DataFrame(confusion_matrix(y_te, pred, labels=LABELS),
                          index=[f"actual {l}" for l in LABELS],
                          columns=[f"predicted {l}" for l in LABELS])
    return {"model": model, "name": name, "results": results, "matrix": matrix}


def predict(model, inputs):
    """Return (label, {label: probability}, stress score 0-100)."""
    row = pd.DataFrame([inputs])[list(FEATURES)]
    probs = dict(zip(model.classes_, model.predict_proba(row)[0]))
    label = max(probs, key=probs.get)
    score = round(100 * (0.5 * probs["Moderate"] + probs["High"]))
    return label, probs, score


def _strain(model, inputs):
    """Log-odds of High vs Low. Unlike the 0-100 score, it does not flatten out."""
    probs = predict(model, inputs)[1]
    return np.log(probs["High"] + 1e-12) - np.log(probs["Low"] + 1e-12)


def top_factors(model, inputs, k=3):
    """What-if check: which single healthier habit moves the model the most?"""
    base, base_score = _strain(model, inputs), predict(model, inputs)[2]
    gains = []
    for name, spec in FEATURES.items():
        good = spec[5]
        # only test changes in the healthy direction
        higher_is_better = name in ("sleep_hours", "exercise_days", "social_support")
        worse = inputs[name] < good if higher_is_better else inputs[name] > good
        if worse:
            changed = {**inputs, name: good}
            gain = base - _strain(model, changed)
            if gain > 0.01:
                gains.append((gain, name, base_score - predict(model, changed)[2]))
    return [(name, drop) for _, name, drop in sorted(gains, reverse=True)[:k]]
