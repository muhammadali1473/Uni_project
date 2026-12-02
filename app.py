"""Streamlit app: Early-Warning & Intervention Engine for student performance.

Run:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import streamlit as st

import charts
from advisor import NICE, explain, interventions, path_to_next
from data_generator import FEATURES, LABELS, generate_students
from evaluation import accuracy, confusion_matrix, k_fold_accuracy, recall_per_class, train_test_split
from models import EnsembleClassifier, KNNClassifier, RuleBasedClassifier, TrendForecaster, to_matrix

st.set_page_config(page_title="Student Early-Warning Engine", layout="wide")


@st.cache_data
def load(n, seed):
    return generate_students(n, seed)


st.title("Student Early-Warning & Intervention Engine")
n = st.sidebar.slider("Cohort size", 100, 600, 300, 50)
k = st.sidebar.slider("KNN neighbours (k)", 1, 15, 7, 2)
w = st.sidebar.slider("Ensemble weight on KNN", 0.0, 1.0, 0.6, 0.1)
upload = st.sidebar.file_uploader("Or upload CSV (needs term1-4, prev_marks, attendance, "
                                  "assignment, study_hours, label)", type="csv")
df = pd.read_csv(upload) if upload else load(n, 42)

train, test = train_test_split(df)
models = {"Rule-based": RuleBasedClassifier(), f"KNN (k={k})": KNNClassifier(k),
          "Ensemble": EnsembleClassifier(w, k)}
for m in models.values():
    m.fit(to_matrix(train), train["label"])
ens = models["Ensemble"]

tab1, tab2, tab3, tab4 = st.tabs(["Predict a student", "Cohort dashboard",
                                  "Model lab", "At-risk watchlist"])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        terms = [st.number_input(f"Term {i} score", 0.0, 100.0, v, 1.0)
                 for i, v in zip(range(1, 5), (58.0, 62.0, 66.0, 70.0))]
        att = st.slider("Attendance %", 0, 100, 78)
        asg = st.slider("Assignment score", 0, 100, 72)
        hrs = st.slider("Weekly study hours", 0, 35, 10)
    x = np.array([terms[-1], att, asg, hrs], dtype=float)
    proba = ens.predict_proba(x[None, :])[0]
    label = LABELS[int(proba.argmax())]
    forecast, slope = TrendForecaster().fit_predict(terms)
    with c2:
        st.metric("Predicted performance", label, f"confidence {proba.max() * 100:.0f}%")
        st.write({l: f"{p * 100:.0f}%" for l, p in zip(LABELS, proba)})
        st.metric("Next-term forecast", f"{forecast:.1f}", f"{slope:+.1f} per term")
        st.pyplot(charts.student_trend(terms, forecast))
    st.subheader("Why this prediction?")
    for f, z in explain(x, df):
        st.write(f"- **{NICE[f]}**: {'below' if z < 0 else 'at/above'} the high-performer "
                 f"average by {abs(z):.1f} SD")
    st.subheader("Recommended interventions")
    for note in interventions(x, df, label):
        st.write(f"- {note}")
    st.subheader("Smallest path to the next level")
    path = path_to_next(ens, x)
    if label == "Good":
        st.success("Already in the top band.")
    elif path is None:
        st.warning("No single or paired change within limits reaches the next level.")
    else:
        st.info("Raise " + ", ".join(f"{NICE[f].lower()} by {d}" for f, d in path[1].items())
                + f" to reach the next level (effort score {path[0]}).")

with tab2:
    a, b = st.columns(2)
    a.pyplot(charts.class_distribution(df))
    b.pyplot(charts.attendance_vs_marks(df))
    st.dataframe(df.groupby("label")[FEATURES].mean().round(1).reindex(LABELS))

with tab3:
    names, accs = list(models), []
    cols = st.columns(3)
    for col, (name, m) in zip(cols, models.items()):
        pred = m.predict(to_matrix(test))
        accs.append(accuracy(test["label"], pred))
        M = confusion_matrix(test["label"], pred)
        col.pyplot(charts.confusion_heatmap(M, name))
        col.caption("Recall: " + ", ".join(f"{l} {r * 100:.0f}%"
                                           for l, r in zip(LABELS, recall_per_class(M))))
    st.pyplot(charts.model_comparison(names, accs))
    mean, sd = k_fold_accuracy(lambda: EnsembleClassifier(w, k), df, to_matrix)
    st.write(f"Ensemble 5-fold CV accuracy: **{mean * 100:.1f}% ± {sd * 100:.1f}**")

with tab4:
    X = to_matrix(df)
    P = ens.predict_proba(X)
    fc = [TrendForecaster().fit_predict(r)[0] for r in df[["term1", "term2", "term3", "term4"]].to_numpy()]
    out = df[["student_id", "prev_marks", "attendance"]].copy()
    out["risk_of_poor_%"] = (P[:, 0] * 100).round(0)
    out["forecast"] = np.round(fc, 1)
    out["falling"] = out["forecast"] < df["prev_marks"]
    st.caption("Ranked by probability of Poor performance, with a falling-trend flag.")
    st.dataframe(out.sort_values(["risk_of_poor_%", "forecast"], ascending=[False, True]).head(20))
