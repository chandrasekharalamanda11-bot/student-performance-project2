"""Student Academic Performance Prediction and Analysis System.
Run with:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import linalg as la
import ui
from data import COLUMNS, FEATURES, SUBJECTS, TARGET, sample_data

st.set_page_config(page_title="Student Performance System", layout="wide")

if "df" not in st.session_state:
    st.session_state.df = sample_data()


def clean(df):
    """Validate records: numeric values in 0-100, unique IDs, no missing features."""
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    df = df[COLUMNS].copy()
    df[FEATURES + [TARGET]] = df[FEATURES + [TARGET]].apply(pd.to_numeric, errors="coerce")
    if df[["Student_ID", "Name"] + FEATURES].isna().any().any():
        raise ValueError("ID, name and all marks/attendance fields are required.")
    values = df[FEATURES + [TARGET]]
    if ((values < 0) | (values > 100)).any().any():
        raise ValueError("All scores must be between 0 and 100.")
    df["Student_ID"] = df["Student_ID"].astype(str).str.strip()
    if df["Student_ID"].duplicated().any():
        raise ValueError("Student_ID must be unique.")
    return df.reset_index(drop=True)


def label(df):
    return df["Student_ID"] + " - " + df["Name"].astype(str)


ui.apply_style()
ui.header()
page = st.sidebar.radio("Menu", ["Data Entry", "Dashboard", "Subject Performance",
                                 "Compare Students", "Prediction Report",
                                 "Linear Algebra Explorer"])
df = st.session_state.df

# ------------------------------------------------------------------ DATA ENTRY
if page == "Data Entry":
    st.info("The app starts with made-up sample data. Upload your own CSV to replace it.")

    with st.form("add_student", clear_on_submit=True):
        st.subheader("Add a student")
        c1, c2 = st.columns(2)
        sid = c1.text_input("Student ID")
        name = c2.text_input("Name")
        cols = st.columns(3)
        row = {f: cols[i % 3].number_input(f, 0.0, 100.0, 60.0) for i, f in enumerate(FEATURES)}
        final = st.number_input("Final score (leave empty if unknown)", 0.0, 100.0, value=None)
        if st.form_submit_button("Add student"):
            if not sid.strip() or not name.strip():
                st.error("Enter both Student ID and Name.")
            else:
                new = pd.DataFrame([{"Student_ID": sid.strip(), "Name": name.strip(),
                                     **row, TARGET: final}])
                try:
                    st.session_state.df = clean(pd.concat([df, new], ignore_index=True))
                    st.success("Student added.")
                except ValueError as e:
                    st.error(str(e))

    upload = st.file_uploader("Upload CSV", type="csv")
    if upload is not None and st.button("Load this CSV"):
        try:
            st.session_state.df = clean(pd.read_csv(upload))
            st.success("CSV loaded.")
        except ValueError as e:
            st.error(str(e))

    st.subheader("Edit records")
    edited = st.data_editor(st.session_state.df, num_rows="dynamic", hide_index=True)
    if st.button("Save changes"):
        try:
            st.session_state.df = clean(edited)
            st.success("Saved.")
        except ValueError as e:
            st.error(str(e))
    st.download_button("Download data as CSV", st.session_state.df.to_csv(index=False),
                       "students.csv", "text/csv")
    st.stop()

if len(df) < 2:
    st.warning("Add at least 2 students.")
    st.stop()

X = la.to_matrix(df, FEATURES)

# ------------------------------------------------------------------- DASHBOARD
if page == "Dashboard":
    average = df[SUBJECTS].mean(axis=1)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Students", len(df))
    c2.metric("Average marks", f"{average.mean():.1f}")
    c3.metric("Average attendance", f"{df['Attendance'].mean():.1f}%")
    c4.metric("Attendance below 75%", int((df["Attendance"] < 75).sum()))

    c1, c2 = st.columns(2)
    c1.plotly_chart(px.histogram(x=average, nbins=15, labels={"x": "Average marks"},
                                 title="Distribution of marks"))
    c2.plotly_chart(px.histogram(df, x="Attendance", nbins=15, title="Distribution of attendance"))
    st.plotly_chart(px.scatter(df.assign(Average=average), x="Attendance", y="Average",
                               hover_name="Name", title="Attendance vs average marks"))
    st.subheader("Top 10 students")
    st.dataframe(df.assign(Average=average.round(1)).nlargest(10, "Average")
                 [["Student_ID", "Name", "Average", "Attendance"]], hide_index=True)

# --------------------------------------------------------- SUBJECT PERFORMANCE
elif page == "Subject Performance":
    means = df[SUBJECTS].mean()                      # mean of each column vector
    st.plotly_chart(px.bar(x=means.index, y=means.values, range_y=[0, 100],
                           labels={"x": "Subject", "y": "Average"}, title="Class average"))
    st.plotly_chart(px.box(df.melt(value_vars=SUBJECTS, var_name="Subject", value_name="Marks"),
                           x="Subject", y="Marks", title="Spread of marks"))
    st.plotly_chart(px.imshow(df[SUBJECTS].corr(), text_auto=".2f",
                              title="Correlation between subjects"))
    st.dataframe(pd.DataFrame({"Average": means.round(1), "Highest": df[SUBJECTS].max(),
                               "Lowest": df[SUBJECTS].min(),
                               "Below 40": (df[SUBJECTS] < 40).sum()}))

# ------------------------------------------------------------ COMPARE STUDENTS
elif page == "Compare Students":
    names = label(df)
    picked = st.multiselect("Choose students", names.tolist(), default=names.tolist()[:2])
    if picked:
        fig = go.Figure()
        for p in picked:
            values = df.loc[names == p, FEATURES].iloc[0].tolist()
            fig.add_trace(go.Scatterpolar(r=values + values[:1], theta=FEATURES + FEATURES[:1],
                                          name=p, fill="toself"))
        fig.update_layout(polar={"radialaxis": {"range": [0, 100]}})
        st.plotly_chart(fig)
        st.dataframe(df[names.isin(picked)], hide_index=True)
    if len(picked) == 2:
        a = df.loc[names == picked[0], FEATURES].to_numpy(float)[0]
        b = df.loc[names == picked[1], FEATURES].to_numpy(float)[0]
        cosine = a @ b / (np.linalg.norm(a) * np.linalg.norm(b) or 1)
        c1, c2 = st.columns(2)
        c1.metric("Distance between student vectors", f"{np.linalg.norm(a - b):.2f}")
        c2.metric("Cosine similarity", f"{cosine:.4f}")

# ----------------------------------------------------------- PREDICTION REPORT
elif page == "Prediction Report":
    known = df[TARGET].notna().to_numpy()
    if known.sum() < 15:
        st.warning("At least 15 students with a Final_Score are needed to train the model.")
        st.stop()
    y = df.loc[known, TARGET].to_numpy(float)

    # Honest accuracy check: train on 80%, test on the unseen 20%
    order = np.random.default_rng(0).permutation(len(y))
    cut = int(0.8 * len(y))
    train, test = order[:cut], order[cut:]
    Xk = X[known]
    pred = la.LinearModel().fit(Xk[train], y[train]).predict(Xk[test])
    mae = np.mean(np.abs(pred - y[test]))
    baseline = np.mean(np.abs(y[train].mean() - y[test]))
    total = np.sum((y[test] - y[test].mean()) ** 2)
    r2 = 1 - np.sum((y[test] - pred) ** 2) / total if total else float("nan")
    c1, c2, c3 = st.columns(3)
    c1.metric("Average error on test students", f"{mae:.2f} marks")
    c2.metric("Error if we just guess the class mean", f"{baseline:.2f} marks")
    c3.metric("R² score", f"{r2:.3f}")
    st.plotly_chart(px.scatter(x=y[test], y=pred, title="Actual vs predicted (test students)",
                               labels={"x": "Actual", "y": "Predicted"}))

    model = la.LinearModel().fit(Xk, y)              # final model uses all known results
    report = df[["Student_ID", "Name", "Attendance", TARGET]].copy()
    report["Predicted"] = model.predict(X).round(1)
    report["Status"] = np.select(
        [report["Predicted"] < 50, (report["Predicted"] < 60) | (report["Attendance"] < 75)],
        ["At risk", "Needs attention"], default="On track")

    only_unknown = st.checkbox("Show only students without a final result", value=bool((~known).any()))
    shown = report[~known] if only_unknown else report
    st.dataframe(shown, hide_index=True)
    st.download_button("Download report", shown.to_csv(index=False),
                       "prediction_report.csv", "text/csv")

# ----------------------------------------------------- LINEAR ALGEBRA EXPLORER
else:
    t1, t2, t3, t4, t5 = st.tabs(["Matrix & Basis", "Transformation", "Solving Ax = b",
                                  "Eigen Analysis", "SVD"])
    with t1:
        st.write(f"Data matrix shape: **{X.shape[0]} students × {X.shape[1]} features**")
        st.dataframe(pd.DataFrame(X, columns=FEATURES).head(10))
        basis = la.basis_columns(X)
        st.write(f"Rank (dimension of column space): **{len(basis)}**")
        st.write("Basis columns:", ", ".join(FEATURES[i] for i in basis))

    with t2:
        st.write("T maps each 9-dimensional student vector to 3 indices: "
                 "Academics, Coursework and Engagement.")
        T = np.zeros((3, len(FEATURES)))
        T[0, :5] = 1 / 5                                 # average of subjects
        T[1, [6, 7]] = 1 / 2                             # assignment, internal
        T[2, 5] = 1                                      # attendance
        st.dataframe(pd.DataFrame(T, columns=FEATURES,
                                  index=["Academics", "Coursework", "Engagement"]))
        rank, nullity = la.rank_nullity(T)
        st.success(f"Rank-Nullity: rank {rank} + nullity {nullity} = {T.shape[1]}")
        st.dataframe(pd.DataFrame(X @ T.T, index=label(df),
                                  columns=["Academics", "Coursework", "Engagement"]).round(1))

    with t3:
        known = df[TARGET].notna().to_numpy()
        if known.sum() < 15:
            st.warning("At least 15 final results are needed.")
        else:
            m = la.LinearModel().fit(X[known], df.loc[known, TARGET].to_numpy(float))
            seidel, iterations, converged = la.gauss_seidel(m.A, m.b)
            names = [(["Intercept"] + FEATURES)[i] for i in m.cols]
            st.write("Normal equations (XᵀX)w = Xᵀy, solved three ways:")
            st.dataframe(pd.DataFrame({"Gaussian elimination": m.w, "Gauss-Seidel": seidel,
                                       "NumPy": np.linalg.solve(m.A, m.b)}, index=names))
            st.write(f"Gauss-Seidel {'converged' if converged else 'did not converge'} "
                     f"after **{iterations}** iterations.")

    with t4:
        C, values, vectors = la.eigen_patterns(X)
        percent = 100 * values / values.sum()
        st.plotly_chart(px.bar(x=[f"PC{i + 1}" for i in range(len(values))], y=percent,
                               labels={"x": "Component", "y": "Variance explained (%)"}))
        st.write("Top 3 eigenvectors (a large absolute value means the feature matters more):")
        st.dataframe(pd.DataFrame(vectors[:, :3], index=FEATURES,
                                  columns=["PC1", "PC2", "PC3"]).round(3))
        st.write("Check of C·v = λ·v for the largest eigenvalue:",
                 bool(np.allclose(C @ vectors[:, 0], values[0] * vectors[:, 0])))

    with t5:
        max_k = min(X.shape)
        k = st.slider("Number of singular values to keep (k)", 1, max_k, min(2, max_k))
        coords, S, retained, error = la.svd_reduce(X, k)
        st.write(f"Information retained: **{retained:.1%}**, reconstruction error: **{error:.2f}**")
        st.plotly_chart(px.line(x=range(1, len(S) + 1), y=S, markers=True,
                                labels={"x": "Index", "y": "Singular value"}))
        two = la.svd_reduce(X, 2)[0]
        st.plotly_chart(px.scatter(x=two[:, 0], y=two[:, 1], hover_name=label(df),
                                   color=df["Attendance"], title="Students reduced to 2 dimensions",
                                   labels={"x": "Dimension 1", "y": "Dimension 2",
                                           "color": "Attendance"}))
