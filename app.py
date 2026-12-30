import os
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Student Support Analytics",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for a clean, modern, high-contrast academic dashboard & login screen
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .hero-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
        color: #f8fafc;
        padding: 1.5rem 2rem;
        border-radius: 14px;
        margin-bottom: 1.25rem;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.15);
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 0.95rem;
        color: #cbd5e1;
        margin: 0;
    }
    .badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.14);
        color: #e2e8f0;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 0.45rem;
        margin-top: 0.75rem;
    }
    div[data-testid="stMetric"] {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 0.9rem 1.1rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    .status-pill-risk {
        background: #fee2e2;
        color: #991b1b;
        padding: 0.45rem 0.9rem;
        border-radius: 8px;
        font-weight: 600;
        border: 1px solid #fecaca;
    }
    .status-pill-safe {
        background: #dcfce7;
        color: #166534;
        padding: 0.45rem 0.9rem;
        border-radius: 8px;
        font-weight: 600;
        border: 1px solid #bbf7d0;
    }
    .disclaimer-box {
        background: #fffbeb;
        border-left: 4px solid #f59e0b;
        color: #78350f;
        padding: 0.75rem 1rem;
        border-radius: 6px;
        font-size: 0.88rem;
        margin-bottom: 1.2rem;
    }
    .login-header {
        text-align: center;
        padding: 1.5rem 1rem 1rem 1rem;
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
        color: #f8fafc;
        border-radius: 14px;
        margin-bottom: 1.25rem;
    }
    .login-header h2 {
        margin: 0 0 0.3rem 0;
        font-size: 1.6rem;
    }
    .login-header p {
        margin: 0;
        color: #cbd5e1;
        font-size: 0.92rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Demo credentials for the 4 institutional roles
DEMO_USERS = {
    "faculty@college.edu": {
        "password": "faculty123",
        "role": "Faculty Member",
        "name": "Dr. Priya Nair",
    },
    "coordinator@college.edu": {
        "password": "coord123",
        "role": "Academic Coordinator",
        "name": "Prof. Arjun Menon",
    },
    "support@college.edu": {
        "password": "support123",
        "role": "Student-Support Team",
        "name": "Ms. Kavya Rao",
    },
    "admin@college.edu": {
        "password": "admin123",
        "role": "Institutional Administrator",
        "name": "Dr. Rajesh Kumar",
    },
}

FEATURES = [
    "attendance_pct",
    "study_hours_week",
    "internal_marks_pct",
    "assignment_completion_pct",
    "previous_grade_pct",
]

SUPPORT_LOG_FILE = "support_actions_log.csv"


@st.cache_resource
def load_models():
    reg_model = joblib.load("models/reg_pipeline.pkl")
    clf_path = (
        "models/clf_pipeline_tuned.pkl"
        if os.path.exists("models/clf_pipeline_tuned.pkl")
        else "models/clf_pipeline.pkl"
    )
    clf_model = joblib.load(clf_path)
    return reg_model, clf_model


@st.cache_data
def load_data():
    df = pd.read_csv("02_student_performance.csv")
    df["student_id_anon"] = df["student_record_id"].apply(lambda x: f"STU-{int(x):04d}")
    df["academic_avg"] = (
        df["internal_marks_pct"] + df["previous_grade_pct"] + df["assignment_completion_pct"]
    ) / 3.0
    return df


def load_support_log():
    if os.path.exists(SUPPORT_LOG_FILE):
        return pd.read_csv(SUPPORT_LOG_FILE)
    return pd.DataFrame(
        columns=["timestamp", "student_id_anon", "faculty_action", "notes", "logged_by"]
    )


def save_support_action(student_id_anon, action, notes, logged_by):
    log_df = load_support_log()
    new_row = pd.DataFrame(
        [
            {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "student_id_anon": student_id_anon,
                "faculty_action": action,
                "notes": notes.strip(),
                "logged_by": logged_by.strip() or "Faculty",
            }
        ]
    )
    updated = pd.concat([log_df, new_row], ignore_index=True)
    updated.to_csv(SUPPORT_LOG_FILE, index=False)


def render_login_page():
    _, center, _ = st.columns([1, 1.4, 1])
    with center:
        st.markdown(
            """
            <div class="login-header">
                <h2>🎓 Student Support Analytics</h2>
                <p>Institutional Sign-In Portal · Pre-Exam Early Warning System</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.form("login_form"):
            email = st.text_input("Institutional Email ID", placeholder="e.g. faculty@college.edu").strip().lower()
            password = st.text_input("Password", type="password", placeholder="Enter password")
            submit = st.form_submit_button("Sign In", type="primary", use_container_width=True)

            if submit:
                user = DEMO_USERS.get(email)
                if user and user["password"] == password:
                    st.session_state["logged_in"] = True
                    st.session_state["user_email"] = email
                    st.session_state["user_role"] = user["role"]
                    st.session_state["user_name"] = user["name"]
                    st.rerun()
                else:
                    st.error("Invalid email ID or password. Please use one of the sample credentials below.")

        with st.expander("🔑 Sample Login Credentials (for Demo)", expanded=True):
            st.markdown(
                """
| Role | Sample Email ID | Password |
| :--- | :--- | :--- |
| **Faculty Member** | `faculty@college.edu` | `faculty123` |
| **Academic Coordinator** | `coordinator@college.edu` | `coord123` |
| **Student-Support Team** | `support@college.edu` | `support123` |
| **Institutional Administrator** | `admin@college.edu` | `admin123` |
                """
            )
            st.caption("These are synthetic demo credentials for local presentation only.")


def main():
    if not st.session_state.get("logged_in", False):
        render_login_page()
        return

    user_name = st.session_state.get("user_name", "User")
    user_role = st.session_state.get("user_role", "Faculty Member")
    user_email = st.session_state.get("user_email", "")

    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-title">🎓 Student Academic Performance &amp; Support Dashboard</div>
            <p class="hero-subtitle">
                Pre-exam early-warning analytics for faculty, academic coordinators, and student-support teams.
            </p>
            <span class="badge">Signed in as: {user_name} ({user_role})</span>
            <span class="badge">Regression: Linear Regression</span>
            <span class="badge">Classification: Logistic Regression (Balanced)</span>
            <span class="badge">Synthetic Dataset · n = 3,500</span>
        </div>
        <div class="disclaimer-box">
            <strong>Responsible Use Notice:</strong> Predictions are generated from synthetic starter data
            (<code>02_student_performance.csv</code>) to support educator judgement only. Never use model
            outputs to permanently label students or automate academic progression decisions.
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        reg_model, clf_model = load_models()
        df = load_data()
    except FileNotFoundError as exc:
        st.error(
            f"Missing model file: {exc}. Run `python train.py` in PowerShell first to generate `models/`."
        )
        st.stop()

    with st.sidebar:
        st.markdown(f"### 👤 {user_name}")
        st.caption(f"**Role:** {user_role}")
        st.caption(f"**Email:** `{user_email}`")
        if st.button("🚪 Sign Out", use_container_width=True):
            for key in ["logged_in", "user_email", "user_role", "user_name"]:
                st.session_state.pop(key, None)
            st.rerun()

        st.divider()
        st.markdown("### ⚙️ Faculty Controls")
        threshold = st.slider(
            "Support Flag Threshold",
            min_value=0.30,
            max_value=0.75,
            value=0.50,
            step=0.05,
            help="Lower values catch more students needing support (higher recall) with more false alarms.",
        )
        st.caption(f"Students with probability ≥ **{threshold:.2f}** are flagged for review.")
        st.divider()
        st.markdown("### 🔍 Filter Cohort")
        att_range = st.slider("Attendance (%)", 45.0, 100.0, (45.0, 100.0))
        marks_range = st.slider("Internal Marks (%)", 20.0, 100.0, (20.0, 100.0))
        support_filter = st.selectbox(
            "Predicted Support Status",
            ["All Students", "Flagged for Support", "Not Flagged"],
        )
        st.divider()
        st.markdown("### 📌 Model Summary")
        st.caption("**Linear Reg (Test):** MAE `6.39` · RMSE `8.02` · R² `0.611`")
        st.caption("**Logistic Reg (Test):** Recall `84.4%` · F1 `0.612` · ROC-AUC `0.896`")

    probs_all = clf_model.predict_proba(df[FEATURES])[:, 1]
    preds_all = (probs_all >= threshold).astype(int)
    score_preds_all = np.clip(reg_model.predict(df[FEATURES]), 0.0, 100.0)

    df_view = df.copy()
    df_view["pred_final_score"] = np.round(score_preds_all, 1)
    df_view["support_prob"] = np.round(probs_all, 3)
    df_view["pred_needs_support"] = preds_all
    df_view["status_label"] = df_view["pred_needs_support"].map(
        {0: "Not Flagged", 1: "Needs Support"}
    )

    mask = (
        df_view["attendance_pct"].between(att_range[0], att_range[1])
        & df_view["internal_marks_pct"].between(marks_range[0], marks_range[1])
    )
    if support_filter == "Flagged for Support":
        mask &= df_view["pred_needs_support"] == 1
    elif support_filter == "Not Flagged":
        mask &= df_view["pred_needs_support"] == 0
    filtered = df_view[mask]

    tab1, tab2, tab3 = st.tabs(
        ["📊 Cohort Overview", "🧑‍🎓 Individual Prediction", "📝 Faculty Support Log"]
    )

    with tab1:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Students in View", f"{len(filtered):,}")
        avg_score = f"{filtered['pred_final_score'].mean():.1f}" if len(filtered) else "—"
        c2.metric("Avg Predicted Score", avg_score)
        flagged_cnt = int(filtered["pred_needs_support"].sum()) if len(filtered) else 0
        flagged_pct = (flagged_cnt / len(filtered) * 100) if len(filtered) else 0.0
        c3.metric("Flagged for Support", f"{flagged_cnt:,}", f"{flagged_pct:.1f}% of cohort")
        c4.metric("Active Threshold", f"{threshold:.2f}")

        st.write("")
        col_a, col_b = st.columns(2)
        with col_a:
            fig_hist = px.histogram(
                filtered,
                x="pred_final_score",
                color="status_label",
                nbins=26,
                barmode="overlay",
                title="Predicted Final Score Distribution",
                labels={"pred_final_score": "Predicted Final Score", "status_label": "Status"},
                color_discrete_map={"Not Flagged": "#2563eb", "Needs Support": "#dc2626"},
                opacity=0.72,
                template="plotly_white",
            )
            fig_hist.update_layout(
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                margin=dict(l=20, r=20, t=55, b=20),
            )
            st.plotly_chart(fig_hist, use_container_width=True)

        with col_b:
            sample_df = filtered.head(1000)
            fig_scatter = px.scatter(
                sample_df,
                x="internal_marks_pct",
                y="pred_final_score",
                color="support_prob",
                color_continuous_scale="RdYlBu_r",
                title="Internal Marks vs Predicted Score",
                labels={
                    "internal_marks_pct": "Internal Marks (%)",
                    "pred_final_score": "Predicted Final Score",
                    "support_prob": "Risk Prob",
                },
                hover_data=["student_id_anon", "attendance_pct", "study_hours_week"],
                template="plotly_white",
            )
            fig_scatter.update_traces(marker=dict(size=7, opacity=0.75))
            fig_scatter.update_layout(margin=dict(l=20, r=20, t=55, b=20))
            st.plotly_chart(fig_scatter, use_container_width=True)

        st.markdown("#### Anonymised Student Priority Queue (Top 100)")
        display_cols = [
            "student_id_anon",
            "attendance_pct",
            "study_hours_week",
            "internal_marks_pct",
            "assignment_completion_pct",
            "previous_grade_pct",
            "pred_final_score",
            "support_prob",
            "status_label",
        ]
        table_df = (
            filtered[display_cols]
            .sort_values("support_prob", ascending=False)
            .head(100)
            .rename(
                columns={
                    "student_id_anon": "Student ID",
                    "attendance_pct": "Attendance %",
                    "study_hours_week": "Study Hrs/Wk",
                    "internal_marks_pct": "Internal Marks %",
                    "assignment_completion_pct": "Assignments %",
                    "previous_grade_pct": "Prev Grade %",
                    "pred_final_score": "Pred Score",
                    "support_prob": "Support Prob",
                    "status_label": "Status",
                }
            )
        )
        st.dataframe(
            table_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Support Prob": st.column_config.ProgressColumn(
                    "Support Prob",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.2f",
                ),
                "Pred Score": st.column_config.NumberColumn("Pred Score", format="%.1f"),
            },
        )

    with tab2:
        left_col, right_col = st.columns([1.05, 1.15], gap="large")
        with left_col:
            st.markdown("#### Student Pre-Exam Indicators")
            mode = st.radio(
                "Input Mode",
                ["Manual Entry", "Load Anonymised Record"],
                horizontal=True,
            )

            if mode == "Load Anonymised Record":
                selected_id = st.selectbox(
                    "Select Anonymised Student ID",
                    df["student_id_anon"].head(250).tolist(),
                )
                row = df[df["student_id_anon"] == selected_id].iloc[0]
                def_att = float(row["attendance_pct"])
                def_study = float(row["study_hours_week"])
                def_int = float(row["internal_marks_pct"])
                def_assign = float(row["assignment_completion_pct"])
                def_prev = float(row["previous_grade_pct"])
                student_label = selected_id
            else:
                def_att, def_study, def_int, def_assign, def_prev = 68.0, 2.5, 52.0, 60.0, 55.0
                student_label = "Custom Student"

            with st.form("predict_form"):
                attendance_pct = st.slider("Attendance (%)", 0.0, 100.0, def_att, 0.5)
                internal_marks_pct = st.slider("Internal Marks (%)", 0.0, 100.0, def_int, 0.5)
                assignment_completion_pct = st.slider(
                    "Assignment Completion (%)", 0.0, 100.0, def_assign, 0.5
                )
                previous_grade_pct = st.slider("Previous Grade (%)", 0.0, 100.0, def_prev, 0.5)
                study_hours_week = st.slider("Study Hours / Week", 0.0, 20.0, min(def_study, 20.0), 0.5)
                st.form_submit_button("Generate Prediction", type="primary", use_container_width=True)

        with right_col:
            st.markdown("#### Prediction & Risk Assessment")
            sample = pd.DataFrame(
                [
                    {
                        "attendance_pct": attendance_pct,
                        "study_hours_week": study_hours_week,
                        "internal_marks_pct": internal_marks_pct,
                        "assignment_completion_pct": assignment_completion_pct,
                        "previous_grade_pct": previous_grade_pct,
                    }
                ]
            )
            pred_score = float(np.clip(reg_model.predict(sample)[0], 0.0, 100.0))
            support_prob = float(clf_model.predict_proba(sample)[0, 1])
            needs_support_flag = support_prob >= threshold

            r1, r2 = st.columns(2)
            r1.metric("Predicted Final Score", f"{pred_score:.1f} / 100")
            r2.metric("Support Probability", f"{support_prob * 100:.1f}%")

            if needs_support_flag:
                st.markdown(
                    f'<div class="status-pill-risk">⚠️ Flagged for Academic Support Review (Threshold ≥ {threshold:.2f})</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="status-pill-safe">✅ No Support Flag (Below Threshold {threshold:.2f})</div>',
                    unsafe_allow_html=True,
                )

            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=support_prob * 100,
                    number={"suffix": "%", "font": {"size": 36}},
                    title={"text": f"Support Probability — {student_label}", "font": {"size": 16}},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#dc2626" if needs_support_flag else "#16a34a"},
                        "steps": [
                            {"range": [0, 40], "color": "#dcfce7"},
                            {"range": [40, 70], "color": "#fef9c3"},
                            {"range": [70, 100], "color": "#fee2e2"},
                        ],
                        "threshold": {
                            "line": {"color": "#0f172a", "width": 4},
                            "thickness": 0.75,
                            "value": threshold * 100,
                        },
                    },
                )
            )
            fig_gauge.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=10))
            st.plotly_chart(fig_gauge, use_container_width=True)

            cohort_means = df[FEATURES].mean()
            comp_df = pd.DataFrame(
                {
                    "Indicator": ["Attendance", "Internal Marks", "Assignments", "Prev Grade"],
                    "Student": [
                        attendance_pct,
                        internal_marks_pct,
                        assignment_completion_pct,
                        previous_grade_pct,
                    ],
                    "Cohort Avg": [
                        cohort_means["attendance_pct"],
                        cohort_means["internal_marks_pct"],
                        cohort_means["assignment_completion_pct"],
                        cohort_means["previous_grade_pct"],
                    ],
                }
            )
            fig_bar = px.bar(
                comp_df.melt(id_vars="Indicator", var_name="Group", value_name="Score (%)"),
                x="Indicator",
                y="Score (%)",
                color="Group",
                barmode="group",
                title="Student vs. Cohort Average",
                color_discrete_map={"Student": "#1e3a8a", "Cohort Avg": "#94a3b8"},
                template="plotly_white",
            )
            fig_bar.update_layout(height=260, margin=dict(l=20, r=20, t=45, b=10))
            st.plotly_chart(fig_bar, use_container_width=True)

    with tab3:
        st.markdown("#### Log Educator Support Action (Separate from Model Predictions)")
        with st.form("log_form"):
            l1, l2 = st.columns(2)
            log_student = l1.selectbox("Anonymised Student ID", df["student_id_anon"].tolist())
            log_action = l2.selectbox(
                "Support Action Taken",
                [
                    "Scheduled 1-on-1 Mentoring",
                    "Extra Practice Assignments Shared",
                    "Peer Study Group Referral",
                    "Attendance Check-in",
                    "No Action Needed After Review",
                ],
            )
            log_faculty = st.text_input("Reviewed By (Role / Initials)", value=f"{user_name} ({user_role})")
            log_notes = st.text_area("Educator Notes (keep anonymised)")
            save_btn = st.form_submit_button("Save Support Action", type="primary")

        if save_btn:
            save_support_action(log_student, log_action, log_notes, log_faculty)
            st.success(f"Support action saved for **{log_student}**.")

        log_df = load_support_log()
        if len(log_df):
            st.markdown("#### Logged Support Actions")
            st.dataframe(log_df.iloc[::-1], use_container_width=True, hide_index=True)
        else:
            st.info("No educator support actions logged yet.")


if __name__ == "__main__":
    main()