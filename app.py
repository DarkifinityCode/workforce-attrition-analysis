from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


# -----------------------------------------------------------------------------
# 1. APP SETTINGS AND DATA LOCATION
# -----------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
DATA_FILE = DATA_DIR / "cleaned_dataset_for_tableau.csv"

st.set_page_config(
    page_title="Workforce Attrition | Palo Alto Networks Project",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# -----------------------------------------------------------------------------
# 2. DATA LOADING AND CLEANING
# -----------------------------------------------------------------------------
REQUIRED_COLUMNS = [
    "Attrition",
    "Department",
    "JobRole",
    "Age",
    "Gender",
    "MaritalStatus",
    "EducationField",
    "YearsAtCompany",
    "TotalWorkingYears",
    "OverTime",
    "BusinessTravel",
    "DistanceFromHome",
    "JobSatisfaction",
    "EnvironmentSatisfaction",
    "WorkLifeBalance",
]


def normalize_attrition(series: pd.Series) -> pd.Series:
    """Convert common binary/text attrition values to 1=Left and 0=Retained."""
    text_values = series.astype("string").str.strip().str.lower()
    mapping = {
        "1": 1,
        "yes": 1,
        "true": 1,
        "left": 1,
        "attrition": 1,
        "0": 0,
        "no": 0,
        "false": 0,
        "retained": 0,
        "stayed": 0,
    }
    mapped = text_values.map(mapping)
    numeric = pd.to_numeric(series, errors="coerce")
    result = mapped.where(mapped.notna(), numeric)

    invalid = result.isna() | ~result.isin([0, 1])
    if invalid.any():
        examples = series[invalid].astype(str).head(5).tolist()
        raise ValueError(
            "The Attrition column must contain only 0/1, Yes/No, or Left/Retained. "
            f"Unrecognized examples: {examples}"
        )
    return result.astype(int)


@st.cache_data(show_spinner="Loading and checking the cleaned employee dataset...")
def load_data(file_path: str) -> pd.DataFrame:
    """Load the Colab CSV, validate core fields, and create display features."""
    data = pd.read_csv(file_path, low_memory=False)
    data.columns = [str(column).strip() for column in data.columns]

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing_columns:
        raise ValueError(
            "The dataset is missing required columns: " + ", ".join(missing_columns)
        )

    data["Attrition"] = normalize_attrition(data["Attrition"])

    numeric_columns = [
        "Age",
        "YearsAtCompany",
        "TotalWorkingYears",
        "DistanceFromHome",
        "JobSatisfaction",
        "EnvironmentSatisfaction",
        "WorkLifeBalance",
    ]
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    categorical_columns = [
        "Department",
        "JobRole",
        "Gender",
        "MaritalStatus",
        "EducationField",
        "OverTime",
        "BusinessTravel",
    ]
    for column in categorical_columns:
        data[column] = data[column].astype("string").str.strip().fillna("Unknown")
        data[column] = data[column].replace({"": "Unknown", "<NA>": "Unknown"})

    # Human-readable labels for the charts.
    travel_labels = {
        "Travel_Rarely": "Travel Rarely",
        "Travel_Frequently": "Travel Frequently",
        "Non-Travel": "Non-Travel",
    }
    data["BusinessTravel_Display"] = data["BusinessTravel"].replace(travel_labels)
    data["Attrition_Status"] = data["Attrition"].map({1: "Left", 0: "Retained"})

    # Tenure bands are based on YearsAtCompany, not total career experience.
    data["TenureBand"] = pd.cut(
        data["YearsAtCompany"],
        bins=[-0.001, 2, 5, 10, np.inf],
        labels=["Early (0–2 years)", "Developing (3–5 years)", "Established (6–10 years)", "Long tenure (11+ years)"],
        include_lowest=True,
    )

    data["CareerExperienceBand"] = pd.cut(
        data["TotalWorkingYears"],
        bins=[-0.001, 5, 10, 20, np.inf],
        labels=["0–5 years", "6–10 years", "11–20 years", "21+ years"],
        include_lowest=True,
    )

    data["CommuteDistanceBand"] = pd.cut(
        data["DistanceFromHome"],
        bins=[-0.001, 5, 10, 20, np.inf],
        labels=["0–5", "6–10", "11–20", "21+"],
        include_lowest=True,
    )

    data["AgeBand"] = pd.cut(
        data["Age"],
        bins=[0, 24, 34, 44, 54, np.inf],
        labels=["18–24", "25–34", "35–44", "45–54", "55+"],
        include_lowest=True,
    )

    overtime_yes = data["OverTime"].astype("string").str.lower().isin(["yes", "true", "1"])
    frequent_travel = data["BusinessTravel"].astype("string").str.lower().isin(
        ["travel_frequently", "travel frequently"]
    )
    data["WorkloadExposure"] = np.where(
        overtime_yes | frequent_travel,
        "Higher exposure",
        "Lower exposure",
    )

    return data


# -----------------------------------------------------------------------------
# 3. REUSABLE CALCULATION AND CHART FUNCTIONS
# -----------------------------------------------------------------------------
def summary_by(data: pd.DataFrame, column: str) -> pd.DataFrame:
    """Return employee count, exits, and attrition rate for a category."""
    if data.empty:
        return pd.DataFrame(columns=[column, "Employees", "Exits", "Attrition Rate"])

    result = (
        data.groupby(column, dropna=False, observed=False)
        .agg(Employees=("Attrition", "size"), Exits=("Attrition", "sum"))
        .reset_index()
    )
    result["Attrition Rate"] = result["Exits"] / result["Employees"]
    return result


def make_rate_chart(data: pd.DataFrame, category: str, title: str):
    result = summary_by(data, category).sort_values("Attrition Rate", ascending=False)
    fig = px.bar(
        result,
        x=category,
        y="Attrition Rate",
        color="Attrition Rate",
        color_continuous_scale="Reds",
        text="Attrition Rate",
        hover_data={"Employees": True, "Exits": True, "Attrition Rate": ":.1%"},
        title=title,
    )
    fig.update_traces(texttemplate="%{text:.1%}", textposition="outside", cliponaxis=False)
    fig.update_yaxes(tickformat=".0%", rangemode="tozero", title="Attrition rate")
    fig.update_xaxes(title=None)
    fig.update_layout(coloraxis_showscale=False, margin=dict(t=60, b=20))
    return fig, result


def make_count_chart(data: pd.DataFrame, category: str, title: str):
    result = summary_by(data, category).sort_values("Exits", ascending=False)
    fig = px.bar(
        result,
        x=category,
        y="Exits",
        color="Exits",
        color_continuous_scale="Blues",
        text="Exits",
        hover_data={"Employees": True, "Attrition Rate": ":.1%"},
        title=title,
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_yaxes(title="Number of exits", rangemode="tozero")
    fig.update_xaxes(title=None)
    fig.update_layout(coloraxis_showscale=False, margin=dict(t=60, b=20))
    return fig, result


def workload_index(data: pd.DataFrame) -> tuple[float, float, float]:
    """Return high-exposure attrition rate, overall rate, and relative index."""
    if data.empty:
        return 0.0, 0.0, 0.0

    overall_rate = float(data["Attrition"].mean())
    exposed = data[data["WorkloadExposure"] == "Higher exposure"]
    exposed_rate = float(exposed["Attrition"].mean()) if not exposed.empty else 0.0
    index = (exposed_rate / overall_rate * 100) if overall_rate > 0 else 0.0
    return exposed_rate, overall_rate, index


def format_rate_table(table: pd.DataFrame) -> pd.DataFrame:
    result = table.copy()
    if "Attrition Rate" in result.columns:
        result["Attrition Rate"] = result["Attrition Rate"].map(lambda value: f"{value:.1%}")
    return result


# -----------------------------------------------------------------------------
# 4. HEADER AND SIDEBAR FILTERS
# -----------------------------------------------------------------------------
st.title("Workforce Attrition Patterns and Risk Hotspot Analysis")
st.caption("Interactive Streamlit dashboard | Employee attrition project")

if not DATA_FILE.exists():
    st.error("The cleaned Colab dataset was not found.")
    st.markdown(
        """
        **Do this before running the dashboard:**

        1. Open the ZIP file you downloaded from Google Colab.
        2. Find `cleaned_dataset_for_tableau.csv`.
        3. Copy that CSV into this app's `data` folder.
        4. Make sure the file is named exactly `cleaned_dataset_for_tableau.csv`.
        5. Run the app again.

        Expected location: `Workforce_Attrition_Streamlit/data/cleaned_dataset_for_tableau.csv`
        """
    )
    st.stop()

try:
    df = load_data(str(DATA_FILE))
except Exception as error:
    st.error(f"The dataset could not be loaded: {error}")
    st.info(
        "Check that you copied the Colab `cleaned_dataset_for_tableau.csv` file "
        "and that its column names have not been changed."
    )
    st.stop()

with st.sidebar:
    st.header("Dashboard navigation")
    page = st.radio(
        "Choose a section",
        [
            "1. Attrition Overview",
            "2. Department & Role",
            "3. Demographic Explorer",
            "4. Tenure & Workload",
        ],
    )

    st.divider()
    st.header("Dashboard filters")

    department_options = sorted(df["Department"].dropna().unique().tolist())
    selected_departments = st.multiselect(
        "Department",
        options=department_options,
        default=department_options,
    )

    role_pool = df[df["Department"].isin(selected_departments)] if selected_departments else df.iloc[0:0]
    role_options = sorted(role_pool["JobRole"].dropna().unique().tolist())
    selected_roles = st.multiselect(
        "Job role",
        options=role_options,
        default=role_options,
    )

    tenure_min = int(df["YearsAtCompany"].min())
    tenure_max = int(df["YearsAtCompany"].max())
    if tenure_min < tenure_max:
        tenure_range = st.slider(
            "Years at company",
            min_value=tenure_min,
            max_value=tenure_max,
            value=(tenure_min, tenure_max),
        )
    else:
        tenure_range = (tenure_min, tenure_max)
        st.caption(f"Years at company: {tenure_min}")

    overtime_options = ["All"] + sorted(df["OverTime"].dropna().unique().tolist())
    selected_overtime = st.selectbox("Overtime", overtime_options, index=0)

    travel_options = ["All"] + sorted(df["BusinessTravel_Display"].dropna().unique().tolist())
    selected_travel = st.selectbox("Business travel", travel_options, index=0)

    st.divider()
    st.caption("Filters apply to all four dashboard sections.")

filtered = df.copy()
if selected_departments:
    filtered = filtered[filtered["Department"].isin(selected_departments)]
else:
    filtered = filtered.iloc[0:0]

if selected_roles:
    filtered = filtered[filtered["JobRole"].isin(selected_roles)]
else:
    filtered = filtered.iloc[0:0]

filtered = filtered[
    filtered["YearsAtCompany"].between(tenure_range[0], tenure_range[1], inclusive="both")
]
if selected_overtime != "All":
    filtered = filtered[filtered["OverTime"] == selected_overtime]
if selected_travel != "All":
    filtered = filtered[filtered["BusinessTravel_Display"] == selected_travel]

if filtered.empty:
    st.warning("No employees match the selected filters. Change one or more filters in the sidebar.")
    st.stop()

st.caption(
    f"Showing **{len(filtered):,}** of **{len(df):,}** employee records "
    f"({len(filtered) / len(df):.1%} of the dataset)."
)

# Core metrics are recalculated from the currently filtered employee records.
total_employees = len(filtered)
exit_count = int(filtered["Attrition"].sum())
retained_count = total_employees - exit_count
attrition_rate = exit_count / total_employees if total_employees else 0.0
retention_rate = retained_count / total_employees if total_employees else 0.0
exposed_rate, _, exposure_index = workload_index(filtered)


# -----------------------------------------------------------------------------
# 5. PAGE 1: ATTRITION OVERVIEW
# -----------------------------------------------------------------------------
if page == "1. Attrition Overview":
    st.subheader("Attrition overview")
    early_tenure = filtered[filtered["YearsAtCompany"] <= 2]
    early_tenure_rate = float(early_tenure["Attrition"].mean()) if not early_tenure.empty else 0.0

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Employees", f"{total_employees:,}")
    c2.metric("Employees who left", f"{exit_count:,}")
    c3.metric("Overall attrition", f"{attrition_rate:.1%}")
    c4.metric("Early-tenure attrition (≤2 yrs)", f"{early_tenure_rate:.1%}", delta=f"{len(early_tenure):,} employees")
    c5.metric("Retention rate", f"{retention_rate:.1%}")
    c6.metric("Workload attrition index", f"{exposure_index:.0f}")

    st.caption(
        "Workload index = (attrition rate among employees with overtime OR frequent business travel) "
        "÷ (overall attrition rate) × 100. A value of 100 equals the overall rate. "
        "This is a descriptive comparison, not a causal or predictive risk score."
    )

    left, right = st.columns(2)
    with left:
        status_counts = (
            filtered["Attrition_Status"].value_counts()
            .rename_axis("Status")
            .reset_index(name="Employees")
        )
        pie = px.pie(
            status_counts,
            names="Status",
            values="Employees",
            hole=0.55,
            title="Employee status distribution",
        )
        pie.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(pie, use_container_width=True)

    with right:
        dept_fig, _ = make_rate_chart(filtered, "Department", "Attrition rate by department")
        st.plotly_chart(dept_fig, use_container_width=True)

    left2, right2 = st.columns(2)
    with left2:
        age_fig, _ = make_rate_chart(filtered, "AgeBand", "Attrition rate by age group")
        st.plotly_chart(age_fig, use_container_width=True)
    with right2:
        role_fig, _ = make_count_chart(filtered, "JobRole", "Number of exits by job role")
        st.plotly_chart(role_fig, use_container_width=True)

    st.markdown("#### Quick summary")
    if attrition_rate > 0:
        st.write(
            f"Within the currently selected records, **{exit_count:,} of {total_employees:,} employees** "
            f"left, giving an attrition rate of **{attrition_rate:.1%}**. "
            f"The workload-exposed group has an attrition rate of **{exposed_rate:.1%}**."
        )
    else:
        st.write("No exits are recorded in the currently selected employee records.")


# -----------------------------------------------------------------------------
# 6. PAGE 2: DEPARTMENT AND ROLE
# -----------------------------------------------------------------------------
elif page == "2. Department & Role":
    st.subheader("Department and job-role analysis")
    left, right = st.columns(2)
    with left:
        fig, dept_table = make_rate_chart(filtered, "Department", "Attrition rate by department")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(format_rate_table(dept_table), use_container_width=True, hide_index=True)

    with right:
        fig, role_table = make_rate_chart(filtered, "JobRole", "Attrition rate by job role")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(format_rate_table(role_table), use_container_width=True, hide_index=True)

    st.markdown("#### Department × job-role attrition heatmap")
    pivot = filtered.pivot_table(
        index="Department",
        columns="JobRole",
        values="Attrition",
        aggfunc="mean",
        observed=False,
    )
    if not pivot.empty:
        heatmap = px.imshow(
            pivot * 100,
            text_auto=".1f",
            aspect="auto",
            color_continuous_scale="Reds",
            labels={"x": "Job role", "y": "Department", "color": "Attrition rate (%)"},
            title="Attrition rate (%) by department and job role",
        )
        st.plotly_chart(heatmap, use_container_width=True)
    else:
        st.info("There is not enough data for the department-role heatmap under these filters.")

    st.caption("Cells with no employees in the filtered data are blank; percentages are calculated within each department-role group.")


# -----------------------------------------------------------------------------
# 7. PAGE 3: DEMOGRAPHIC EXPLORER
# -----------------------------------------------------------------------------
elif page == "3. Demographic Explorer":
    st.subheader("Demographic attrition explorer")
    left, right = st.columns(2)
    with left:
        fig, _ = make_rate_chart(filtered, "AgeBand", "Attrition rate by age group")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig, _ = make_rate_chart(filtered, "Gender", "Attrition rate by gender")
        st.plotly_chart(fig, use_container_width=True)

    left2, right2 = st.columns(2)
    with left2:
        fig, _ = make_rate_chart(filtered, "MaritalStatus", "Attrition rate by marital status")
        st.plotly_chart(fig, use_container_width=True)
    with right2:
        fig, _ = make_rate_chart(filtered, "EducationField", "Attrition rate by education field")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Satisfaction indicators")
    satisfaction_column = st.selectbox(
        "Choose a satisfaction or work indicator",
        ["JobSatisfaction", "EnvironmentSatisfaction", "WorkLifeBalance"],
        format_func=lambda value: {
            "JobSatisfaction": "Job satisfaction",
            "EnvironmentSatisfaction": "Environment satisfaction",
            "WorkLifeBalance": "Work-life balance",
        }[value],
    )
    satisfaction_data = filtered.copy()
    satisfaction_data[satisfaction_column] = pd.to_numeric(
        satisfaction_data[satisfaction_column], errors="coerce"
    )
    satisfaction_data = satisfaction_data.dropna(subset=[satisfaction_column])
    satisfaction_summary = summary_by(satisfaction_data, satisfaction_column)
    satisfaction_summary[satisfaction_column] = satisfaction_summary[satisfaction_column].astype(str)
    satisfaction_chart = px.bar(
        satisfaction_summary,
        x=satisfaction_column,
        y="Attrition Rate",
        color="Attrition Rate",
        color_continuous_scale="Reds",
        text="Attrition Rate",
        hover_data={"Employees": True, "Exits": True, "Attrition Rate": ":.1%"},
        title="Attrition rate by selected indicator level",
    )
    satisfaction_chart.update_traces(texttemplate="%{text:.1%}", textposition="outside", cliponaxis=False)
    satisfaction_chart.update_yaxes(tickformat=".0%", title="Attrition rate")
    satisfaction_chart.update_xaxes(title="Level (1 = lowest, 4 = highest where applicable)")
    satisfaction_chart.update_layout(coloraxis_showscale=False)
    st.plotly_chart(satisfaction_chart, use_container_width=True)

    st.caption("Demographic differences are descriptive and should not be interpreted as evidence that a demographic characteristic causes attrition.")


# -----------------------------------------------------------------------------
# 8. PAGE 4: TENURE AND WORKLOAD
# -----------------------------------------------------------------------------
elif page == "4. Tenure & Workload":
    st.subheader("Tenure, career stage, and workload analysis")
    left, right = st.columns(2)
    with left:
        fig, _ = make_rate_chart(filtered, "TenureBand", "Attrition rate by tenure at the company")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig, _ = make_rate_chart(filtered, "CareerExperienceBand", "Attrition rate by total career experience")
        st.plotly_chart(fig, use_container_width=True)

    left2, right2 = st.columns(2)
    with left2:
        fig, _ = make_rate_chart(filtered, "OverTime", "Attrition rate by overtime status")
        st.plotly_chart(fig, use_container_width=True)
    with right2:
        fig, _ = make_rate_chart(filtered, "BusinessTravel_Display", "Attrition rate by business travel")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Commute distance")
    distance_fig, _ = make_rate_chart(filtered, "CommuteDistanceBand", "Attrition rate by distance from home")
    st.plotly_chart(distance_fig, use_container_width=True)

    st.markdown("#### Overtime × business travel")
    workload_pivot = filtered.pivot_table(
        index="OverTime",
        columns="BusinessTravel_Display",
        values="Attrition",
        aggfunc="mean",
        observed=False,
    )
    if not workload_pivot.empty:
        workload_heatmap = px.imshow(
            workload_pivot * 100,
            text_auto=".1f",
            aspect="auto",
            color_continuous_scale="Reds",
            labels={"x": "Business travel", "y": "Overtime", "color": "Attrition rate (%)"},
            title="Attrition rate (%) by overtime and travel category",
        )
        st.plotly_chart(workload_heatmap, use_container_width=True)

    st.markdown("#### Workload indicator details")
    high_exposure = filtered[filtered["WorkloadExposure"] == "Higher exposure"]
    lower_exposure = filtered[filtered["WorkloadExposure"] == "Lower exposure"]
    details = pd.DataFrame(
        [
            {
                "Group": "Higher exposure (overtime OR frequent travel)",
                "Employees": len(high_exposure),
                "Exits": int(high_exposure["Attrition"].sum()) if not high_exposure.empty else 0,
                "Attrition Rate": high_exposure["Attrition"].mean() if not high_exposure.empty else 0.0,
            },
            {
                "Group": "Lower exposure (neither condition)",
                "Employees": len(lower_exposure),
                "Exits": int(lower_exposure["Attrition"].sum()) if not lower_exposure.empty else 0,
                "Attrition Rate": lower_exposure["Attrition"].mean() if not lower_exposure.empty else 0.0,
            },
        ]
    )
    details["Attrition Rate"] = details["Attrition Rate"].map(lambda value: f"{value:.1%}")
    st.dataframe(details, use_container_width=True, hide_index=True)

    st.info(
        "For this project dashboard, an employee is classified as having higher workload exposure "
        "when OverTime is Yes OR BusinessTravel is Travel Frequently. Each employee is counted once. "
        "The index compares this group's attrition rate with the overall rate in the current filter selection. "
        "It is a transparent descriptive indicator, not a validated prediction or proof of causation."
    )


# -----------------------------------------------------------------------------
# 9. DATA NOTE (AVAILABLE ON EVERY PAGE)
# -----------------------------------------------------------------------------
st.divider()
st.caption(
    "Data note: this dashboard analyzes the employee attrition dataset supplied "
    "for the project. Its provenance as internal Palo Alto Networks employee "
    "data has not been independently verified. Results are descriptive and do "
    "not establish causation or individual-level predictive risk. This hosted "
    "version does not provide employee-level CSV downloads."
)
