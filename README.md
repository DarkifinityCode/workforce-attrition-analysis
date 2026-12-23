# Workforce Attrition Patterns and Risk Hotspot Analysis

Interactive Streamlit dashboard for an exploratory workforce attrition project.

## Project overview

The project examines how the attrition indicator varies across department, job role, demographic categories, company tenure, overtime and business-travel groups. The analysis is descriptive: it does not train a machine-learning classifier, assign individual employee risk scores, or establish causes of employee exits.

## Technology

- Python
- Pandas and NumPy
- Plotly Express
- Streamlit
- Google Colab for data preparation
- Tableau Public for visual exploration

## Dashboard modules

1. Attrition Overview
2. Department & Role
3. Demographic Explorer
4. Tenure & Workload

The dashboard supports filters for department, job role, years at company, overtime and business travel. Metrics are recalculated for the current filter selection.

## Run locally

1. Create a Python virtual environment.
2. Install the packages listed in `requirements.txt`.
3. Obtain an authorized copy of the prepared project dataset.
4. Place it at `data/cleaned_dataset_for_tableau.csv`.
5. Run `python -m streamlit run app.py`.

## Dataset availability and provenance

The prepared employee-level CSV is intentionally not included in this public source repository. To run the application, use only a copy that you are authorized to access and process. The dataset provided for the project has not been independently verified as proprietary or internal Palo Alto Networks employee data. The project title follows the assigned brief; all findings should be attributed to the supplied dataset.

## Interpretation

The workload exposure group is defined as employees with `OverTime = Yes` OR `BusinessTravel = Travel_Frequently`, with each record counted once. The workload attrition index compares that group's attrition proportion with the overall proportion and is descriptive, not a probability or causal estimate.

## Public-demo safeguard

This source version does not include an employee-level CSV download feature. Any public deployment should expose only the data and aggregate outputs that the project owner is authorized to share.
