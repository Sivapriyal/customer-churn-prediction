import streamlit as st
import pandas as pd
from pathlib import Path

st.set_page_config(
    page_title="Customer Churn Dashboard",
    layout="wide"
)

st.title("📊 Customer Churn Dashboard")
st.write("Telecom Customer Churn Prediction")

# Load report
report_path = Path(__file__).resolve().parent / "outputs" / "churn_report.csv"

if not report_path.exists():
    st.error("First run main.py to generate the report.")
    st.stop()

df = pd.read_csv(report_path, dtype={"customerID": str})

# Dashboard metrics
total = len(df)
high = (df["risk"] == "High").sum()
medium = (df["risk"] == "Medium").sum()
low = (df["risk"] == "Low").sum()

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Customers", total)
c2.metric("High Risk", high)
c3.metric("Medium Risk", medium)
c4.metric("Low Risk", low)

# Chart
st.subheader("Risk Distribution")

counts = df["risk"].value_counts().reindex(
    ["High", "Medium", "Low"], fill_value=0
)

st.bar_chart(counts)

# Filter
st.subheader("Customer Predictions")

risk = st.selectbox(
    "Select Risk Level",
    ["All", "High", "Medium", "Low"]
)

if risk == "All":
    filtered = df
else:
    filtered = df[df["risk"] == risk]

filtered = filtered.sort_values(
    "churn_probability", ascending=False
)

st.dataframe(filtered)

# Download
st.download_button(
    "Download CSV",
    data=filtered.to_csv(index=False).encode("utf-8"),
    file_name="filtered_churn_report.csv",
    mime="text/csv"
)