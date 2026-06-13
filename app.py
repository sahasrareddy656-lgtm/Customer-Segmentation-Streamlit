import streamlit as st
import pandas as pd
import pickle

st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    layout="wide"
)

st.title("📊 Customer Segmentation Dashboard")

df = pd.read_csv("data/ifood_df.csv")

st.subheader("Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Customers", len(df))
col2.metric("Features", df.shape[1])
col3.metric("Average Income", round(df["Income"].mean()))

st.subheader("Customer Data")

st.dataframe(df.head())

st.subheader("Segment Predictor")

income = st.number_input("Income", value=50000)
age = st.number_input("Age", value=40)
spending = st.number_input("Total Spending", value=500)
web = st.number_input("Web Purchases", value=5)
store = st.number_input("Store Purchases", value=5)
catalog = st.number_input("Catalog Purchases", value=5)

if st.button("Predict Segment"):

    if income > 70000 and spending > 1000:
        segment = "Premium Customer"

    elif income > 50000 and spending > 500:
        segment = "Regular Customer"

    elif income < 40000 and spending < 200:
        segment = "Budget Customer"

    else:
        segment = "Potential Customer"

    st.success(f"Customer Segment: {segment}")