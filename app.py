import streamlit as st
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")


# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Gold Price Prediction Dashboard",
    page_icon="📈",
    layout="wide"
)

# -----------------------------
# Load Model
# -----------------------------
model = joblib.load("logistic_regression.pkl")

# Feature names for visualization
features = ["Open", "High", "Low", "Volume", "Year", "Month", "Day"]

# -----------------------------
# Title & Description
# -----------------------------
st.title("📈 Gold Price Prediction Dashboard")
st.write(
    "Use this tool to estimate whether the gold price is more likely to "
    "increase or decrease based on recent market information."
)

st.sidebar.header("Enter market information")

# -----------------------------
# Sidebar Inputs
# -----------------------------
open_price = st.sidebar.number_input("Opening price", value=0.0)
high_price = st.sidebar.number_input("Highest price", value=0.0)
low_price = st.sidebar.number_input("Lowest price", value=0.0)
volume = st.sidebar.number_input("Trading volume", value=0.0)

year = st.sidebar.number_input("Year", min_value=2000, max_value=2100, value=2024)
month = st.sidebar.number_input("Month (1–12)", min_value=1, max_value=12, value=1)
day = st.sidebar.number_input("Day (1–31)", min_value=1, max_value=31, value=1)

# -----------------------------
# Prediction
# -----------------------------
if st.sidebar.button("Predict Gold Trend"):

    # Model expects only price/volume features
    model_input = np.array([[open_price, high_price, low_price, volume]])

    prediction = model.predict(model_input)

    col1, col2 = st.columns(2)

    # -----------------------------
    # Prediction Result
    # -----------------------------
    with col1:

        st.subheader("Prediction Result")

        if prediction[0] == 1:
            st.success("Gold Price Likely to Increase 📈")
        else:
            st.error("Gold Price Likely to Decrease 📉")

    # -----------------------------
    # Feature Bar Chart
    # -----------------------------
    with col2:

        st.subheader("Input features")

        values = [open_price, high_price, low_price,
                  volume, year, month, day]

        fig, ax = plt.subplots()

        ax.bar(features, values)

        ax.set_xlabel("Features")
        ax.set_ylabel("Values")
        ax.set_title("Input feature values")

        plt.xticks(rotation=45)

        st.pyplot(fig)

    # -----------------------------
    # Trend Line Chart
    # -----------------------------
    st.subheader("Feature Trend")

    fig2, ax2 = plt.subplots()

    ax2.plot(features, values, marker="o")

    ax2.set_title("Input feature trend")
    ax2.set_xlabel("Features")
    ax2.set_ylabel("Values")

    st.pyplot(fig2)

    # -----------------------------
    # Data Table
    # -----------------------------
    st.subheader("Input Data")

    df = pd.DataFrame([values], columns=features)

    st.dataframe(df)

    # -----------------------------
    # Pie Chart
    # -----------------------------
    st.subheader("Prediction Visualization")

    labels = ["Decrease", "Increase"]
    sizes = [1 - prediction[0], prediction[0]]

    fig3, ax3 = plt.subplots()

    ax3.pie(sizes, labels=labels, autopct="%1.1f%%")

    st.pyplot(fig3)