# app/streamlit_app.py

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Advertising Sales Prediction",
    layout="wide",
    page_icon="📊"
)

# -----------------------------
# Custom CSS
# -----------------------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(to right, #0F2027, #203A43, #2C5364);
    color: white;
}
.title {
    font-size: 42px;
    font-weight: bold;
    text-align: center;
    color: #00F5FF;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="title">📊 Advertising Sales Prediction System</div>', unsafe_allow_html=True)
st.markdown("### Deployment-Ready Multiple Linear Regression App")

# -----------------------------
# Load & Cache Data
# -----------------------------
@st.cache_data
def load_data():
    return pd.read_csv("data/advertising.csv")

df = load_data()

# -----------------------------
# Train & Cache Model
# -----------------------------
@st.cache_resource
def train_full_model():
    X = df[['TV', 'Radio', 'Newspaper']]
    y = df['Sales']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LinearRegression()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    return model, mse, rmse, r2, X_test, y_test, predictions

model, mse, rmse, r2, X_test, y_test, predictions = train_full_model()

# -----------------------------
# Sidebar Navigation
# -----------------------------
st.sidebar.title("Navigation")
section = st.sidebar.radio(
    "Select Section",
    ["Data Overview", "Model Performance", "Visualizations", "Predict Sales"]
)

# ==============================
# DATA OVERVIEW
# ==============================
if section == "Data Overview":

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    st.subheader("Statistical Summary")
    st.write(df.describe())

# ==============================
# MODEL PERFORMANCE
# ==============================
elif section == "Model Performance":

    col1, col2, col3 = st.columns(3)
    col1.metric("MSE", f"{mse:.3f}")
    col2.metric("RMSE", f"{rmse:.3f}")
    col3.metric("R² Score", f"{r2:.3f}")

    intercept = model.intercept_
    coeffs = model.coef_

    st.subheader("Regression Equation")
    st.code(
        f"Sales = {intercept:.3f} "
        f"+ {coeffs[0]:.3f}(TV) "
        f"+ {coeffs[1]:.3f}(Radio) "
        f"+ {coeffs[2]:.3f}(Newspaper)"
    )

# ==============================
# VISUALIZATIONS
# ==============================
elif section == "Visualizations":

    st.subheader("Actual vs Predicted")

    fig1, ax1 = plt.subplots()
    ax1.scatter(y_test, predictions)
    ax1.plot([y_test.min(), y_test.max()],
             [y_test.min(), y_test.max()])
    ax1.set_xlabel("Actual Sales")
    ax1.set_ylabel("Predicted Sales")
    st.pyplot(fig1)

    st.subheader("3D Plot: TV & Radio vs Sales")

    fig2 = plt.figure()
    ax2 = fig2.add_subplot(111, projection='3d')
    ax2.scatter(df['TV'], df['Radio'], df['Sales'])
    ax2.set_xlabel("TV")
    ax2.set_ylabel("Radio")
    ax2.set_zlabel("Sales")
    st.pyplot(fig2)

# ==============================
# PREDICTION
# ==============================
elif section == "Predict Sales":

    st.subheader("Enter Advertising Budgets")

    tv = st.slider("TV Budget", 0, 300, 150)
    radio = st.slider("Radio Budget", 0, 50, 25)
    newspaper = st.slider("Newspaper Budget", 0, 100, 20)

    if st.button("Predict"):

        input_df = pd.DataFrame(
            [[tv, radio, newspaper]],
            columns=['TV', 'Radio', 'Newspaper']
        )

        prediction = model.predict(input_df)

        st.success(f"Predicted Sales: {prediction[0]:.2f}")