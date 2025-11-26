# streamlit_churn_app.py

import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

try:
    from xgboost import XGBClassifier
    xg_available = True
except:
    xg_available = False

st.set_page_config(page_title="Customer Churn Prediction", layout="wide")

# --------------------------------------------------------
# Title
# --------------------------------------------------------
st.title("📊 Customer Churn Prediction App")
st.write("Analyze churn data, visualize insights, and predict churn using ML models.")

# --------------------------------------------------------
# Upload Dataset
# --------------------------------------------------------
uploaded = st.file_uploader("Upload the Customer Churn CSV file", type=["csv"])

if uploaded:
    df = pd.read_csv(uploaded)
    st.subheader("Preview of Dataset")
    st.dataframe(df.head())

    # --------------------------
    # Target Column Selection
    # --------------------------
    if "churn" in df.columns:
        target_col = "churn"
    else:
        st.warning("⚠️ 'Churn' column not found! Please select the target column.")
        target_col = st.selectbox("Select Target Column", df.columns)

    # --------------------------
    # Preprocessing
    # --------------------------
    le = LabelEncoder()
    df_encoded = df.copy()

    for col in df.select_dtypes(include="object").columns:
        df_encoded[col] = le.fit_transform(df[col])

    # Train-test split
    X = df_encoded.drop(target_col, axis=1)
    y = df_encoded[target_col]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    # --------------------------------------------------------
    # Sidebar - Model Selection
    # --------------------------------------------------------
    st.sidebar.header("Model Selection")
    model_choice = st.sidebar.selectbox(
        "Choose Model",
        ["Logistic Regression", "Random Forest", "XGBoost (if available)"]
    )

    if model_choice == "Logistic Regression":
        model = LogisticRegression()
    elif model_choice == "Random Forest":
        model = RandomForestClassifier(n_estimators=200)
    else:
        if xg_available:
            model = XGBClassifier()
        else:
            st.sidebar.warning("XGBoost not installed. Using RandomForest instead.")
            model = RandomForestClassifier()

    # --------------------------------------------------------
    # Train Model
    # --------------------------------------------------------
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    st.sidebar.success(f"Model Trained! Accuracy: {accuracy:.2f}")

    # --------------------------------------------------------
    # Visualizations Section
    # --------------------------------------------------------
    st.header("📈 Exploratory Data Analysis")

    # Churn distribution
    fig1 = px.histogram(df, x=target_col, title=f"{target_col} Distribution")
    st.plotly_chart(fig1)

    # Correlation heatmap
    st.subheader("Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(df_encoded.corr(), cmap="coolwarm", annot=False)
    st.pyplot(fig)

    # Missing values plot
    st.subheader("Missing Values Overview")
    fig2 = go.Figure(
        data=[go.Bar(x=df.columns, y=df.isnull().sum())]
    )
    fig2.update_layout(
        title="Missing Values per Column",
        xaxis_title="Columns",
        yaxis_title="Missing Count"
    )
    st.plotly_chart(fig2)

    # --------------------------------------------------------
    # Feature Importance (for RF & XGBoost)
    # --------------------------------------------------------
    if model_choice in ["Random Forest", "XGBoost (if available)"]:
        st.subheader("🔍 Feature Importance")
        importance = model.feature_importances_
        fi_df = pd.DataFrame({
            "Feature": X.columns,
            "Importance": importance
        }).sort_values(by="Importance", ascending=False)

        st.dataframe(fi_df)

        fig3 = px.bar(fi_df, x="Importance", y="Feature", orientation="h",
                      title="Feature Importance")
        st.plotly_chart(fig3)

    # --------------------------------------------------------
    # Prediction Form
    # --------------------------------------------------------
    st.header(f"🔮 Predict {target_col} for New Customer")

    input_data = {}

    for col in df.drop(target_col, axis=1).columns:
        if df[col].dtype == "object":
            input_data[col] = st.selectbox(
                col, df[col].unique()
            )
        else:
            input_data[col] = st.number_input(
                col, float(df[col].min()), float(df[col].max()), float(df[col].mean())
            )

    if st.button("Predict"):
        # Convert input
        input_df = pd.DataFrame([input_data])

        # Encode categorical data
        for col in input_df.select_dtypes(include="object").columns:
            input_df[col] = le.fit_transform(input_df[col])

        # Scale
        input_scaled = scaler.transform(input_df)

        pred = model.predict(input_scaled)[0]

        if pred == 1:
            st.error(f"⚠ The customer is likely to **{target_col}**.")
        else:
            st.success(f"✅ The customer is **NOT likely** to {target_col}.")

else:
    st.info("Upload a CSV file to begin.")



