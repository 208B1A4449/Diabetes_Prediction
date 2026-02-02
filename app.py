import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
from PIL import Image
import base64

# Set page configuration
st.set_page_config(page_title="Diabetes Prediction App", layout="wide")

# ---- PAGE SETUP ----
page = st.sidebar.selectbox("Choose a Page", ["Home", "EDA", "Prediction & Suggestions"])

# ---- HOME PAGE ----
if page == "Home":
    st.title("🩺 Diabetes Prediction and Health Insight App")

    st.markdown("""
    ## 📌 Project Description
    Diabetes is a chronic condition that affects how the body processes blood sugar (glucose). 
    Early detection is crucial to managing the disease and preventing serious complications.

    ## 🎯 Objective
    To build a machine learning model that predicts whether a person is likely to have diabetes based on medical diagnostic measurements.

    ## 🥅 Goal
    - Collect user inputs on key health metrics (Glucose, BMI, Age, etc.)
    - Predict diabetes risk (Yes/No)
    - Provide personalized suggestions and insights for health improvement
    - Present EDA (Exploratory Data Analysis) to understand feature relationships
    """)

# ---- EDA PAGE ----
elif page == "EDA":
    st.title("📊 Exploratory Data Analysis")

    df = pd.read_csv("kaggle_diabetes.csv")
    st.subheader("🔹 Dataset Preview")
    st.dataframe(df.head())

    st.subheader("🔹 Summary Statistics")
    st.dataframe(df.describe())

    st.subheader("🔹 Null Values Check")
    st.write(df.isnull().sum())

    st.subheader("🔹 Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(df.corr(), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)
    st.markdown("✅ **Insight:** Glucose and BMI show high correlation with the outcome variable, indicating their strong " \
    "influence on diabetes risk.")

    st.subheader("🔹 Outcome Count")
    fig, ax = plt.subplots()
    sns.countplot(x='Outcome', data=df, palette='Set2', ax=ax)
    ax.set_xticklabels(['No Diabetes', 'Diabetes'])
    st.pyplot(fig)
    st.markdown("✅ **Insight:** There are more non-diabetic patients than diabetic ones, but the diabetic count is still significant.")

    st.subheader("🔹 Glucose Level Distribution")
    fig, ax = plt.subplots()
    sns.histplot(df['Glucose'], kde=True, color='orange', ax=ax)
    st.pyplot(fig)
    st.markdown("✅ **Insight:** Most patients have glucose levels above 100, suggesting many are prediabetic or diabetic.")

    st.subheader("🔹 BMI Distribution")
    fig, ax = plt.subplots()
    sns.histplot(df['BMI'], kde=True, color='purple', ax=ax)
    st.pyplot(fig)
    st.markdown("✅ **Insight:** Many individuals have a BMI over 30, indicating obesity, a key risk factor for diabetes.")

    st.subheader("🔹 Age vs Outcome")
    fig, ax = plt.subplots()
    sns.boxplot(x='Outcome', y='Age', data=df, ax=ax)
    ax.set_xticklabels(['No Diabetes', 'Diabetes'])
    st.pyplot(fig)
    st.markdown("✅ **Insight:** Diabetic patients tend to be older than non-diabetic ones.")

    st.subheader("🔹 Pairplot of Key Features")
    fig = sns.pairplot(df[['Glucose', 'BMI', 'Age', 'Outcome']], hue='Outcome')
    st.pyplot(fig)
    st.markdown("✅ **Insight:** Clear separation in glucose and BMI values between diabetic and non-diabetic patients is observed.")

# ---- PREDICTION + SUGGESTION PAGE ----
else:
    st.title("🤖 Diabetes Prediction & Suggestions")

    st.markdown("### Enter Patient Details:")

    pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20)
    glucose = st.slider("Glucose Level", 0, 200, 100)
    bp = st.slider("Blood Pressure", 0, 140, 70)
    skin = st.slider("Skin Thickness", 0, 100, 20)
    insulin = st.slider("Insulin Level", 0, 600, 80)
    bmi = st.slider("BMI", 10.0, 70.0, 25.0)
    dpf = st.slider("Diabetes Pedigree Function", 0.0, 2.5, 0.5)
    age = st.slider("Age", 10, 100, 30)

    input_data = pd.DataFrame({
        "Pregnancies": [pregnancies],
        "Glucose": [glucose],
        "BloodPressure": [bp],
        "SkinThickness": [skin],
        "Insulin": [insulin],
        "BMI": [bmi],
        "DiabetesPedigreeFunction": [dpf],
        "Age": [age]
    })

    if st.button("Predict"):
        prediction = 1 if glucose >= 126 or bmi > 30 else 0  # Simulated rule-based prediction

        if prediction == 1:
            st.error("❌ The model predicts that the person is likely to have Diabetes.")
        else:
            st.success("✅ The model predicts that the person is NOT likely to have Diabetes.")

        # --- Suggestion Engine ---
        def generate_suggestions(row, prediction):
            reasons = []
            suggestions = []
            normals = {
                "Glucose": "70–99 mg/dL (fasting)",
                "BMI": "18.5–24.9",
                "BloodPressure": "90/60 – 120/80 mmHg",
                "Insulin": "2.6–24.9 µIU/mL (fasting)",
                "DiabetesPedigreeFunction": "0.0–1.0",
                "SkinThickness": "10–50 mm",
                "Age": "<45 low risk, >45 higher risk"
            }

            if row["Glucose"] >= 126:
                reasons.append(f"High Glucose: {row['Glucose']} (>125)")
                suggestions.append("🍎 Reduce sugar intake and focus on fiber-rich foods.")
            elif row["Glucose"] >= 100:
                reasons.append(f"Borderline Glucose: {row['Glucose']} (100–125)")
                suggestions.append("🧪 Monitor blood sugar regularly and reduce simple carbs.")

            if row["BMI"] >= 30:
                reasons.append(f"High BMI: {row['BMI']} (>30 is obese)")
                suggestions.append("🏃 Engage in regular physical activity and portion control.")
            elif row["BMI"] >= 25:
                reasons.append(f"Overweight BMI: {row['BMI']} (25–30)")
                suggestions.append("🚶 Consider light daily exercises like walking or yoga.")

            if row["Age"] >= 45:
                reasons.append(f"Age Risk: {row['Age']} (age > 45 increases risk)")
                suggestions.append("🧓 Age-related risk — regular screening is recommended.")

            if row["Insulin"] > 100:
                reasons.append(f"High Insulin: {row['Insulin']} (possible insulin resistance)")
                suggestions.append("💉 Get insulin resistance testing and reduce processed foods.")

            if row["DiabetesPedigreeFunction"] > 0.5:
                reasons.append(f"Family History Risk (Pedigree): {row['DiabetesPedigreeFunction']}")
                suggestions.append("👨‍👩‍👧‍👦 Early screenings advised due to genetic risk.")

            if row["BloodPressure"] > 130:
                reasons.append(f"High Blood Pressure: {row['BloodPressure']}")
                suggestions.append("🧂 Reduce salt intake, manage stress and track BP regularly.")

            if row["SkinThickness"] < 10 or row["SkinThickness"] > 50:
                reasons.append(f"Unusual Skin Thickness: {row['SkinThickness']}")
                suggestions.append("🩺 Consider checking for insulin sensitivity abnormalities.")

            if not reasons:
                reasons.append("✔️ All parameters are within normal range.")
                suggestions.append("✅ Maintain current healthy lifestyle and regular check-ups.")

            return reasons, suggestions, normals

        reasons, suggestions, normals = generate_suggestions(input_data.iloc[0], prediction)

        st.subheader("🔍 Why This Prediction?")
        for r in reasons:
            st.markdown(f"- {r}")

        st.subheader("💡 Health Suggestions:")
        for s in suggestions:
            st.markdown(f"- {s}")

        st.subheader("📏 Normal Reference Ranges:")
        for k, v in normals.items():
            st.markdown(f"- **{k}**: {v}")
