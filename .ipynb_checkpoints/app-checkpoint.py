import streamlit as st
import joblib
import pandas as pd
import numpy as np

# 1. Load the trained Random Forest model
# Make sure model.pkl is in the same directory as your app.py
model = joblib.load('model.pkl')

# 2. Design the visual interface (UI)
st.set_page_config(page_title="NovaGen Predictor", layout="centered")
st.title("🔮 NovaGen Health & Lifestyle Predictor")
st.write("Adjust the user attributes below to generate live predictions using the Random Forest model.")

st.markdown("---")

# 3. Structural Layout for Inputs (matching novagen_dataset.csv structure)
st.subheader("📊 Health Metrics")
col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input("Age", min_value=0.0, max_value=120.0, value=25.0, step=1.0)
    blood_pressure = st.number_input("Blood Pressure (Systolic)", min_value=50.0, max_value=200.0, value=120.0, step=1.0)
    sleep_hours = st.slider("Sleep Hours", min_value=0.0, max_value=24.0, value=7.0, step=0.5)

with col2:
    bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=22.0, step=0.1)
    cholesterol = st.number_input("Cholesterol Level", min_value=100.0, max_value=400.0, value=199.0, step=1.0)
    exercise_hours = st.slider("Exercise Hours", min_value=0.0, max_value=10.0, value=2.0, step=0.5)

with col3:
    glucose_level = st.number_input("Glucose Level", min_value=50.0, max_value=300.0, value=100.0, step=1.0)
    heart_rate = st.number_input("Heart Rate", min_value=40.0, max_value=200.0, value=72.0, step=1.0)
    water_intake = st.slider("Water Intake (Liters)", min_value=0.0, max_value=10.0, value=3.0, step=0.5)

st.markdown("---")
st.subheader("🧠 Behavioral & Medical Assessment")
col4, col5 = st.columns(2)

with col4:
    stress_level = st.slider("Stress Level (0-10)", min_value=0.0, max_value=10.0, value=4.0, step=1.0)
    diet = st.selectbox("Diet Quality (0=Poor, 1=Avg, 2=Good)", options=[0, 1, 2], index=1)
    mental_health = st.selectbox("Mental Health Status Rating", options=[0, 1, 2], index=1)
    physical_activity = st.selectbox("Physical Activity Score", options=[0, 1, 2], index=1)

with col5:
    medical_history = st.selectbox("Medical History Score", options=[0, 1, 2], index=0)
    allergies = st.selectbox("Allergies Presence/Severity", options=[0, 1, 2], index=0)
    
    # Categorical One-Hot Encoded variables derived from your dataset fields
    diet_type = st.radio("Diet Type Choice", ["Standard/Other", "Vegan", "Vegetarian"])
    blood_group = st.selectbox("Blood Group", ["Other (A/Unknown)", "AB", "B", "O"])

# Map UI selections to One-Hot columns expected by your model framework
diet_type_vegan = True if diet_type == "Vegan" else False
diet_type_vegetarian = True if diet_type == "Vegetarian" else False

blood_group_ab = True if blood_group == "AB" else False
blood_group_b = True if blood_group == "B" else False
blood_group_o = True if blood_group == "O" else False

st.markdown("---")

# 4. Trigger Prediction Button
if st.button("🚀 Run NovaGen Analysis", type="primary"):
    
    # Build dictionary exactly matching features from novagen_dataset.csv
    input_data = {
        'Age': age,
        'BMI': bmi,
        'Blood_Pressure': blood_pressure,
        'Cholesterol': cholesterol,
        'Glucose_Level': glucose_level,
        'Heart_Rate': heart_rate,
        'Sleep_Hours': sleep_hours,
        'Exercise_Hours': exercise_hours,
        'Water_Intake': water_intake,
        'Stress_Level': stress_level,
        'Diet': diet,
        'MentalHealth': mental_health,
        'PhysicalActivity': physical_activity,
        'MedicalHistory': medical_history,
        'Allergies': allergies,
        'Diet_Type__Vegan': diet_type_vegan,
        'Diet_Type__Vegetarian': diet_type_vegetarian,
        'Blood_Group_AB': blood_group_ab,
        'Blood_Group_B': blood_group_b,
        'Blood_Group_O': blood_group_o
    }
    
    # Structure inputs as a DataFrame to keep feature names matches pristine
    features_df = pd.DataFrame([input_data])
    
    # Optional: Fill remaining omitted columns (...) with zeros if your model requires exactly 23 features
    # based on the 5 rows × 23 columns dimension shown in your dataset head.
    expected_feature_count = 23
    current_feature_count = features_df.shape[1]
    if current_feature_count < expected_feature_count:
        missing_count = expected_feature_count - current_feature_count
        for i in range(missing_count):
            features_df[f'Placeholder_Feature_{i}'] = 0.0

    # Generate the prediction using your loaded Random Forest Model
    prediction = model.predict(features_df.values)
    
    # Display the final prediction output
    st.subheader("🎯 Prediction Result")
    if prediction[0] == 1:
        st.error(f"⚠️ Condition Detected (Class Outcome: {prediction[0]})")
    else:
        st.success(f"✅ Normal status (Class Outcome: {prediction[0]})")
