import streamlit as st

from utils.predict import predict_depression
from utils.preprocess import get_risk

st.set_page_config(
    page_title="Student Depression Analyzer",
    page_icon="🎓",
    layout="wide"
)

st.title(
    "🎓 Student Depression Analyzer"
)

st.markdown(
"""
Predict depression risk using
Artificial Neural Networks.
"""
)

col1, col2 = st.columns(2)

with col1:

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    age = st.slider(
        "Age",
        18,
        60,
        22
    )

    academic_pressure = st.slider(
        "Academic Pressure",
        0,
        5,
        2
    )

    cgpa = st.slider(
        "CGPA",
        0.0,
        10.0,
        7.0
    )

    study_satisfaction = st.slider(
        "Study Satisfaction",
        0,
        5,
        3
    )

with col2:

    study_hours = st.slider(
        "Study Hours",
        0,
        16,
        6
    )

    financial_stress = st.slider(
        "Financial Stress",
        0,
        5,
        2
    )

    suicidal = st.selectbox(
        "Suicidal Thoughts",
        ["No", "Yes"]
    )

    family_history = st.selectbox(
        "Family Mental Illness",
        ["No", "Yes"]
    )

if st.button("Predict"):

    user = {

        "Gender": gender,
        "Age": age,
        "City": "Mumbai",
        "Profession": "Student",
        "Academic Pressure": academic_pressure,
        "Work Pressure": 0,
        "CGPA": cgpa,
        "Study Satisfaction": study_satisfaction,
        "Job Satisfaction": 0,
        "Sleep Duration": "7-8 hours",
        "Dietary Habits": "Moderate",
        "Degree": "B.Tech",
        "Have you ever had suicidal thoughts ?": suicidal,
        "Work/Study Hours": study_hours,
        "Financial Stress": financial_stress,
        "Family History of Mental Illness": family_history
    }

    prob = predict_depression(user)

    st.subheader("Result")

    st.metric(
        "Depression Probability",
        f"{prob*100:.2f}%"
    )

    risk = get_risk(prob)

    if prob > 0.75:
        st.error(f"⚠️ {risk}")
    elif prob > 0.40:
        st.warning(f"⚠️ {risk}")
    else:
        st.success(f"✅ {risk}")