import streamlit as st
import pickle

from utils.predict import predict_depression

st.set_page_config(
    page_title="Student Depression Analyzer",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 Student Depression Analyzer")

with open(
    "models/categories.pkl",
    "rb"
) as f:
    categories = pickle.load(f)

gender = st.selectbox(
    "Gender",
    categories["Gender"]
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
    categories[
        "Have you ever had suicidal thoughts ?"
    ]
)

family_history = st.selectbox(
    "Family Mental Illness",
    categories[
        "Family History of Mental Illness"
    ]
)

if st.button("Predict"):

    user = {

        "Gender": gender,
        "Age": age,
        "City": categories["City"][0],
        "Profession": categories["Profession"][0],
        "Academic Pressure": academic_pressure,
        "Work Pressure": 0,
        "CGPA": cgpa,
        "Study Satisfaction": study_satisfaction,
        "Job Satisfaction": 0,
        "Sleep Duration": categories["Sleep Duration"][0],
        "Dietary Habits": categories["Dietary Habits"][0],
        "Degree": categories["Degree"][0],
        "Have you ever had suicidal thoughts ?": suicidal,
        "Work/Study Hours": study_hours,
        "Financial Stress": financial_stress,
        "Family History of Mental Illness": family_history
    }

    prob = predict_depression(user)

    st.metric(
        "Depression Probability",
        f"{prob*100:.2f}%"
    )

    if prob >= 0.75:

        st.error(
            "High Risk"
        )

    elif prob >= 0.40:

        st.warning(
            "Moderate Risk"
        )

    else:

        st.success(
            "Low Risk"
        )