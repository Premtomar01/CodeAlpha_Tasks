import streamlit as st
import joblib
import numpy as np

st.set_page_config(
    page_title="Disease Prediction System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>

.stApp{
    background: linear-gradient(135deg,#0f172a,#1e293b,#111827);
}

h1,h2,h3{
    color:#00F5FF;
    text-align:center;
}

[data-testid="stSidebar"]{
    background-color:#111827;
}

div.stButton > button{
    width:100%;
    background:#00F5FF;
    color:black;
    border-radius:10px;
    height:60px;
    font-size:22px;
    font-weight:bold;
}

div.stButton > button:hover{
    background:#00c4cc;
}

[data-testid="metric-container"]{
    background:#1e293b;
    border-radius:15px;
    padding:15px;
}

</style>
""", unsafe_allow_html=True)


st.sidebar.title("🏥 AI Health Assistant")

col1,col2,col3=st.columns(3)

col1.metric("Datasets","3")
col2.metric("Models","3")
col3.metric("Algorithms","4")
 


disease = st.sidebar.radio(
    "Select Prediction",
    [
        "❤️ Heart Disease",
        "🩺 Diabetes",
        "🎗️ Breast Cancer"
    ]
)

st.markdown("""
<div style="
padding:20px;
border-radius:15px;
background:linear-gradient(90deg,#00F5FF,#0099FF);
color:black;
text-align:center;
">

<h1>🏥 Disease Prediction System</h1>

<h3>Heart Disease • Diabetes • Breast Cancer</h3>

<p>Machine Learning Powered Healthcare Assistant</p>

</div>
""", unsafe_allow_html=True)



# ================= HEART ===================

if disease == "❤️ Heart Disease":

    model = joblib.load("models/heart_model.pkl")
    scaler = joblib.load("models/heart_scaler.pkl")

    st.subheader("❤️ Heart Disease Risk Assessment")

    with st.expander("ℹ️ About Heart Disease Prediction"):
     st.write("""
    This model predicts heart disease risk
    using patient clinical parameters.
    """)

    age = st.number_input("Age")
    sex = st.selectbox(
    "Gender",
    ["Female", "Male"]
    )

    sex = 1 if sex == "Male" else 0  
    cp_option = st.selectbox(
    "Chest Pain Type",
    [
        "Typical Angina",
        "Atypical Angina",
        "Non-Anginal Pain",
        "Asymptomatic"
    ]
)

    cp = [
    "Typical Angina",
    "Atypical Angina",
    "Non-Anginal Pain",
    "Asymptomatic"
     ].index(cp_option)
    
    trestbps = st.number_input("Resting Blood Pressure")
    chol = st.number_input("Cholesterol")
    fbs = st.selectbox(
    "Fasting Blood Sugar > 120 mg/dl",
    ["No","Yes"]
)

    fbs = 1 if fbs=="Yes" else 0
    restecg = st.number_input("Rest ECG")
    thalach = st.number_input("Max Heart Rate")
    exang = st.selectbox(
    "Exercise Induced Angina",
    ["No","Yes"]
    )

    exang = 1 if exang=="Yes" else 0
    oldpeak = st.number_input("Old Peak")
    slope = st.number_input("Slope")
    ca = st.number_input("CA")
    thal = st.number_input("Thal")

    if st.button("Predict Heart Disease"):

        data = np.array([[age, sex, cp, trestbps, chol,
                          fbs, restecg, thalach,
                          exang, oldpeak, slope,
                          ca, thal]])

        data = scaler.transform(data)

        prediction = model.predict(data)
        prob=model.predict_proba(data)

        st.write(
        f"Prediction Confidence: {max(prob[0])*100:.2f}%"
         )

        if prediction[0] == 1:
            st.error("⚠️ High Risk of Heart Disease")
        else:
            st.success("✅ Low Risk of Heart Disease")


# ================= DIABETES ===================

elif disease == "🩺 Diabetes":

    model = joblib.load("models/diabetes_model.pkl")
    scaler = joblib.load("models/diabetes_scaler.pkl")

    st.subheader("🩺 Diabetes Risk Assessment")

    with st.expander("ℹ️ About Diabetes Prediction"):
     st.write("""
    This model predicts diabetes risk
    using patient medical parameters.
    """)

    Pregnancies = st.number_input("Pregnancies")
    Glucose = st.number_input("Glucose")
    BloodPressure = st.number_input("Blood Pressure")
    SkinThickness = st.number_input("Skin Thickness")
    Insulin = st.number_input("Insulin")
    BMI = st.number_input("BMI")
    DiabetesPedigreeFunction = st.number_input("Diabetes Pedigree Function")
    Age = st.number_input("Age")

    if st.button("Predict Diabetes"):

        data = np.array([[Pregnancies,
                          Glucose,
                          BloodPressure,
                          SkinThickness,
                          Insulin,
                          BMI,
                          DiabetesPedigreeFunction,
                          Age]])

        data = scaler.transform(data)

        prediction = model.predict(data)

        if prediction[0] == 1:
            st.error("⚠️ High Risk of Diabetes")
        else:
            st.success("✅ Low Risk of Diabetes")


# ================= BREAST CANCER ===================

else:

    model = joblib.load("models/breast_model.pkl")
    scaler = joblib.load("models/breast_scaler.pkl")

    st.subheader("🎗️ Breast Cancer Risk Assessment")

    with st.expander("ℹ️ About Breast Cancer Prediction"):
     st.write("""
    This model predicts whether
    a tumor is benign or malignant.
    """)

    values = []

    feature_names = [
        "radius_mean","texture_mean","perimeter_mean","area_mean",
        "smoothness_mean","compactness_mean","concavity_mean",
        "concave points_mean","symmetry_mean","fractal_dimension_mean",
        "radius_se","texture_se","perimeter_se","area_se",
        "smoothness_se","compactness_se","concavity_se",
        "concave points_se","symmetry_se","fractal_dimension_se",
        "radius_worst","texture_worst","perimeter_worst",
        "area_worst","smoothness_worst","compactness_worst",
        "concavity_worst","concave points_worst",
        "symmetry_worst","fractal_dimension_worst"
    ]

    for feature in feature_names:
        values.append(st.number_input(feature))

    if st.button("Predict Breast Cancer"):

        data = np.array([values])

        data = scaler.transform(data)

        prediction = model.predict(data)

        if prediction[0] == 1:
            st.error("⚠️ Malignant Tumor")
        else:
            st.success("✅ Benign Tumor")

    st.markdown("---")

st.markdown("""
<div style='text-align:center;'>

## 🤖 Disease Prediction System

❤️ Heart Disease | 🩺 Diabetes | 🎗️ Breast Cancer

Machine Learning • Streamlit • Python

</div>
""",unsafe_allow_html=True)