import streamlit as st
import pandas as pd
import joblib

# 1. Page Configuration (Must be the first Streamlit command)
st.set_page_config(
    page_title="CardioGuard AI | Heart Risk Predictor",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Custom CSS for cleaner cards and button styling
st.markdown("""
    <style>
    .main {
        background-color: #f8fafc;
    }
    .stButton>button {
        width: 100%;
        background-color: #e11d48;
        color: white;
        font-weight: 600;
        border-radius: 8px;
        padding: 0.6rem 1rem;
        border: none;
        font-size: 1.05rem;
    }
    .stButton>button:hover {
        background-color: #be123c;
        color: white;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.8rem;
    }
    </style>
""", unsafe_allow_html=True)

# 3. Cache model loading for faster performance
@st.cache_resource
def load_assets():
    model = joblib.load("knn_heart_model.pkl")
    scaler = joblib.load("heart_scaler.pkl")
    expected_columns = joblib.load("heart_columns.pkl")
    return model, scaler, expected_columns

model, scaler, expected_columns = load_assets()

# 4. Sidebar with App Info & Medical Reference Guide
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2966/2966327.png", width=70)
    st.title("CardioGuard AI")
    st.caption("Developed by Shivam Kumar Mishra")
    st.markdown("---")
    st.subheader("About This Tool")
    st.write(
        "This machine learning app uses a **K-Nearest Neighbors (KNN)** classifier "
        "trained on clinical parameters to estimate cardiovascular risk."
    )
    st.markdown("---")
    st.info(
        "**Disclaimer:** This tool is for educational and screening demonstration only. "
        "Always consult a qualified cardiologist for medical diagnosis."
    )

# 5. Main Header
st.title("🫀 Heart Disease Risk Assessment")
st.markdown("Enter the patient's clinical vitals below to generate an instant ML-based risk evaluation.")
st.markdown("---")

# 6. Structured 2-Column Form Layout
with st.form("prediction_form"):
    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.subheader("👤 Patient Demographics & Symptoms")
        age = st.slider("Age (Years)", 18, 100, 45)
        
        sex_map = {"Male": "M", "Female": "F"}
        sex_label = st.radio("Biological Sex", list(sex_map.keys()), horizontal=True)
        sex = sex_map[sex_label]

        cp_map = {
            "Asymptomatic (ASY)": "ASY",
            "Atypical Angina (ATA)": "ATA",
            "Non-Anginal Pain (NAP)": "NAP",
            "Typical Angina (TA)": "TA"
        }
        cp_label = st.selectbox("Chest Pain Type", list(cp_map.keys()))
        chest_pain = cp_map[cp_label]

        angina_map = {"No": "N", "Yes": "Y"}
        angina_label = st.radio("Exercise-Induced Angina", list(angina_map.keys()), horizontal=True)
        exercise_angina = angina_map[angina_label]

        fbs_map = {"No (≤ 120 mg/dL)": 0, "Yes (> 120 mg/dL)": 1}
        fbs_label = st.radio("Fasting Blood Sugar > 120 mg/dL", list(fbs_map.keys()), horizontal=True)
        fasting_bs = fbs_map[fbs_label]

    with col2:
        st.subheader("🩺 Clinical Vitals & ECG Metrics")
        resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120, step=1)
        cholesterol = st.number_input("Serum Cholesterol (mg/dL)", 100, 600, 200, step=1)
        max_hr = st.slider("Maximum Heart Rate Achieved (bpm)", 60, 220, 150)

        ecg_map = {
            "Normal": "Normal",
            "ST-T Wave Abnormality (ST)": "ST",
            "Left Ventricular Hypertrophy (LVH)": "LVH"
        }
        ecg_label = st.selectbox("Resting ECG Results", list(ecg_map.keys()))
        resting_ecg = ecg_map[ecg_label]

        oldpeak = st.slider("Oldpeak (ST Depression)", 0.0, 6.0, 1.0, step=0.1)

        slope_map = {
            "Upsloping (Up)": "Up",
            "Flat (Flat)": "Flat",
            "Downsloping (Down)": "Down"
        }
        slope_label = st.selectbox("Peak Exercise ST Segment Slope", list(slope_map.keys()))
        st_slope = slope_map[slope_label]

    st.markdown("")
    submitted = st.form_submit_button("🔍 Analyze Heart Risk")

# 7. Prediction & Rich Result Display
if submitted:
    raw_input = {
        'Age': age,
        'RestingBP': resting_bp,
        'Cholesterol': cholesterol,
        'FastingBS': fasting_bs,
        'MaxHR': max_hr,
        'Oldpeak': oldpeak,
        'Sex_' + sex: 1,
        'ChestPainType_' + chest_pain: 1,
        'RestingECG_' + resting_ecg: 1,
        'ExerciseAngina_' + exercise_angina: 1,
        'ST_Slope_' + st_slope: 1
    }

    input_df = pd.DataFrame([raw_input])
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[expected_columns]

    scaled_input = scaler.transform(input_df)
    prediction = model.predict(scaled_input)[0]

    # Get confidence probability if supported by the model
    risk_prob = None
    if hasattr(model, "predict_proba"):
        risk_prob = model.predict_proba(scaled_input)[0][1] * 100

    st.markdown("---")
    st.subheader("📊 Assessment Result")

    res_col1, res_col2 = st.columns([2, 1])

    with res_col1:
        if prediction == 1:
            st.error("### ⚠️ High Risk of Heart Disease Detected")
            st.write(
                "The model identified patterns associated with elevated cardiovascular risk. "
                "Consider scheduling a clinical checkup, ECG review, and lipid profile consultation."
            )
        else:
            st.success("### ✅ Low Risk of Heart Disease")
            st.write(
                "The entered clinical parameters align with a lower cardiovascular risk profile. "
                "Continue maintaining regular physical activity, balanced nutrition, and routine checkups."
            )

    with res_col2:
        if risk_prob is not None:
            st.metric(
                label="Estimated Risk Score",
                value=f"{risk_prob:.1f}%",
                delta="Elevated" if prediction == 1 else "Normal Range",
                delta_color="inverse"
            )
            st.progress(int(risk_prob))

    # Summary KPI cards of entered vitals
    st.markdown("#### Patient Vitals Summary")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Age", f"{age} yrs")
    m2.metric("Resting BP", f"{resting_bp} mm Hg", delta="High" if resting_bp > 130 else "Normal", delta_color="inverse")
    m3.metric("Cholesterol", f"{cholesterol} mg/dL", delta="High" if cholesterol > 200 else "Normal", delta_color="inverse")
    m4.metric("Max Heart Rate", f"{max_hr} bpm")