# 🫀 CardioGuard AI – Heart Disease Risk Prediction

CardioGuard AI is a Machine Learning-based web application that predicts the risk of heart disease using patient health parameters. It uses a **K-Nearest Neighbors (KNN)** classification algorithm to analyze clinical data and provide an estimated risk assessment through an interactive Streamlit interface.

## 🚀 Features

- Predicts heart disease risk using a trained ML model.
- User-friendly and interactive Streamlit interface.
- Collects patient demographic and clinical information.
- Uses data scaling for improved model processing.
- Displays estimated risk probability (if supported by the model).
- Provides a patient vitals summary.
- Responsive two-column layout.
- Includes medical disclaimer for responsible usage.

## 🛠️ Technologies Used

- **Python** – Programming Language
- **Streamlit** – Web Application Framework
- **Pandas** – Data Processing
- **Scikit-learn** – Machine Learning
- **Joblib** – Model Serialization
- **K-Nearest Neighbors (KNN)** – Classification Algorithm

## 📋 Input Parameters

The application takes the following health parameters:

- Age
- Biological Sex
- Chest Pain Type
- Resting Blood Pressure
- Serum Cholesterol
- Fasting Blood Sugar
- Maximum Heart Rate
- Resting ECG Results
- Exercise-Induced Angina
- Oldpeak
- ST Segment Slope

## 📂 Project Structure

```text
CardioGuard-AI/
│
├── app.py
├── knn_heart_model.pkl
├── heart_scaler.pkl
├── heart_columns.pkl
├── requirements.txt
└── README.md
```

## ⚙️ Installation & Setup

**1. Clone the repository**

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

**2. Navigate to the project folder**

```bash
cd CardioGuard-AI
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the Streamlit application**

```bash
streamlit run app.py
```

The application will open automatically in your web browser.

## 📦 Requirements

```text
streamlit
pandas
scikit-learn
joblib
```

## 🔍 How It Works

1. User enters the patient's clinical information.
2. Input data is converted into the required feature format.
3. Missing encoded columns are filled with zero.
4. The trained scaler transforms the input data.
5. The KNN model predicts the heart disease risk.
6. Results and estimated risk probability are displayed on the dashboard.

## 🎯 Project Objective

The main objective of CardioGuard AI is to demonstrate how Machine Learning can be integrated with a web application to analyze clinical parameters and provide an estimated cardiovascular risk assessment.

## ⚠️ Disclaimer

This application is developed for educational and demonstration purposes only. It is not a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare professional for medical decisions.

## 👨‍💻 Developer

**Shivam Kumar Mishra**

Machine Learning | Python | Streamlit | Web Development
