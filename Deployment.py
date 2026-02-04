import streamlit as st
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import r2_score

# ======================================
# Load dataset + preprocessing
# ======================================
@st.cache_data
def load_data():
    df = pd.read_csv("cleaned_dataset.csv")

    df_ml = df.copy()

    # -------- Categorical Encoding --------
    categorical_cols = ['sex', 'smoker', 'region']
    encoders = {}

    for col in categorical_cols:
        le = LabelEncoder()
        df_ml[col] = le.fit_transform(df_ml[col])
        encoders[col] = le

    # -------- Numerical Scaling --------
    num_cols = ['age', 'bmi', 'children']
    scaler = StandardScaler()
    df_ml[num_cols] = scaler.fit_transform(df_ml[num_cols])

    X = df_ml.drop('charges', axis=1)
    y = df_ml['charges']

    return X, y, encoders, scaler


# ================================
# Load trained model
# ================================
@st.cache_resource
def load_model():
    return joblib.load("Gradient Boosting_model.pkl")


# ================================
# Prediction Page
# ================================
def prediction_page():
    st.title("💊 Medical Insurance Charges Prediction")

    # Load everything
    X, y, encoders, scaler = load_data()
    model = load_model()

    # ================================
    # User Inputs
    # ================================
    age = st.number_input("Age", 0, 100, 30)
    sex = st.selectbox("Sex", encoders['sex'].classes_)
    bmi = st.number_input("BMI", 10.0, 60.0, 25.0)
    children = st.number_input("Number of Children", 0, 10, 0)
    smoker = st.selectbox("Smoker", encoders['smoker'].classes_)
    region = st.selectbox("Region", encoders['region'].classes_)

    # ================================
    # Prepare input
    # ================================
    input_data = {
        "age": age,
        "sex": encoders['sex'].transform([sex])[0],
        "bmi": bmi,
        "children": children,
        "smoker": encoders['smoker'].transform([smoker])[0],
        "region": encoders['region'].transform([region])[0],
    }

    df_input = pd.DataFrame([input_data])

    # Scale numerical features
    df_input[['age', 'bmi', 'children']] = scaler.transform(
        df_input[['age', 'bmi', 'children']]
    )

    # ================================
    # Prediction + Confidence
    # ================================
    if st.button("Predict Medical Charges"):
        prediction = model.predict(df_input)[0]

        # Model confidence using R2
        y_pred = model.predict(X)
        confidence = r2_score(y, y_pred) * 100

        st.success(
            f"""
            💰 Estimated Medical Charges: **${prediction:,.2f}**

            📊 Model Confidence: **{confidence:.2f}%**
            """
        )


# ================================
# Main App
# ================================
def main():
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["Prediction"])

    if page == "Prediction":
        prediction_page()


if __name__ == "__main__":
    main()
