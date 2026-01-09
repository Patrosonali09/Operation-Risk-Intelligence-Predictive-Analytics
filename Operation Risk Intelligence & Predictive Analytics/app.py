import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# -----------------------------
# Load model, encoders, and feature columns
# -----------------------------
rf_model = joblib.load("risk_model.pkl")
le_dict = joblib.load("encoders.pkl")  # only input feature encoders
feature_cols = joblib.load("feature_columns.pkl")  # columns used during training

# -----------------------------
# Streamlit page config
# -----------------------------
st.set_page_config(page_title="Operational Risk Dashboard", layout="wide")
st.title("Operational Risk Intelligence & Predictive Analytics")
st.markdown(
    "Predict high-risk IT operational incidents to enable proactive risk mitigation."
)

# -----------------------------
# Upload data
# -----------------------------
st.subheader("📂 Upload Incident Data (Excel or CSV)")
uploaded_file = st.file_uploader("Choose a file", type=["xlsx", "csv"])

if uploaded_file:
    # Load file
    if uploaded_file.name.endswith(".xlsx"):
        df = pd.read_excel(uploaded_file)
    else:
        df = pd.read_csv(uploaded_file)

    st.write("### Preview of Data")
    st.dataframe(df.head())

    # -----------------------------
    # Feature Engineering
    # -----------------------------
    if 'incident_date' in df.columns:
        df['incident_date'] = pd.to_datetime(df['incident_date'], errors='coerce')
        df['month'] = df['incident_date'].dt.month
        df['day_of_week'] = df['incident_date'].dt.dayofweek

    if 'downtime_minutes' in df.columns:
        def downtime_category(minutes):
            if minutes < 60:
                return 'Low'
            elif minutes < 180:
                return 'Medium'
            else:
                return 'High'
        df['downtime_category'] = df['downtime_minutes'].apply(downtime_category)

    # -----------------------------
    # Safe Label Encoding
    # -----------------------------
    categorical_cols = ['system_type', 'incident_severity', 'sla_breached',
                        'change_failure', 'downtime_category']

    for col in categorical_cols:
        if col in df.columns and col in le_dict:
            known_classes = set(le_dict[col].classes_)
            df[col] = df[col].apply(lambda x: x if x in known_classes else list(known_classes)[0])

    # -----------------------------
    # One-Hot Encoding (match training)
    # -----------------------------
    df_encoded = pd.get_dummies(df, columns=categorical_cols)

    # Add missing columns (fill zeros)
    for col in feature_cols:
        if col not in df_encoded.columns:
            df_encoded[col] = 0

    # Keep only columns used in training
    X = df_encoded[feature_cols]

    # -----------------------------
    # Predict Risk Levels
    # -----------------------------
    try:
        predictions = rf_model.predict(X)
        df['Predicted Risk Level'] = predictions
    except Exception as e:
        st.error(f"❌ Error during prediction: {e}")
        st.stop()

    # -----------------------------
    # Display Predictions
    # -----------------------------
    st.subheader("⚠️ Predicted Risk Levels")
    if 'incident_id' in df.columns:
        st.dataframe(df[['incident_id', 'Predicted Risk Level']])
    else:
        st.dataframe(df[['Predicted Risk Level']])

    # -----------------------------
    # Visualization
    # -----------------------------
    st.subheader("📊 Risk Distribution")
    risk_counts = df['Predicted Risk Level'].value_counts()
    fig, ax = plt.subplots()
    risk_counts.plot(kind='bar', ax=ax, color='skyblue')
    ax.set_xlabel("Risk Level")
    ax.set_ylabel("Count")
    st.pyplot(fig)
