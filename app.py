import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

# Page configuration
st.set_page_config(
    page_title="EEG Seizure Detection",
    layout="wide"
)

# Load trained model
model = joblib.load("seizure_model.pkl")

# Application title
st.title("🧠 EEG Seizure Detection System")

st.write("Automatic Seizure Detection Using Machine Learning")
# Sidebar
st.sidebar.header("Project Information")

st.sidebar.write("Algorithm:", type(model).__name__)

st.sidebar.write("Dataset: Bonn University EEG")

st.sidebar.write("Features: 4")

# Feature extraction
def extract_features(signal):

    mean = np.mean(signal)

    std = np.std(signal)

    signal_range = np.max(signal) - np.min(signal)

    avg_change = np.mean(np.abs(np.diff(signal)))

    return pd.DataFrame({
        "Mean": [mean],
        "Standard_Deviation": [std],
        "Range": [signal_range],
        "Average_Change": [avg_change]
    })


# Upload EEG file
uploaded_file = st.file_uploader(
    "Upload an EEG Signal",
    type=["txt"]
)

if uploaded_file is not None:

    try:
        signal = np.loadtxt(uploaded_file)

        if (
            signal.ndim != 1
            or len(signal) not in (4096, 4097)
            or not np.isfinite(signal).all()
        ):
            st.error("Please upload a valid Bonn EEG recording.")
            st.stop()

    except ValueError:
        st.error("The file must contain numerical EEG readings.")
        st.stop()

    st.success("EEG file uploaded successfully!")

    # Display waveform
    st.subheader("EEG Signal Visualization")

    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(signal, color="royalblue")
    ax.set_xlabel("Sample Number")
    ax.set_ylabel("Amplitude")
    ax.grid(alpha=0.3)

    st.pyplot(fig)
    plt.close(fig)

    # Extract features
    features = extract_features(signal)

    st.subheader("Extracted Features")

    st.dataframe(features.round(3))

    # Prediction button
    if st.button("Analyze EEG Signal", type="primary"):

        prediction = model.predict(features)[0]

        probability = model.predict_proba(features)[0]

        st.subheader("Prediction Result")

        if prediction == 1:
            st.error("Model Prediction: Seizure")

        else:
            st.success("Model Prediction: Non-Seizure")

        col1, col2 = st.columns(2)

        col1.metric(
            "Non-Seizure Score",
            f"{probability[0] * 100:.2f}%"
        )

        col2.metric(
            "Seizure Score",
            f"{probability[1] * 100:.2f}%"
        )

        st.caption(
            "These are model scores, not clinical probabilities."
        )