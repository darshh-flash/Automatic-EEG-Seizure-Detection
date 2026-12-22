# Automatic Seizure Detection Using EEG Signals

**[Launch the live EEG classifier](https://darshan-eeg-classifier.streamlit.app/)**

Download [seizure.txt](./seizure.txt) or [non_seizure.txt](./non_seizure.txt) using GitHub’s **Download raw file** button. Upload the file in the app and select **Analyze EEG Signal**. If Streamlit is asleep, wake it and wait for the upload button.

For educational use only. Use the sample signals and avoid uploading personal medical data.

## Overview
A machine learning project that classifies EEG recordings
into seizure and non-seizure categories.

## Technologies Used
- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Streamlit
- Joblib

## Machine Learning Algorithms
- Decision Tree
- Random Forest
- Extra Trees Classifier

## Feature Extraction
- Mean
- Standard Deviation
- Amplitude Range
- Average Change

## Dataset
Bonn University EEG Dataset
- 100 non-seizure recordings (Set F)
- 100 seizure recordings (Set S)

## Features
- EEG signal visualization
- Automatic feature extraction
- Machine learning classification
- Model performance comparison
- Interactive prediction dashboard

## Installation
pip install -r requirements.txt

## Run Application
python -m streamlit run app.py

## Limitations
This project is intended for educational purposes.
It has not been clinically validated for medical diagnosis.

## Author
Darshan HR
