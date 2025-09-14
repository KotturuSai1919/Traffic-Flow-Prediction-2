# filename: app.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

clf = joblib.load('rf_model.pkl')  # Save the trained model first

le_junc = joblib.load('le_junc.pkl')
le_weather = joblib.load('le_weather.pkl')
le_situ = joblib.load('le_situ.pkl')
cm = joblib.load('cm.pkl')
acc = joblib.load('acc.pkl')
prec = joblib.load('prec.pkl')
rec = joblib.load('rec.pkl')
f1 = joblib.load('f1.pkl')


st.title('City Junction Traffic Predictor')
junction_name = st.selectbox('Select Junction', le_junc.classes_)
car = st.number_input('CarCount', min_value=0)
bus = st.number_input('BusCount', min_value=0)
bike = st.number_input('BikeCount', min_value=0)
truck = st.number_input('TruckCount', min_value=0)
weather = st.selectbox('Weather', le_weather.classes_)
temp = st.number_input('Temperature (°C)', min_value=0.0, max_value=50.0, step=0.1)
total = car + bus + bike + truck

if st.button('Predict Traffic Situation'):
    X_input = np.array([[le_junc.transform([junction_name])[0], car, bus, bike, truck, total,
                         le_weather.transform([weather])[0], temp]])

    pred = clf.predict(X_input)
    situation = le_situ.inverse_transform([pred])
    st.write(f'Traffic Situation: {situation}')
    if situation == 'Low':
        st.markdown('<span style="color:green;font-size:30px;">🟢 LOW </span>', unsafe_allow_html=True)
    elif situation == 'Medium':
        st.markdown('<span style="color:orange;font-size:30px;">🟠 MEDIUM</span>', unsafe_allow_html=True)
    elif situation == 'High':
        st.markdown('<span style="color:red;font-size:30px;">🔴 HIGH</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span style="color:purple;font-size:30px;">🚦 SEVERE</span>', unsafe_allow_html=True)

# Visualize metrics (example: confusion matrix)
if st.checkbox('Show Evaluation Metrics'):
    import seaborn as sns
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=le_situ.classes_, yticklabels=le_situ.classes_, ax=ax)
    st.pyplot(fig)
    st.write(f'Accuracy: {acc:.2f}')
    st.write(f'Precision: {prec:.2f}, Recall: {rec:.2f}, F1-score: {f1:.2f}')

