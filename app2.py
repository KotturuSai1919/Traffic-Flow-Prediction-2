import streamlit as st
import numpy as np
import joblib
import time

# Load model and encoders
clf = joblib.load('rf_model.pkl')
le_junc = joblib.load('le_junc.pkl')
le_weather = joblib.load('le_weather.pkl')
le_situ = joblib.load('le_situ.pkl')

st.title("City Junction Traffic Predictor")

# Initialize session state
if 'started' not in st.session_state:
    st.session_state['started'] = False
if 'simulated_data' not in st.session_state:
    st.session_state['simulated_data'] = {}

def simulate_features(junc, seed):
    np.random.seed(seed)
    car = np.random.randint(20, 100)
    bus = np.random.randint(5, 30)
    bike = np.random.randint(10, 70)
    truck = np.random.randint(0, 20)
    total = car + bus + bike + truck
    weather = np.random.choice(['Sunny', 'Rainy', 'Stormy'])
    temp = np.random.uniform(15, 40)
    return car, bus, bike, truck, total, weather, temp

# Step 1: Initial Predict Traffic button
if not st.session_state['started']:
    if st.button('Predict Traffic'):
        st.session_state['started'] = True

# Step 2: Show junction select and submit after start
if st.session_state['started']:
    junction_name = st.selectbox('Select Junction', le_junc.classes_)

    if st.button('Submit'):
        seed = int(time.time()) + hash(junction_name) % 123456
        st.session_state['simulated_data'] = simulate_features(junction_name, seed)

    if st.session_state['simulated_data']:
        car, bus, bike, truck, total, weather, temp = st.session_state['simulated_data']

        st.subheader(f'Automatically fetched inputs for {junction_name}:')
        st.write(f'CarCount: {car}')
        st.write(f'BusCount: {bus}')
        st.write(f'BikeCount: {bike}')
        st.write(f'TruckCount: {truck}')
        st.write(f'Total Vehicles: {total}')
        st.write(f'Weather: {weather}')
        st.write(f'Temperature (°C): {temp:.1f}')

        # Prediction happens only on submit
        if st.button('Predict'):
            X_input = np.array([[le_junc.transform([junction_name])[0], car, bus, bike, truck, total,
                                le_weather.transform([weather])[0], temp]])
            pred = clf.predict(X_input)
            situation = le_situ.inverse_transform([pred[0]])[0]

            st.markdown(f'## Predicted Traffic Situation: **{situation}**')
            colors = {'Low': 'green', 'Medium': 'orange', 'High': 'red', 'Severe': 'purple'}
            color = colors.get(situation, 'black')
            st.markdown(f'<span style="color:{color};font-size:50px;">●</span>', unsafe_allow_html=True)
