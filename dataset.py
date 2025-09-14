import pandas as pd
import numpy as np

np.random.seed(42)
junctions = ['Junction A', 'Junction B', 'Junction C']

def generate_sample(row_count=1000):
    data = []
    for _ in range(row_count):
        junc = np.random.choice(junctions)
        car = np.random.randint(0, 100)
        bus = np.random.randint(0, 40)
        bike = np.random.randint(0, 80)
        truck = np.random.randint(0, 20)
        total = car + bus + bike + truck
        weather = np.random.choice(['Sunny', 'Rainy', 'Stormy'])
        temp = np.random.uniform(15, 40)
        if total < 50 and weather == 'Sunny':
            situation = 'Low'
        elif total < 110 and weather == 'Rainy':
            situation = 'Medium'
        elif total < 150 or weather == 'Stormy':
            situation = 'High'
        else:
            situation = 'Severe'
        data.append([junc, car, bus, bike, truck, total, weather, temp, situation])
    return pd.DataFrame(data, columns=[
        'Junction', 'CarCount', 'BusCount', 'BikeCount', 'TruckCount',
        'TotalVehicles', 'Weather', 'Temperature', 'TrafficSituation'
    ])

df = generate_sample()
df.to_csv('traffic_data.csv', index=False)
