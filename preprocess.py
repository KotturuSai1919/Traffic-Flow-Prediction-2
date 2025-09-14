import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import pandas as pd

# Load and preprocess data
df = pd.read_csv('traffic_data.csv')

le_junc = LabelEncoder()
le_weather = LabelEncoder()
le_situ = LabelEncoder()

df['Junction_enc'] = le_junc.fit_transform(df['Junction'])
df['Weather_enc'] = le_weather.fit_transform(df['Weather'])
df['Situation_enc'] = le_situ.fit_transform(df['TrafficSituation'])

X = df[['Junction_enc', 'CarCount', 'BusCount', 'BikeCount', 'TruckCount',
        'TotalVehicles', 'Weather_enc', 'Temperature']]
y = df['Situation_enc']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
clf = RandomForestClassifier()
clf.fit(X_train, y_train)

# Save model and encoders
joblib.dump(clf, 'rf_model.pkl')
joblib.dump(le_junc, 'le_junc.pkl')
joblib.dump(le_weather, 'le_weather.pkl')
joblib.dump(le_situ, 'le_situ.pkl')

print("Model and Label Encoders saved successfully.")


from sklearn.metrics import confusion_matrix
import joblib

# After predicting on test data
y_pred = clf.predict(X_test)
cm = confusion_matrix(y_test, y_pred)

joblib.dump(cm, 'cm.pkl')

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib

y_pred = clf.predict(X_test)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average='weighted')
rec = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')

joblib.dump(acc, 'acc.pkl')
joblib.dump(prec, 'prec.pkl')
joblib.dump(rec, 'rec.pkl')
joblib.dump(f1, 'f1.pkl')
