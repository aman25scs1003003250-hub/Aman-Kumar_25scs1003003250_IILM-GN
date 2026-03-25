import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix


data = {
    'Temperature': [25, 32, 28, 35, 22, 30, 27, 33, 20, 31],
    'Humidity':    [70, 40, 60, 30, 80, 50, 65, 35, 85, 45],
    'Wind':        [10, 25, 12, 30, 8, 20, 14, 28, 6, 18],
    'Rain':        [5, 0, 3, 0, 10, 2, 4, 0, 15, 1],
    'Fire':        ['No', 'Yes', 'No', 'Yes', 'No', 'Yes', 'No', 'Yes', 'No', 'Yes']
}


df = pd.DataFrame(data)

X = df[['Temperature', 'Humidity', 'Wind', 'Rain']]
y = df['Fire']


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = RandomForestClassifier(n_estimators=100, random_state=42)

 
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("🔥 Wildfire Prediction System 🔥")
print("-----------------------------------")
print(f"Accuracy: {accuracy * 100:.2f}%")
print("Confusion Matrix:")
print(cm)


new_data = pd.DataFrame([[29, 45, 20, 1]], 
                        columns=['Temperature', 'Humidity', 'Wind', 'Rain'])

prediction = model.predict(new_data)

print("\n🌲 New Data Prediction (Fire = Yes/No):", prediction[0])