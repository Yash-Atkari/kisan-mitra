import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# 1. Load Data
print("Loading Crop Data...")
try:
    # Ensure the CSV name matches exactly what you downloaded
    df = pd.read_csv("Crop_recommendation.csv")
    print(f"Data Loaded. Found {len(df)} records.")
except FileNotFoundError:
    print("Error: 'Crop_recommendation.csv' not found. Check the file name!")
    exit()

# 2. Preprocessing (Converting 'Rice', 'Maize' to Numbers 0, 1...)
le = LabelEncoder()
df['label_encoded'] = le.fit_transform(df['label'])

# Features (Inputs) and Target (Output)
X = df[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']]
y = df['label_encoded']

# 3. Train the Model
print("Training Random Forest Model...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)
print(f"Model Trained Successfully! Accuracy: {accuracy*100:.2f}%")

# 4. Save the "Brain"
artifacts = {
    'model': model,
    'le': le
}
with open('farmer_model.pkl', 'wb') as f:
    pickle.dump(artifacts, f)
print("Saved 'farmer_model.pkl'. Ready for the App!")
