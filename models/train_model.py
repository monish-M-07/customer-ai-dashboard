# import pandas as pd
# from sklearn.model_selection import train_test_split
# from sklearn.ensemble import RandomForestRegressor
# import joblib

# # Load dataset
# data = pd.read_excel("C:/Users/monis/OneDrive/Desktop/capstone/dataset/Mall_Customers (1).xlsx")

# # Features: Age and Annual Income
# X = data.iloc[:, [2, 3]].values   # Age, Annual Income
# y = data.iloc[:, 4].values        # Spending Score

# # Split dataset
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# # Train model
# model = RandomForestRegressor(n_estimators=100, random_state=42)
# model.fit(X_train, y_train)

# # Save pretrained model
# joblib.dump(model, "models/spending_model.pkl")

# print("Pretrained model saved as 'spending_model.pkl'")



# ------------------------------------
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import os

# Create models directory
os.makedirs("models", exist_ok=True)

print("\n" + "="*70)
print("TRAINING ADVANCED RANDOM FOREST MODEL WITH FEATURE ENGINEERING")
print("="*70)

# Load dataset (FIXED PATH - relative to current directory)
print("\nLoading dataset...")
data = pd.read_excel("../dataset/Mall_Customers (1).xlsx")
print(f"✓ Data loaded: {len(data)} customers")

# Encode Gender
print("\nEncoding Gender...")
le = LabelEncoder()
data["Gender"] = le.fit_transform(data["Gender"])
print(f"✓ Gender encoded: {dict(zip(le.classes_, le.transform(le.classes_)))}")

# Save LabelEncoder for later use in predictions
joblib.dump(le, "models/label_encoder.pkl")
print("✓ LabelEncoder saved")

# Feature Engineering
print("\nCreating engineered features...")
data["Income_Age_Ratio"] = data["Annual Income (k$)"] / data["Age"]
data["Age_Squared"] = data["Age"] ** 2
print("✓ Income_Age_Ratio created")
print("✓ Age_Squared created")

# Features & Target
X = data[[
    "Gender",
    "Age",
    "Annual Income (k$)",
    "Income_Age_Ratio",
    "Age_Squared"
]]
y = data["Spending Score (1-100)"]

print(f"\n✓ Features: {list(X.columns)}")
print(f"✓ Target: Spending Score")
print(f"✓ Data shape: {X.shape}")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\n✓ Train set: {len(X_train)} samples")
print(f"✓ Test set: {len(X_test)} samples")

# Pipeline
print("\nCreating ML Pipeline (StandardScaler + RandomForest)...")
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("rf", RandomForestRegressor(random_state=42))
])
print("✓ Pipeline created")

# Hyperparameter tuning
print("\nStarting GridSearchCV (this may take a few minutes)...")
param_grid = {
    "rf__n_estimators": [100, 200],
    "rf__max_depth": [None, 10, 20],
    "rf__min_samples_split": [2, 5],
    "rf__min_samples_leaf": [1, 2]
}

print(f"Testing {len(param_grid['rf__n_estimators']) * len(param_grid['rf__max_depth']) * len(param_grid['rf__min_samples_split']) * len(param_grid['rf__min_samples_leaf'])} combinations...")

grid = GridSearchCV(
    pipeline,
    param_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1,
    verbose=1
)
grid.fit(X_train, y_train)

# Best model
best_model = grid.best_estimator_
print("\n✓ Training completed!")

# Evaluation
print("\n" + "="*70)
print("MODEL PERFORMANCE")
print("="*70)
y_pred = best_model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\n📊 Mean Absolute Error (MAE): {mae:.4f}")
print(f"📊 R² Score: {r2:.4f}")
print(f"\n🏆 Best Parameters: {grid.best_params_}")

# Save model
model_path = "models/spending_model.pkl"
joblib.dump(best_model, model_path)
print(f"\n✓ Model saved to: {model_path}")

# Test predictions
print("\n" + "="*70)
print("TESTING MODEL WITH SAMPLE PREDICTIONS")
print("="*70)

# Test cases with different genders
test_cases = [
    {"gender": "Male", "age": 25, "income": 30},
    {"gender": "Female", "age": 35, "income": 80},
    {"gender": "Male", "age": 50, "income": 50},
    {"gender": "Female", "age": 22, "income": 100},
]

for case in test_cases:
    # Encode gender
    gender_encoded = le.transform([case["gender"]])[0]
    
    # Calculate engineered features
    income_age_ratio = case["income"] / case["age"]
    age_squared = case["age"] ** 2
    
    # Create feature vector
    X_test_case = [[
        gender_encoded,
        case["age"],
        case["income"],
        income_age_ratio,
        age_squared
    ]]
    
    # Predict
    predicted_score = best_model.predict(X_test_case)[0]
    
    print(f"\n{case['gender']}, Age {case['age']}, Income ${case['income']}k")
    print(f"  → Predicted Spending Score: {predicted_score:.2f}")

print("\n" + "="*70)
print("✅ TRAINING COMPLETED SUCCESSFULLY!")
print("="*70)
print(f"\nFiles created:")
print(f"  • {model_path} (Trained pipeline)")
print(f"  • models/label_encoder.pkl (Gender encoder)")
print("\nYou can now use this model in your Flask app!")
print("="*70 + "\n")