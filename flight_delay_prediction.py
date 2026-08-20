import pandas as pd

# Load the smaller dataset
df = pd.read_excel("flight_delay_sample.xlsx")

# Select useful features for prediction
features = [
    "Year",
    "Quarter",
    "Month",
    "Day of Month",
    "Day Of Week",
    "CRSDepTime",
    "Cancelled",
    "Diverted",
    "Distance",
    "DistanceGroup",
    "AirTime",
    "Reporting_Airline",
    "Origin",
    "Dest"
]

# Create feature dataset
X = df[features]

# Create target variable
y = df["is_delay"]

# Display the selected features
print("Selected Features:")
print(X.head())

# Display target values
print("\nTarget Variable:")
print(y.head())

# Display dataset shape
print("\nFeature Dataset Shape:")
print(X.shape)

print("\nTarget Dataset Shape:")
print(y.shape)

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

# Identify categorical columns
categorical_features = [
    "Reporting_Airline",
    "Origin",
    "Dest"
]

# Create preprocessing step
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ],
    remainder="passthrough"
)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Apply encoding to the data
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print("\nTraining Data Shape:")
print(X_train_processed.shape)

print("\nTesting Data Shape:")
print(X_test_processed.shape)

print("\nData preprocessing completed successfully!")

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Create the Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

# Train the model
print("\nTraining the Random Forest model...")
model.fit(X_train_processed, y_train)

print("Model training completed successfully!")

# Make predictions on test data
y_pred = model.predict(X_test_processed)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:")
print(f"{accuracy * 100:.2f}%")

# Display classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Improved Random Forest Model
# Handling class imbalance using class_weight="balanced"

improved_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

print("\nTraining the Improved Random Forest model...")

# Train the improved model
improved_model.fit(X_train_processed, y_train)

print("Improved model training completed successfully!")

# Make predictions
y_pred_improved = improved_model.predict(X_test_processed)

# Calculate improved accuracy
improved_accuracy = accuracy_score(y_test, y_pred_improved)

print("\nImproved Model Accuracy:")
print(f"{improved_accuracy * 100:.2f}%")

# Display improved classification report
print("\nImproved Classification Report:")
print(classification_report(y_test, y_pred_improved))

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

# Create confusion matrix
cm = confusion_matrix(y_test, y_pred_improved)

# Display confusion matrix
plt.figure(figsize=(7, 5))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Not Delayed", "Delayed"]
)

disp.plot(cmap="Blues")

plt.title("Flight Delay Prediction - Confusion Matrix")
plt.tight_layout()

# Save the visualization
plt.savefig("confusion_matrix.png")

# Show the visualization
plt.show()

print("\nConfusion Matrix visualization saved successfully!")


# Actual vs Predicted Flight Delay Visualization

plt.figure(figsize=(8, 5))

# Count actual and predicted values
actual_counts = [
    (y_test == 0).sum(),
    (y_test == 1).sum()
]

predicted_counts = [
    (y_pred_improved == 0).sum(),
    (y_pred_improved == 1).sum()
]

labels = ["Not Delayed", "Delayed"]

x = range(len(labels))

plt.bar(
    [i - 0.2 for i in x],
    actual_counts,
    width=0.4,
    label="Actual"
)

plt.bar(
    [i + 0.2 for i in x],
    predicted_counts,
    width=0.4,
    label="Predicted"
)

plt.xticks(x, labels)
plt.xlabel("Flight Status")
plt.ylabel("Number of Flights")
plt.title("Actual vs Predicted Flight Delay")
plt.legend()

plt.tight_layout()

# Save visualization
plt.savefig("actual_vs_predicted.png")

# Show visualization
plt.show()

print("Actual vs Predicted visualization saved successfully!")