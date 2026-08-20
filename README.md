# Flight-Delay-Prediction
Predictive analytics model for predicting flight delays using historical flight data and Random Forest classification.

# Flight Delay Prediction Using Historical Data

## Project Overview

This project focuses on predicting whether a flight will be delayed or not using historical flight data and Machine Learning.

A Random Forest Classification model is used to analyze different flight-related features and predict the flight delay status.

## Objective

The main objective of this project is to:

- Analyze historical flight data
- Preprocess the dataset for Machine Learning
- Predict flight delays using Random Forest Classification
- Evaluate the model performance
- Visualize the prediction results

## Dataset

The project uses historical flight data containing information such as:

- Year
- Quarter
- Month
- Day of Month
- Day of Week
- Scheduled Departure Time
- Cancelled
- Diverted
- Distance
- Distance Group
- Air Time
- Reporting Airline
- Origin Airport
- Destination Airport

The target variable is:

`is_delay`

Where:

- `0` = Not Delayed
- `1` = Delayed

A sample dataset is included in this repository. The complete dataset is not included because of its large file size.

## Data Preprocessing

The following preprocessing steps were performed:

1. Selected relevant features from the dataset.
2. Separated the target variable from the input features.
3. Identified categorical features.
4. Applied One-Hot Encoding to categorical variables.
5. Split the dataset into training and testing sets.
6. Used 80% of the data for training and 20% for testing.

## Machine Learning Model

### Random Forest Classifier

A Random Forest Classification algorithm was used to predict flight delays.

The model was trained using the preprocessed historical flight data.

### Improved Model

A second Random Forest model was created using:

`class_weight="balanced"`

This was used to handle the class imbalance between delayed and non-delayed flights.

## Model Results

### Original Random Forest Model

**Accuracy: 78.64%**

### Improved Random Forest Model

**Accuracy: 75.55%**

Although the improved model has a lower overall accuracy, it provides better recall for the delayed-flight class, which is important when identifying flights that are actually delayed.

## Visualizations

The project includes the following visualizations:

### Confusion Matrix

The confusion matrix shows the correctly and incorrectly predicted flight delay classes.

### Actual vs Predicted

This visualization compares the actual flight delay counts with the predicted flight delay counts.

## Project Files

- `flight_delay_prediction.py` – Python source code for preprocessing, model training, prediction and visualization.
- `flight_delay_sample.xlsx` – Sample flight dataset.
- `confusion_matrix.png` – Confusion matrix visualization.
- `actual_vs_predicted.png` – Actual vs predicted visualization.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Matplotlib
- Microsoft Excel
- GitHub

## Conclusion

This project demonstrates how historical flight data can be used to build a Machine Learning model for flight delay prediction.

The Random Forest model achieved an accuracy of **78.64%** on the test dataset. The project also demonstrates data preprocessing, 
model evaluation, class imbalance handling and visualization of prediction results.

##Author

Baumika Ramanathan
