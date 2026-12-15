# Credit Card Customer Churn Prediction

## Project Overview

This project predicts whether a credit card customer belongs
to the existing or attrited customer class using Machine Learning.

## Algorithm

Random Forest Classifier

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Flask
- Joblib
- HTML
- CSS

## Model Information

- Algorithm: Random Forest Classifier
- Number of estimators: 200
- Maximum depth: 20
- Class weight: Balanced
- Random state: 42
- Selected features: 20
- Test accuracy: Approximately 95.76%

## Project Structure

ML_Assignment_4/
- app.py
- churn_deployment_model.pkl
- requirements.txt
- README.md
- templates/
  - index.html

## Installation

Install the required packages:

pip install -r requirements.txt

## Run the Application

Open the terminal in the project directory.

Run:

python app.py

Open the following URL in your browser:

http://127.0.0.1:5000

## Prediction Process

1. Enter customer information.
2. Submit the customer details.
3. The saved preprocessing pipeline transforms the inputs.
4. SelectKBest selects the 20 important features.
5. Random Forest predicts the customer class.
6. The prediction is displayed on the webpage.

## Model Evaluation

Test Accuracy: Approximately 95.76%

## Author

Silpa S Kumar