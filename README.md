# Public Transport Delay Risk Prediction System

## About the Project

This is my college project, in which I am working on predicting the risk of bus delays using Machine Learning. I am using historical bus delay data to understand delay patterns and build a model that can predict delay risk based on the available information.

I have collected the dataset, cleaned it, and trained a Machine Learning model. Now I am working on the remaining parts of the project, including model evaluation, the Streamlit application, and testing.

## Dataset

I am using the Bus Breakdown and Delays dataset from NYC Open Data.

**Dataset link:** https://data.cityofnewyork.us/Transportation/Bus-Breakdown-and-Delays/ez4e-fazm

The dataset contains information about bus delays, routes, reasons for delays, boroughs, and the number of students on the bus.

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Streamlit
- Joblib
- Jupyter Notebook
- GitHub

## Work Completed So Far

- Selected the project topic and collected the dataset.
- Cleaned the dataset and prepared it for analysis.
- Started exploring the data to understand bus delay patterns.
- Worked on feature engineering and preparing the data for Machine Learning.
- Trained a Machine Learning model using Python.
- Saved the trained model and feature columns for future use.
- Evaluated the trained model using classification metrics and a confusion matrix.

## Model Evaluation

The trained Machine Learning model was evaluated using Accuracy, Precision, Recall, and F1 Score.

### Evaluation Metrics

| Metric | Score |
|---|---:|
| Accuracy | 0.6239 (62.39%) |
| Precision | 0.6264 (62.64%) |
| Recall | 0.6350 (63.50%) |
| F1 Score | 0.6307 (63.07%) |

### Confusion Matrix

The confusion matrix obtained during model evaluation is:

```text
[[67361 42588]
 [41046 71406]]
```

### Confusion Matrix Interpretation

| Metric | Value |
|---|---:|
| True Negative (TN) | 67,361 |
| False Positive (FP) | 42,588 |
| False Negative (FN) | 41,046 |
| True Positive (TP) | 71,406 |

- **True Negative:** Correctly predicted negative cases.
- **False Positive:** Negative cases incorrectly predicted as positive.
- **False Negative:** Positive cases incorrectly predicted as negative.
- **True Positive:** Correctly predicted positive cases.

The model achieved an accuracy of 62.39%, indicating moderate predictive performance. Further improvements can be made through feature engineering, hyperparameter tuning, and testing different Machine Learning algorithms.

## Current Progress

Currently, I have completed the dataset cleaning and model training. I have also evaluated the model using classification metrics and a confusion matrix.

I am working on evaluating the model further and connecting it with my Streamlit application so that users can enter the required details and get a bus delay risk prediction.

## Project Files

- `Project2_final(2).ipynb` – Notebook containing the project work.
- `cleaned_bus_data.csv` – Cleaned dataset.
- `delay_risk_model.pkl` – Saved trained model.
- `feature_columns.pkl` – Saved feature column names used by the model.
- `app.py` – Streamlit application.
- `requirements.txt` – Required Python libraries.

## What I Plan to Do Next

- Improve model performance using suitable techniques.
- Connect the saved model to the Streamlit application.
- Create a simple interface for entering inputs and viewing predictions.
- Add charts to show useful information about bus delays.
- Test the application and fix any errors.
- Complete the project report and deploy the application.

## Future Improvements

In the future, I would like to explore the use of real-time traffic, GPS, and weather information to improve the system.
