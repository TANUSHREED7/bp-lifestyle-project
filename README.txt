BP Lifestyle Impact Project
==========================================

Project Title:
Lifestyle-Based Blood Pressure Prediction and Recommendation System

------------------------------------------
Project Structure:
------------------------------------------
- data/       : Contains NHANES raw (.xpt) files and processed dataset
- notebooks/  : Scripts for data preprocessing, feature engineering, and model training
- results/    : Generated graphs and PDF reports
- app.py      : Streamlit web application
- requirements.txt : Required Python libraries

------------------------------------------
Project Description:
------------------------------------------
This project predicts systolic (SBP) and diastolic (DBP) blood pressure 
based on lifestyle factors such as:

- Age
- Body Mass Index (BMI)(by entering height and weight)
- Waist circumference
- Dietary salt intake
- Physical activity level
- Sleep quality

The system provides personalized blood pressure prediction, 
lifestyle impact analysis, health advisory warnings, and 
automated PDF report generation.

------------------------------------------
Dataset:
------------------------------------------
NHANES (National Health and Nutrition Examination Survey)
Public Health Dataset

------------------------------------------
Machine Learning Model:
------------------------------------------
Final Model Used:
Gradient Boosting Regressor

Train-Test Split:
80% Training
20% Testing

------------------------------------------
Model Performance:
------------------------------------------

SBP Prediction:
- R² Score  : 0.158
- RMSE      : 16.55 mmHg
- MAE       : 12.57 mmHg

DBP Prediction:
- R² Score  : 0.083
- RMSE      : 10.83 mmHg
- MAE       : 8.32 mmHg

------------------------------------------
System Features:
------------------------------------------
- Blood Pressure Prediction (SBP & DBP)
- What-if Lifestyle Impact Analysis
- Risk Warning Module
- Personalized Recommendation Engine
- Graphical Visualization
- Downloadable PDF Report

------------------------------------------
How to Run:
------------------------------------------
1. Install required libraries:
   pip install -r requirements.txt

2. Run the application:
   streamlit run app.py
