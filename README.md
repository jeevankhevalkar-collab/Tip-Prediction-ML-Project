https://tip-prediction-ml-project-2901.streamlit.app/

# 💰 Tip Prediction - Machine Learning Project

## 📌 Project Overview

This project predicts the tip amount given by a customer based on restaurant billing information using Machine Learning Regression algorithms.

The goal is to analyze customer bills and understand the relationship between total bill, party size, time, day, and other features to predict tip amounts.

## 🎯 Project Objectives

- Perform Exploratory Data Analysis (EDA).
- Understand relationships between bill amount and tip.
- Clean and preprocess the dataset.
- Apply categorical encoding and numerical scaling.
- Train multiple Regression models.
- Compare model performance.
- Select the best-performing model.
- Predict tip amounts using a Streamlit application.

## 📂 Dataset Information

**Dataset Name:** tips.csv

### Features

| Feature | Description |
|---|---|
| total_bill | Total restaurant bill |
| sex | Customer gender |
| smoker | Whether customer is a smoker |
| day | Day of the week |
| time | Lunch or Dinner |
| size | Number of people in the party |
| tip | Tip amount (Target Variable) |

## 🎯 Target Variable

`tip`

The model predicts the tip amount based on the customer and billing details.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## ⚙️ Data Preprocessing

- Loaded and inspected the dataset.
- Checked missing values and duplicate records.
- Separated independent and dependent variables.
- Encoded categorical features.
- Scaled numerical features where required.
- Split data into training and testing sets.

## 🤖 Machine Learning Algorithms

The project uses Regression algorithms for tip prediction.

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor
- Extra Trees Regressor

The best-performing model is selected based on evaluation metrics.

## 📊 Model Evaluation Metrics

- MAE (Mean Absolute Error)
- MSE (Mean Squared Error)
- RMSE (Root Mean Squared Error)
- R² Score

## 📈 Streamlit Application Features

- **Dashboard:** Dataset overview and key statistics.
- **EDA:** Visual analysis of restaurant billing data.
- **Model Comparison:** Compare regression model performance.
- **Tip Prediction:** Predict tip amount using customer inputs.
- **Bulk Prediction:** Predict tip amounts for multiple records (if implemented).

## 📁 Project Structure

```text
Tip-Prediction-ML-Project/
│
├── tips.csv
├── train_model.py
├── app.py
├── best_model.pkl
├── model_info.json
├── model_comparison.csv
├── requirements.txt
└── README.md
```

## 📦 Installation

Clone the repository:

```bash
git clone https://github.com/jeevankhevalkar-collab/Tip-Prediction-ML-Project.git
```

Move into the project directory:

```bash
cd Tip-Prediction-ML-Project
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## ▶️ Run the Project

Train the model:

```bash
python train_model.py
```

Run the Streamlit application:

```bash
streamlit run app.py
```

## 🎯 Output

The application predicts the estimated tip amount based on the provided restaurant billing and customer information.

## 🔗 GitHub Repository

[Tip-Prediction-ML-Project](https://github.com/jeevankhevalkar-collab/Tip-Prediction-ML-Project)

## 👨‍💻 Author

**Jeevan Khevalkar**

BCA Graduate | Aspiring Data Analyst & Data Scientist
