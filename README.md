# Diabetes-Prediction-Model
🩺 Diabetes Prediction App  A Machine Learning based web application built with Streamlit to predict whether a person is likely to have diabetes based on health parameters. The project compares multiple classification algorithms and allows users to interactively test predictions through a simple and user-friendly interface.  


# Project Explanation

📂 Dataset File — `diabetes.csv`

This CSV file contains medical data used to train and test the machine learning models.
The dataset includes several health-related features of patients and an `Outcome` column that indicates whether a person has diabetes or not.

# 📌Features in the Dataset

* **Pregnancies** → Number of pregnancies
* **Glucose** → Glucose level in blood
* **BloodPressure** → Blood pressure value
* **SkinThickness** → Thickness of skin fold
* **Insulin** → Insulin level
* **BMI** → Body Mass Index
* **DiabetesPedigreeFunction** → Genetic diabetes likelihood
* **Age** → Age of patient
* **Outcome** → Target variable (0 = No Diabetes, 1 = Diabetes)

The dataset is used for:

* Training machine learning models
* Testing prediction accuracy
* Making real-time diabetes predictions in the Streamlit app

---
# 🧠 Application File — `model.py`

This is the main Python application file that builds and runs the Diabetes Prediction System using Streamlit.

---

# Main Functionalities of `model.py`

## 1️⃣ Importing Required Libraries

The file imports:

* `NumPy`
* `Pandas`
* `Streamlit`
* `Matplotlib`
* Scikit-learn models and utilities

These libraries are used for:

* Data handling
* Visualization
* Machine learning
* Web app interface

---
Feature scaling is applied to normalize the dataset values.

This improves:

* Model performance
* Prediction accuracy
* Training efficiency

---
## 5️⃣ Machine Learning Models Used

The project compares four different classifiers:

### ✅ Support Vector Machine (SVM)

Used for classification with a linear kernel.

### ✅ Logistic Regression

A popular statistical classification algorithm.

### ✅ Decision Tree

Tree-based classification model.

### ✅ Random Forest

An ensemble learning algorithm using multiple decision trees.

---
## 7️⃣ Accuracy Evaluation

The app calculates:

* Training Accuracy
* Testing Accuracy

Using:

```python
accuracy_score()
```

The best-performing model is automatically identified.

---

## 6️⃣ Streamlit Web Interface

The project creates an interactive web application using Streamlit.

### Main Sections of the App

#### 📊 Data Exploration

Displays:

* Dataset preview
* Target variable distribution graph

#### 🔮 Prediction Section

Users can:

* Enter health details using sliders
* Select a machine learning model
* Predict diabetes status

#### ℹ️ Model Information

Displays:

* Accuracy of all models
* Best performing model

---

## 9️⃣ Prediction System

The app:

1. Takes user input
2. Scales the values
3. Sends data to the selected model
4. Predicts whether the person has diabetes
5. Displays confidence percentage

---

# Technologies Used

* Python
* Streamlit
* Scikit-learn
* Pandas
* NumPy
* Matplotlib

---

# Overall Purpose of the Project

This project is designed to:

* Compare multiple machine learning algorithms
* Predict diabetes based on medical data
* Provide an interactive healthcare prediction system
* Demonstrate machine learning deployment using Streamlit
