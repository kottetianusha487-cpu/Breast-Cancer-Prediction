# 🩺 AI-Based Breast Cancer Prediction System

## 📌 Project Overview

This project is a Machine Learning-based web application developed to predict whether a breast tumor is **Benign** or **Malignant** using medical diagnostic data.

The main aim of this project is to assist in the early identification of breast cancer by analyzing tumor-related features with the help of Machine Learning algorithms. Early prediction can help improve medical decision-making and awareness.

The application is built using:
- Python
- Flask
- Scikit-learn
- HTML/CSS

The system takes tumor feature values as input from the user and provides a prediction result through a simple web interface.

---

# 🎯 Objectives of the Project

- To study how Machine Learning can be used in healthcare applications
- To analyze breast cancer diagnostic data
- To build a prediction model with good accuracy
- To create a user-friendly web application for prediction
- To understand the complete ML workflow from preprocessing to deployment

---

# ⚙️ Features

✅ Predicts whether tumor is benign or malignant  
✅ Machine Learning-based prediction system  
✅ Simple and clean user interface  
✅ Real-time prediction using Flask  
✅ Data preprocessing and feature scaling  
✅ Multiple model testing and comparison  
✅ Educational healthcare application  

---

# 🧠 Machine Learning Models Used

Different Machine Learning algorithms were explored during development:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

Among these, the **Random Forest Classifier** produced the best accuracy and was selected as the final model.

---

# 📊 Dataset Information

The project uses the **Breast Cancer Wisconsin Dataset** available in the Scikit-learn library.

### Dataset Details:
- Total Records: 569
- Features: 30
- Output Classes:
  - Benign
  - Malignant

The dataset contains several medical measurements related to cell nuclei obtained from breast mass images.

---

# 🛠️ Technologies Used

## Programming Language
- Python

## Libraries
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Pickle

## Web Framework
- Flask

## Frontend
- HTML
- CSS

## Development Tools
- VS Code
- GitHub

---

# 📂 Project Structure

```bash
Breast-Cancer-Prediction/
│
├── app/
│   ├── templates/
│   │   └── index.html
│   └── app.py
│
├── models/
│   ├── cancer_model.pkl
│   └── scaler.pkl
│
├── notebooks/
│   ├── cancer_analysis.py
│   └── test_setup.py
│
├── data/
├── requirements.txt
└── README.md
