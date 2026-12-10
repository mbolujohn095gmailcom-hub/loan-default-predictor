# 🏦 Loan Default Risk Predictor

An end-to-end machine learning web application that evaluates borrower financial and employment details to predict the probability of loan default in real time.

🔗 **Live Interactive App:** [Try the Loan Default Risk Predictor](https://streamlit.app)

---

## 📌 Project Overview
Credit risk evaluation is critical for banks, SACCOs, and digital lenders. This project preprocesses structured borrower data—including credit score, annual income, debt-to-income ratio, employment type, home ownership, and loan purpose—trains multiple supervised classification pipelines, and deploys a **Random Forest Classifier** as an interactive web application.

## 🛠️ Tech Stack & Models Evaluated
* **Programming & Data:** Python, Pandas, NumPy
* **Machine Learning:** Scikit-Learn (`RandomForestClassifier`, `LogisticRegression`, `DecisionTreeClassifier`, `KNeighborsClassifier`), `StandardScaler`, One-Hot Encoding
* **Deployment:** Streamlit Community Cloud, GitHub

## 📂 Repository Files
* `app.py` — Streamlit web interface and real-time default probability inference
* `loan_default_model_training.ipynb` — Exploratory data analysis, preprocessing, and model training notebook
* `loan_default_training_data.csv` — Training dataset used to fit the classification pipeline
* `requirements.txt` — Python dependencies for cloud deployment

## 🚀 Run Locally
```bash
git clone https://github.com
cd loan-default-predictor
pip install -r requirements.txt
streamlit run app.py
```
