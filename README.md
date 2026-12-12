# Loan Approval Prediction System

## Project Overview
The Loan Approval Prediction System is a Machine Learning-based application that predicts whether a loan application is likely to be Approved or Rejected based on applicant details.

The system analyzes financial information such as annual income, loan amount, CIBIL score, employment status, education, and asset values to generate a prediction.

## Objectives
- Predict loan approval using Machine Learning.
- Analyze applicant financial details.
- Use numerical CIBIL scores for credit assessment.
- Estimate monthly EMI and EMI-to-Income ratio.
- Display prediction results and model performance through an interactive dashboard.

## Technologies Used
- **Programming Language:** Python
- **Frontend:** Streamlit
- **Machine Learning:** Scikit-learn
- **Data Processing:** Pandas, NumPy
- **Visualization:** Plotly
- **Model Storage:** Joblib

## Dataset
- Dataset size: 4,269 records
- Number of features: 13 columns
- Target variable: Loan Status
- Input features include income, CIBIL score, loan amount, loan term, employment status, and asset values.

## Machine Learning Models
The project compares multiple Machine Learning algorithms:
- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting

The best-performing model is selected based on cross-validation performance.

## Key Features
- Loan approval prediction
- Numerical CIBIL score analysis
- EMI calculation based on an assumed annual interest rate
- EMI-to-Income ratio calculation
- Applicant financial analysis
- Model performance visualization
- Dataset exploration dashboard

## Project Structure
```text
Loan-Prediction/
│
├── app.py
├── train_model.py
├── utils.py
├── generate_data.py
├── requirements.txt
│
├── data/
│   ├── loan_approval_dataset.csv
│   └── loan_data.csv
│
└── model/
    ├── loan_model.joblib
    └── metrics.json
```

## Installation and Execution

### 1. Clone the Repository
```bash
git clone https://github.com/Ragavi01-2005/Loan_Prediction_App.git
```

### 2. Navigate to the Project Folder
```bash
cd Loan_Prediction_App
```

### 3. Create a Virtual Environment
```bash
python -m venv .venv
```

### 4. Activate the Environment
```bash
.venv\Scripts\activate
```

### 5. Install Dependencies
```bash
pip install -r requirements.txt
```

### 6. Train the Machine Learning Model
```bash
python train_model.py
```

### 7. Run the Application
```bash
streamlit run app.py
```

## EMI-to-Income Calculation
The application estimates monthly EMI using the loan amount, selected repayment period, and assumed annual interest rate.

**EMI-to-Income Ratio:**

Monthly EMI / Monthly Income × 100

The assumed interest rate is used for the EMI calculation and is not an input feature of the trained Machine Learning model.

## Disclaimer
This application is developed for educational and academic purposes. Predictions are model estimates and do not represent official bank decisions or guaranteed loan approvals.