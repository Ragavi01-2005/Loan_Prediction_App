import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 1500

df = pd.DataFrame({
    "Loan_ID": [f"LP{i:06d}" for i in range(N)],
    "Gender": rng.choice(["Male", "Female"], N, p=[0.8, 0.2]),
    "Married": rng.choice(["Yes", "No"], N, p=[0.65, 0.35]),
    "Dependents": rng.choice(["0", "1", "2", "3+"], N, p=[0.57, 0.17, 0.16, 0.10]),
    "Education": rng.choice(["Graduate", "Not Graduate"], N, p=[0.78, 0.22]),
    "Self_Employed": rng.choice(["Yes", "No"], N, p=[0.14, 0.86]),
    "ApplicantIncome": rng.lognormal(8.5, 0.55, N).round(0),
    "CoapplicantIncome": np.where(rng.random(N) < 0.4, 0, rng.lognormal(7.6, 0.7, N)).round(0),
    "Loan_Amount_Term": rng.choice([120, 180, 240, 300, 360, 480], N, p=[0.03, 0.07, 0.03, 0.05, 0.80, 0.02]),
    "Credit_History": rng.choice([1.0, 0.0], N, p=[0.84, 0.16]),
    "Property_Area": rng.choice(["Urban", "Semiurban", "Rural"], N, p=[0.33, 0.38, 0.29]),
})
total = df.ApplicantIncome + df.CoapplicantIncome
df["LoanAmount"] = (total * rng.uniform(0.02, 0.06, N)).round(0).clip(9, 700)

emi_ratio = (df.LoanAmount * 1000 / df.Loan_Amount_Term) / total
score = (
    -1.2
    + 3.6 * df.Credit_History
    - 4.0 * emi_ratio
    + 0.5 * (df.Property_Area == "Semiurban")
    + 0.3 * (df.Married == "Yes")
    + 0.25 * (df.Education == "Graduate")
    - 0.15 * df.Dependents.eq("3+")
    + rng.normal(0, 0.6, N)
)
df["Loan_Status"] = np.where(1 / (1 + np.exp(-score)) > 0.5, "Y", "N")

# Add some missing values like the real dataset has
for col, frac in [("Gender", .02), ("Married", .01), ("Dependents", .02),
                  ("Self_Employed", .05), ("LoanAmount", .03),
                  ("Loan_Amount_Term", .02), ("Credit_History", .08)]:
    df.loc[rng.random(N) < frac, col] = np.nan

df.to_csv("data/loan_data.csv", index=False)
print(f"Saved data/loan_data.csv  {df.shape}  approval rate: {(df.Loan_Status=='Y').mean():.1%}")
