import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("StudentPerformanceFactors.csv")  # Change filename if needed

# View first rows
print(df.head())

# Basic info
print(df.info())

# Summary statistics
print(df.describe())

# Check missing values
print(df.isnull().sum())

# Drop duplicates
df = df.drop_duplicates()

# Fill missing values (example: fill with median for numerical, mode for categorical)
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = df[col].fillna(df[col].mode()[0])
    else:
        df[col] = df[col].fillna(df[col].median())

# Verify cleaning
print(df.isnull().sum())



# Histogram of final scores
plt.figure(figsize=(6,4))
sns.histplot(df['Exam_Score'], bins=20, kde=True, color='blue')
plt.title("Distribution of Exam Scores")
plt.show()

# Relationship: Study Hours vs Exam Score
plt.figure(figsize=(6,4))
sns.scatterplot(x=df['Study_Hours'], y=df['Exam_Score'])
plt.title("Study Hours vs Exam Score")
plt.xlabel("Study Hours")
plt.ylabel("Exam Score")
plt.show()

# Heatmap for correlations
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()



from sklearn.model_selection import train_test_split

# Example: Selecting relevant features
features = ['Study_Hours', 'Sleep_Hours', 'Attendance', 'Participation']
target = 'Exam_Score'

X = df[features]
y = df[target]

# Train-test split (80-20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)




from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Train model
lr = LinearRegression()
lr.fit(X_train, y_train)

# Predictions
y_pred = lr.predict(X_test)

# Evaluation
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("Linear Regression Results:")
print(f"RMSE: {rmse:.2f}")
print(f"R² Score: {r2:.2f}")

# Compare actual vs predicted
plt.figure(figsize=(6,4))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Scores")
plt.ylabel("Predicted Scores")
plt.title("Actual vs Predicted Exam Scores (Linear Regression)")
plt.plot([y.min(), y.max()], [y.min(), y.max()], color='red')
plt.show()



from sklearn.preprocessing import PolynomialFeatures

# Polynomial Features
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

# Train polynomial regression
poly_model = LinearRegression()
poly_model.fit(X_poly, y_train)

# Predict
y_poly_pred = poly_model.predict(X_test_poly)

# Evaluation
poly_mse = mean_squared_error(y_test, y_poly_pred)
poly_rmse = np.sqrt(poly_mse)
poly_r2 = r2_score(y_test, y_poly_pred)

print("\nPolynomial Regression Results:")
print(f"RMSE: {poly_rmse:.2f}")
print(f"R² Score: {poly_r2:.2f}")





# Try with only Study_Hours and Attendance
features_exp = ['Study_Hours', 'Attendance']
X_exp = df[features_exp]
y_exp = df[target]

X_train_exp, X_test_exp, y_train_exp, y_test_exp = train_test_split(X_exp, y_exp, test_size=0.2, random_state=42)

lr_exp = LinearRegression()
lr_exp.fit(X_train_exp, y_train_exp)
y_exp_pred = lr_exp.predict(X_test_exp)

print("Experiment Model R²:", r2_score(y_test_exp, y_exp_pred))



print("\nSummary of Model Performances:")
print(f"Linear Regression R²: {r2:.2f}")
print(f"Polynomial Regression R²: {poly_r2:.2f}")



