
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# LOAD DATASET
# =========================
df = pd.read_csv("dataset/student-mat.csv", sep=';')

# Style
sns.set_style("whitegrid")

# =========================
# 1. DATASET OVERVIEW
# =========================
print(df.head())
print(df.info())
print(df.describe())

# =========================
# 2. DISTRIBUTION OF FINAL GRADES
# =========================
plt.figure(figsize=(8,5))
sns.histplot(df['G3'], bins=20, kde=True)
plt.title('Distribution of Final Grades (G3)')
plt.xlabel('Final Grade')
plt.ylabel('Count')
plt.show()

# =========================
# 3. STUDY TIME VS FINAL GRADE
# =========================
plt.figure(figsize=(8,5))
sns.boxplot(x='studytime', y='G3', data=df)
plt.title('Study Time vs Final Grade')
plt.xlabel('Study Time')
plt.ylabel('Final Grade')
plt.show()

# =========================
# 4. FAILURES VS FINAL GRADE
# =========================
plt.figure(figsize=(8,5))
sns.boxplot(x='failures', y='G3', data=df)
plt.title('Past Failures vs Final Grade')
plt.xlabel('Number of Failures')
plt.ylabel('Final Grade')
plt.show()

# =========================
# 5. ABSENCES VS FINAL GRADE
# =========================
plt.figure(figsize=(8,5))
sns.scatterplot(x='absences', y='G3', data=df)
plt.title('Absences vs Final Grade')
plt.xlabel('Absences')
plt.ylabel('Final Grade')
plt.show()

# =========================
# 6. GOING OUT VS FINAL GRADE
# =========================
plt.figure(figsize=(8,5))
sns.boxplot(x='goout', y='G3', data=df)
plt.title('Going Out Frequency vs Final Grade')
plt.xlabel('Going Out Frequency')
plt.ylabel('Final Grade')
plt.show()

# =========================
# 7. ALCOHOL CONSUMPTION ANALYSIS
# =========================
plt.figure(figsize=(8,5))
sns.boxplot(x='Walc', y='G3', data=df)
plt.title('Weekend Alcohol Consumption vs Final Grade')
plt.xlabel('Weekend Alcohol Consumption')
plt.ylabel('Final Grade')
plt.show()

# =========================
# 8. PARENT EDUCATION ANALYSIS
# =========================
plt.figure(figsize=(8,5))
sns.boxplot(x='Medu', y='G3', data=df)
plt.title('Mother Education vs Final Grade')
plt.xlabel('Mother Education Level')
plt.ylabel('Final Grade')
plt.show()

# =========================
# 9. CORRELATION HEATMAP
# =========================
plt.figure(figsize=(12,8))

numeric_df = df.select_dtypes(include=['int64', 'float64'])

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap='coolwarm',
    fmt='.2f'
)

plt.title('Correlation Heatmap')
plt.show()

# =========================
# 10. G1 & G2 IMPACT ON G3
# =========================
plt.figure(figsize=(8,5))
sns.scatterplot(x='G1', y='G3', data=df)
plt.title('G1 vs Final Grade')
plt.xlabel('G1 Score')
plt.ylabel('G3 Score')
plt.show()

plt.figure(figsize=(8,5))
sns.scatterplot(x='G2', y='G3', data=df)
plt.title('G2 vs Final Grade')
plt.xlabel('G2 Score')
plt.ylabel('G3 Score')
plt.show()

print("EDA Completed Successfully!")
