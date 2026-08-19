import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

# Load directly from your CSV file instead of SQLite
df = pd.read_csv("customers-selected-columns.csv")

# 2. Data Wrangling & Feature Engineering
df['Date_of_Birth'] = pd.to_datetime(df['Date_of_Birth'], format='%d-%m-%Y')
df['Email_Domain'] = df['Email'].str.split('@').str[1]

# 3. Statistical Calculations via NumPy
age_array = df['Age'].to_numpy()
p25, p50, p75 = np.percentile(age_array, [25, 50, 75])
age_std = np.std(age_array)

print(f"Age Quartiles - 25th: {p25}, Median: {p50}, 75th: {p75}")
print(f"Age Standard Deviation: {age_std:.2f}")

# 4. Visual Dashboard
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

sns.histplot(ax=axes[0, 0], data=df, x='Age', kde=True, bins=30, color='skyblue')
axes[0, 0].set_title('Customer Age Distribution', fontsize=12, fontweight='bold')

sns.countplot(ax=axes[0, 1], data=df, x='Age_Group', hue='Gender', palette='Set2')
axes[0, 1].set_title('Age Group Breakdown by Gender', fontsize=12, fontweight='bold')

top_states = df['State'].value_counts().head(10).reset_index()
sns.barplot(ax=axes[1, 0], data=top_states, x='count', y='State', palette='Blues_r')
axes[1, 0].set_title('Top 10 States by Customer Count', fontsize=12, fontweight='bold')
axes[1, 0].set_xlabel('Total Customers')

df['Gender'].value_counts().plot.pie(
    ax=axes[1, 1], autopct='%1.1f%%', colors=['#66b3ff', '#ff9999'], startangle=90
)
axes[1, 1].set_title('Gender Distribution Share', fontsize=12, fontweight='bold')
axes[1, 1].set_ylabel('')

plt.tight_layout()
plt.show()