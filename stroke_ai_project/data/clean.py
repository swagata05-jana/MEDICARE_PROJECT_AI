import pandas as pd
import numpy as np

# Load the available dataset
df = pd.read_csv('healthcare-dataset-stroke-data.csv')
print("Initial shape:", df.shape)
print("\nMissing values before cleaning:\n", df.isnull().sum()[df.isnull().sum() > 0])

# 1. Drop the 'id' column as it has no predictive power
if 'id' in df.columns:
    df = df.drop('id', axis=1)
    
# 2. Handle missing values
# Impute missing 'bmi' values with the median
if 'bmi' in df.columns:
    df['bmi'] = df['bmi'].fillna(df['bmi'].median())
    
# 3. Handle data anomalies
# The 'gender' column has a single 'Other' value. We drop it to prevent encoding noise.
if 'gender' in df.columns:
    df = df[df['gender'] != 'Other']
    
# 4. Encode Categorical Variables
categorical_cols = df.select_dtypes(include=['object']).columns
df_clean = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# 5. Convert boolean columns from get_dummies to integers (0 and 1)
for col in df_clean.columns:
    if df_clean[col].dtype == 'bool':
        df_clean[col] = df_clean[col].astype(int)
        
# Save the cleaned dataset
cleaned_filename = 'cleaned_stroke_data.csv'
df_clean.to_csv(cleaned_filename, index=False)

print("\nMissing values after cleaning:\n", df_clean.isnull().sum().sum())
print("\nFinal shape:", df_clean.shape)
print("\nColumns after encoding:\n", df_clean.columns.tolist())