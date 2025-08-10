# src/preprocessing.py

import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

def clean_data(df):
    """
    Clean the input DataFrame:
    - Remove duplicates
    - Handle missing values
    - Encode categorical target
    - Standardize numeric features
    """

    # 1. Drop duplicate rows
    df = df.drop_duplicates()

    # 2. Drop rows where target ('species') is missing
    df = df.dropna(subset=['species'])

    # 3. Impute numeric missing values with mean
    df.fillna(df.mean(numeric_only=True), inplace=True)

    # 4. Encode species column
    le = LabelEncoder()
    df.loc[:, 'species_encoded'] = le.fit_transform(df['species'])

    # 5. Select numeric feature columns (excluding 'species' and 'species_encoded')
    feature_cols = df.select_dtypes(include='number').columns.drop('species_encoded', errors='ignore')

    # 6. Scale numeric features
    scaler = StandardScaler()
    df_scaled = pd.DataFrame(scaler.fit_transform(df[feature_cols]), columns=feature_cols)

    # 7. Add encoded labels back
    df_scaled['species'] = df['species'].values
    df_scaled['species_encoded'] = df['species_encoded'].values

    return df_scaled
