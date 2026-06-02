import pandas as pd
from sklearn.preprocessing import LabelEncoder

def preprocess(df):
    df = df.drop('customerID', axis=1)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').fillna(0)
    df['Churn'] = (df['Churn'] == 'Yes').astype(int)
    encoders = {}
    for col in df.select_dtypes('object').columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le
        
    return df, encoders
