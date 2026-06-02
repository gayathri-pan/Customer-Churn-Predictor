from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib, pandas as pd
from preprocess import preprocess


df, encoders = preprocess(pd.read_csv('../data/WA_Fn-UseC_-Telco-Customer-Churn.csv'))
X = df.drop('Churn', axis=1)
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

sm = SMOTE(random_state=42)
X_res, y_res = sm.fit_resample(X_train, y_train)
model = RandomForestClassifier(n_estimators=200, random_state=42)

model.fit(X_res, y_res)
print(model.feature_names_in_)
print(classification_report(y_test, model.predict(X_test)))
joblib.dump(list(X.columns), "../model/features.pkl")
joblib.dump(model, '../model/model.pkl')
joblib.dump(encoders, '../model/encoders.pkl')
print('Model saved!')
print("Encoders saved!")