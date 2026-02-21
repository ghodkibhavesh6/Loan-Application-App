import pandas as pd
import numpy as np

#load the dataset
df = pd.read_csv('loan application data.csv')

#process the dataset
from sklearn.preprocessing import LabelEncoder
encoders = {}
for col in df.columns:
    if df[col].dtype == 'object':
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le
        
#select the feature and label
X = df.drop('loan_status', axis=1)
y = df['loan_status']

#split the dataset for training and testing
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2)

#select the model and train
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier()
model.fit(X_train, y_train)

import pickle
pickle.dump(model, open("loan_model.pkl", "wb"))
pickle.dump(encoders, open("encoders.pkl", "wb"))

print("Model trained")


