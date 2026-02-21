import streamlit as st
import pandas as pd
import pickle

st.title("Loan Approval Prediction")

try:
    model = pickle.load(open("loan_model.pkl", "rb"))
    encoders = pickle.load(open("encoders.pkl", "rb"))
except:
    st.error("Model files not found")
    st.stop()

# Inputs
age = st.number_input("Age", 18, 100, 25)
income = st.number_input("Income", 0, 1000000, 50000)
loan_amt = st.number_input("Loan Amount", 0, 1000000, 10000)
credit_score = st.number_input("Credit Score", 300, 850, 650)

gender = st.selectbox("Gender", list(encoders["person_gender"].classes_))
education = st.selectbox("Education", list(encoders["person_education"].classes_))
home = st.selectbox("Home Ownership", list(encoders["person_home_ownership"].classes_))
intent = st.selectbox("Loan Intent", list(encoders["loan_intent"].classes_))
prev_default = st.selectbox("Previous Default", list(encoders["previous_loan_defaults_on_file"].classes_))

if st.button("Predict"):
    data = pd.DataFrame([[
        age,
        encoders["person_gender"].transform([gender])[0],
        encoders["person_education"].transform([education])[0],
        income,
        2,
        encoders["person_home_ownership"].transform([home])[0],
        loan_amt,
        encoders["loan_intent"].transform([intent])[0],
        10,
        0.3,
        3,
        credit_score,
        encoders["previous_loan_defaults_on_file"].transform([prev_default])[0]
    ]], columns=[
        'person_age','person_gender','person_education','person_income',
        'person_emp_exp','person_home_ownership','loan_amnt','loan_intent',
        'loan_int_rate','loan_percent_income','cb_person_cred_hist_length',
        'credit_score','previous_loan_defaults_on_file'
    ])

    pred = model.predict(data)[0]

    if pred == 1:
        st.success("Loan Approved")
    else:
        st.error("Loan Not Approved")