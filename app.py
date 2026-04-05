import streamlit as st
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳", layout="centered")

@st.cache_resource
def load_data_and_train_model():
    # loading the dataset in pandas dataframe
    Credit_card_data = pd.read_csv('creditcard.csv')

    # seperating the dataset for analysis
    legit = Credit_card_data[Credit_card_data.Class==0]
    fraud = Credit_card_data[Credit_card_data.Class==1]

    # Under sampling
    legit_sample = legit.sample(n=492, random_state=2)
    newdataset = pd.concat([legit_sample , fraud], axis=0)

    X = newdataset.drop(columns='Class', axis=1)
    Y = newdataset['Class']

    X_train , X_test , Y_train , Y_test = train_test_split(X , Y , test_size=0.2 , stratify=Y, random_state=2)

    # Model Training Logistic Regression
    Model = LogisticRegression(max_iter=10000)
    Model.fit(X_train, Y_train)
    
    return Model, X.columns

with st.spinner('Loading data and training model...'):
    Model, feature_names = load_data_and_train_model()

st.title("Credit Card Fraud Detection Model 💳")
st.write("This application uses your fully trained Logistic Regression model to detect fraudulent credit card transactions. You can enter the feature values manually below.")

st.subheader("Transaction Features Input")
st.caption("Enter the transaction details (Time, V1-V28 PCA features, and Amount) to check if it's Legitimate or Fraudulent.")

# Group inputs into columns for better layout
num_columns = 3
columns = st.columns(num_columns)

input_data = []

# Distribute the 30 features across the columns
for i, feature in enumerate(feature_names):
    col = columns[i % num_columns]
    with col:
        # Provide a default value of 0.0 for easier testing
        val = st.number_input(f"{feature}", value=0.0, format="%.6f")
        input_data.append(val)

st.write("---")

if st.button("Predict Transaction", type="primary"):
    input_df = pd.DataFrame([input_data], columns=feature_names)
    prediction = Model.predict(input_df)
    
    st.subheader("Prediction Result")
    if prediction[0] == 0:
        st.success("✅ The transaction is **Legitimate**.")
    else:
        st.error("🚨 Warning: The transaction is **Fraudulent**!")
