# import streamlit as st
# import numpy as np
# import tensorflow as tf
# from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
# import pandas as pd
# import pickle

# # Load the trained model
# model = tf.keras.models.load_model('model.h5')

# # Load the encoders and scaler
# with open('label_encoder_gender.pkl', 'rb') as file:
#     label_encoder_gender = pickle.load(file)

# with open('onehot_encoder_geo.pkl', 'rb') as file:
#     onehot_encoder_geo = pickle.load(file)

# with open('scaler.pkl', 'rb') as file:
#     scaler = pickle.load(file)


# ## streamlit app
# st.title('Customer Churn PRediction')

# # User input
# geography = st.selectbox('Geography', onehot_encoder_geo.categories_[0])
# gender = st.selectbox('Gender', label_encoder_gender.classes_)
# age = st.slider('Age', 18, 92)
# balance = st.number_input('Balance')
# credit_score = st.number_input('Credit Score')
# estimated_salary = st.number_input('Estimated Salary')
# tenure = st.slider('Tenure', 0, 10)
# num_of_products = st.slider('Number of Products', 1, 4)
# has_cr_card = st.selectbox('Has Credit Card', [0, 1])
# is_active_member = st.selectbox('Is Active Member', [0, 1])

# # Prepare the input data
# input_data = pd.DataFrame({
#     'CreditScore': [credit_score],
#     'Gender': [label_encoder_gender.transform([gender])[0]],
#     'Age': [age],
#     'Tenure': [tenure],
#     'Balance': [balance],
#     'NumOfProducts': [num_of_products],
#     'HasCrCard': [has_cr_card],
#     'IsActiveMember': [is_active_member],
#     'EstimatedSalary': [estimated_salary]
# })

# # One-hot encode 'Geography'
# geo_encoded = onehot_encoder_geo.transform([[geography]]).toarray()
# geo_encoded_df = pd.DataFrame(geo_encoded, columns=onehot_encoder_geo.get_feature_names_out(['Geography']))

# # Combine one-hot encoded columns with input data
# input_data = pd.concat([input_data.reset_index(drop=True), geo_encoded_df], axis=1)

# # Scale the input data
# input_data_scaled = scaler.transform(input_data)


# # Predict churn
# prediction = model.predict(input_data_scaled)
# prediction_proba = prediction[0][0]

# st.write(f'Churn Probability: {prediction_proba:.2f}')

# if prediction_proba > 0.5:
#     st.write('The customer is likely to churn.')
# else:
#     st.write('The customer is not likely to churn.')

import streamlit as st
import numpy as np
import tensorflow as tf
import pandas as pd
import pickle

st.set_page_config(page_title="Customer Churn Prediction", layout="centered")

# Minimal styling: tighter spacing, quieter chrome, one accent colour
st.markdown(
    """
    <style>
    .block-container {padding-top: 2.5rem; max-width: 820px;}
    #MainMenu, footer, header {visibility: hidden;}
    h1 {font-size: 1.7rem !important; font-weight: 600 !important; letter-spacing: -0.01em;}
    h3 {font-size: 1.05rem !important; font-weight: 600 !important;}
    div[data-testid="stForm"] {border: 1px solid #e5e7eb; border-radius: 6px; padding: 1.5rem;}
    div[data-testid="stFormSubmitButton"] > button {
        border-radius: 4px; font-weight: 500; width: 100%;
    }
    .result {
        border-left: 4px solid var(--c);
        padding: .6rem 1rem;
        margin: .5rem 0 1rem 0;
    }
    .result .figure {font-size: 2rem; font-weight: 600; line-height: 1.2;}
    .result .text {color: #4b5563; font-size: .95rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model("model.h5")
    with open("label_encoder_gender.pkl", "rb") as f:
        label_encoder_gender = pickle.load(f)
    with open("onehot_encoder_geo.pkl", "rb") as f:
        onehot_encoder_geo = pickle.load(f)
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    return model, label_encoder_gender, onehot_encoder_geo, scaler


model, label_encoder_gender, onehot_encoder_geo, scaler = load_artifacts()

st.title("Customer Churn Prediction")
st.caption("Estimate the probability that a bank customer will leave, based on their profile.")

yes_no = lambda x: "Yes" if x == 1 else "No"

with st.form("churn_form", border=False):
    st.subheader("Customer")
    c1, c2 = st.columns(2)
    geography = c1.selectbox("Geography", onehot_encoder_geo.categories_[0])
    gender = c2.selectbox("Gender", label_encoder_gender.classes_)
    age = c1.slider("Age", 18, 92, 35)
    tenure = c2.slider("Tenure (years)", 0, 10, 5)

    st.subheader("Account")
    c3, c4 = st.columns(2)
    credit_score = c3.number_input("Credit score", min_value=300, max_value=900, value=650)
    num_of_products = c4.slider("Number of products", 1, 4, 1)
    balance = c3.number_input("Balance", min_value=0.0, value=0.0, step=1000.0, format="%.2f")
    estimated_salary = c4.number_input(
        "Estimated salary", min_value=0.0, value=50000.0, step=1000.0, format="%.2f"
    )
    has_cr_card = c3.radio("Has credit card", [1, 0], format_func=yes_no, horizontal=True)
    is_active_member = c4.radio("Active member", [1, 0], format_func=yes_no, horizontal=True)

    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    input_data = pd.DataFrame(
        {
            "CreditScore": [credit_score],
            "Gender": [label_encoder_gender.transform([gender])[0]],
            "Age": [age],
            "Tenure": [tenure],
            "Balance": [balance],
            "NumOfProducts": [num_of_products],
            "HasCrCard": [has_cr_card],
            "IsActiveMember": [is_active_member],
            "EstimatedSalary": [estimated_salary],
        }
    )

    geo_encoded = onehot_encoder_geo.transform([[geography]]).toarray()
    geo_encoded_df = pd.DataFrame(
        geo_encoded, columns=onehot_encoder_geo.get_feature_names_out(["Geography"])
    )
    input_data = pd.concat([input_data.reset_index(drop=True), geo_encoded_df], axis=1)
    input_data_scaled = scaler.transform(input_data)

    prediction = model.predict(input_data_scaled, verbose=0)
    prediction_proba = float(prediction[0][0])

    if prediction_proba > 0.5:
        colour, message = "#b91c1c", "The customer is likely to churn."
    else:
        colour, message = "#15803d", "The customer is not likely to churn."

    st.subheader("Result")
    st.markdown(
        f"""
        <div class="result" style="--c:{colour}">
            <div class="figure">{prediction_proba:.1%}</div>
            <div class="text">{message}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(min(max(prediction_proba, 0.0), 1.0))
    st.caption("Churn probability. Threshold for a positive prediction is 50%.")