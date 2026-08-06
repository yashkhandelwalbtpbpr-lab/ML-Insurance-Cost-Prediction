import joblib 
import streamlit as st
# import numpy as np

model = joblib.load("insurance_model.joblib")
poly = joblib.load("poly_transformer.joblib")
st.header("Insurance Prediction App")
age = st.number_input(label= "Enter Age", min_value=10, value= 30 ,max_value=70, step=1, placeholder="Enter the Age")
weight = st.number_input(label = "Enter Weight in kgs", 
                         min_value=0.0, max_value=200.0, value=70.0, step= 0.5, placeholder="Enter the weight" 
                         )
height_feet = st.number_input(label="feet part of height: ", min_value=1, max_value=12, value=5)
height_inches = st.number_input(label="Inch part of height: ", min_value=0, max_value=11)
height_mtrs = height_feet*0.3048 + height_inches*0.0254
bmi = weight/(height_mtrs**2)
childern = st.selectbox(
    "Select Number of Children", (0,1,2,3,4,5)

)
smoker = st.selectbox(
    "Smoking status", ("Yes","No")

)
smoker_num = 1 if smoker=="Yes" else 0

test_data = [[age, bmi, childern, smoker_num]]

if st.button("Submit") == True:
    poly_data = poly.transform(test_data)
    y_pred_sqrt = model.predict(poly_data)[0]
    y_pred = round(y_pred_sqrt**2,2)
    st.markdown(f"###Your insurance premium is ${y_pred}")
