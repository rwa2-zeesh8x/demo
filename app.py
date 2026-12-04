import streamlit as st
import pandas as pd
import pickle

with open('house_pipeline.pkl','rb') as file:
    model = pickle.load(file)

st.header("House price prediction app")

area = st.number_input(label='Input area of house',min_value=100,max_value=6000)
bedroom = st.number_input(label='Input bedroom of house')
bathroom = st.number_input(label='Input bathroom of house')
age = st.number_input(label='age of house')
location = st.radio('Select location',['Ahmedabad','Surat','Vadodara'])

new_house = pd.DataFrame({
    "Area": [area],
    "Bedrooms": [bedroom],
    "Bathrooms": [bathroom],
    "Age": [age],
    "Location": [location]
})

response = model.predict(new_house)
st.write(response)