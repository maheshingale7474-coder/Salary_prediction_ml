
import streamlit as st
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder

st.title("Salary Prediction App")

# Load the trained Random Forest Regressor model
try:
    model = joblib.load('best_model_random_forest.pkl')
except FileNotFoundError:
    st.error("Model file 'best_model_random_forest.pkl' not found. Please ensure it's in the same directory.")
    st.stop()

# --- Recreate LabelEncoders for categorical features ---
# IMPORTANT: These lists of unique values MUST match exactly what the LabelEncoder saw during model training.
# If these lists are incorrect, the predictions will be wrong.
# You might need to retrieve the exact unique values from your original training data.

# Gender
gender_encoder = LabelEncoder()
gender_options = ['Female', 'Male'] # Based on observation in the notebook
gender_encoder.fit(gender_options) # Fit the encoder

# Education Level
# These are inferred from common education levels and partially from visible data.
# Please ensure this list is exhaustive and matches your training data's unique 'Education Level' values.
education_options = [
    "Associate's Degree",
    "Bachelor's",
    "Bachelor's Degree",
    "College Degree",
    "High School",
    "Master's",
    "Master's Degree",
    "PhD",
    "Some College",
    "Vocational School"
]
education_encoder = LabelEncoder()
education_encoder.fit(education_options) # Fit the encoder

# Job Title - This list is likely incomplete and needs to be replaced with ALL unique job titles
# from your original training dataset to ensure correct encoding.
# For demonstration, a few common ones are listed.
job_title_options = [
    "Software Engineer", "Data Analyst", "Senior Manager", "Sales Associate", "Director",
    "Marketing Manager", "Product Manager", "HR Manager", "Financial Analyst",
    "IT Support", "Software Developer", "Project Manager", "Data Scientist",
    "Operations Manager", "Sales Manager", "Business Analyst", "Marketing Specialist",
    "UX Designer", "Accountant", "Customer Service Rep", "Web Developer"
    # ... Add ALL unique job titles from your original dataset here ...
]
# It's crucial that this list contains every unique Job Title encountered during training.
job_title_encoder = LabelEncoder()
job_title_encoder.fit(job_title_options) # Fit the encoder

st.sidebar.header("User Input Features")

def user_input_features():
    age = st.sidebar.slider("Age", 20, 65, 30)
    gender = st.sidebar.selectbox("Gender", gender_options)
    education_level = st.sidebar.selectbox("Education Level", education_options)
    job_title = st.sidebar.selectbox("Job Title", job_title_options)
    years_of_experience = st.sidebar.slider("Years of Experience", 0, 40, 5)

    data = {
        'Age': age,
        'Gender': gender_encoder.transform([gender])[0], # Encode selected gender
        'Education Level': education_encoder.transform([education_level])[0], # Encode selected education
        'Job Title': job_title_encoder.transform([job_title])[0], # Encode selected job title
        'Years of Experience': years_of_experience
    }
    features = pd.DataFrame(data, index=[0])
    return features

df_input = user_input_features()

st.subheader("User Input")
st.write(df_input)

if st.button("Predict Salary"):
    # Make prediction
    prediction = model.predict(df_input)

    st.subheader("Predicted Salary")
    st.write(f"The predicted salary is: ${prediction[0]:,.2f}")

st.markdown("---")
st.markdown("""
**Important Note for Categorical Features:**
The `LabelEncoder` mappings for 'Education Level' and especially 'Job Title' are crucial for accurate predictions.
The lists used in this app (`education_options` and `job_title_options`) are based on assumptions or partial data.
For production use, you must ensure these lists contain *all* unique values from your *original training dataset*
and that the `LabelEncoder`s are fitted on these exact lists.
Ideally, the fitted `LabelEncoder` objects themselves should have been saved during training and loaded here.
""")
