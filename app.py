import pickle
import streamlit as st
import re # We'll use this for cleaning text

# --- Load the pre-trained model and vectorizer ---
try:
    model = pickle.load(open("spam_model.pkl", "rb"))
    cv = pickle.load(open("vectorizer.pkl", "rb"))
except FileNotFoundError:
    st.error("Error: The model or vectorizer file was not found.")
    st.info("Please make sure 'spam_model.pkl' and 'vectorizer.pkl' are in the same folder as this script.")
    st.stop()

# --- Preprocessing function ---
# This is the new function to clean the user input.
def preprocess_text(text):
    # Remove all non-alphanumeric characters and convert to lowercase
    cleaned_text = re.sub(r'[^a-zA-Z0-9\s]', '', text.lower())
    # Split the text into individual words (tokens)
    words = cleaned_text.split()
    
    # Filter out words that are not in the model's vocabulary
    # This prevents gibberish from confusing the model.
    filtered_words = [word for word in words if word in cv.vocabulary_]
    
    # Join the filtered words back into a single string for vectorization
    return " ".join(filtered_words)

# --- Set up the Streamlit app interface ---
st.set_page_config(
    page_title="Email Spam Filter",
    page_icon="📧"
)

st.title("Email Spam Filter")
st.markdown("Enter a message below and click 'Check' to see if it's spam.")

# --- Get user input ---
user_input = st.text_area("Enter email text here:")

# --- Prediction logic ---
if st.button("Check"):
    if user_input:
        # 1. Preprocess the user's input with the new function
        cleaned_input = preprocess_text(user_input)

        if not cleaned_input:
            st.info("The message you entered contains no recognizable words.")
            st.warning("Please enter a message with real words.")
        else:
            # 2. Vectorize the cleaned input
            transformed_input = cv.transform([cleaned_input])
    
            # 3. Make a prediction using the trained model
            prediction = model.predict(transformed_input)
    
            # 4. Display the result to the user
            if prediction[0] == 1:
                st.error("🚨 This is Spam")
                st.info("The model has classified this message as spam.")
            else:
                st.success("✅ This is Not Spam")
                st.info("The model has classified this message as not spam.")
    else:
        st.warning("Please enter some text to check.")

# --- Add a short footer/info section ---
st.markdown("---")
st.markdown("This app uses a simple machine learning model to classify messages.")
