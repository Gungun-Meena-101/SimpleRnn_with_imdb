import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import load_model

##Load the iDMB dataset word index
word_index=imdb.get_word_index()
reverse_word_index={value: key for key,value in word_index.items()}

# Load the pre-trained model with Relu activation
model=load_model('simple_rnn_imdb.h5')

#Step 2 :Helper Functions
#Function to decode reviews
def decode_review(encoded_review):
    return " ".join([reverse_word_index.get(i - 3, '?') for i in encoded_review])

#Function to preprocess user input - MATCHING TRAINING FORMAT
def preprocess_text(text):
    """
    Convert text to match training format exactly:
    - Use IMDB word_index directly (no +3 offset)
    - Unknown words become 2
    - Pad/truncate to 500 like training
    """
    words = text.lower().split()
    
    # Encode using word_index directly (this matches training)
    # In training, IMDB load_data already uses these indices
    encoded_review = []
    for word in words:
        idx = word_index.get(word, 2)  # 2 = unknown word in IMDB
        if idx < 10000 and idx > 2:  # Keep only valid vocab indices
            encoded_review.append(idx)
    
    # If no valid words, use padding
    if not encoded_review:
        encoded_review = [2] * 5
    
    # Pad to 500 (matching training maxlen=500)
    padded_review = sequence.pad_sequences([encoded_review], maxlen=500)
    return padded_review

###Step 3: Prediction Function
def predict_sentiment(review_text):             
    preprocessed_input = preprocess_text(review_text)   
    prediction = model.predict(preprocessed_input, verbose=0)
    score = prediction[0][0]
        
        # Use 0.5 threshold for classification
        # Scores near 0 = more negative, scores near 1 = more positive
    sentiment = 'Positive' if score > 0.5 else 'Negative'
    return sentiment, score

import streamlit as st
##streamlit.app
st.title('IMDB Movie Review Sentiment Analysis')
st.write("Enter a movie review to predict its sentiment (Positive/Negative).")

#user input
user_review = st.text_area("Movie Review:")  

if st.button('predict sentiment'):
    preprocessed_input=preprocess_text(user_review)

    #Make prediction
    prediction=model.predict(preprocessed_input)
    sentiment='positive' if prediction[0][0] > 0.5 else 'negative'

    #Display Result
    st.write(f"Prediction sentimenr:{sentiment}")
    st.write(f"Prediction score:{prediction[0][0]:.4f}")

else:

    st.write("Please enter a review and click the button to predict sentiment.")
