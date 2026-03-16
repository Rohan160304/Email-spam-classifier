import streamlit as st
from model import predict_spam

st.title("Email Spam Classifier")

message = st.text_area("Paste your email message here", height=200)

if st.button("Check Email"):

    if message.strip() != "":

        result = predict_spam(message)

        if result == "Spam":
            st.error("⚠️ Spam Email Detected")

        else:
            st.success("✅ This Email is Safe (Not Spam)")

    else:
        st.warning("Please enter an email message")