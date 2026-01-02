import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# -------------------- PAGE CONFIG --------------------
st.set_page_config(
    page_title="Sentiment Analysis Web App",
    page_icon="💬",
    layout="wide"
)

# -------------------- LOAD MODEL --------------------
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# -------------------- SIDEBAR --------------------
st.sidebar.title("🔍 Navigation")
menu = st.sidebar.radio(
    "Go to",
    ["Home", "Predict Sentiment", "Visualizations", "About"]
)

# -------------------- HOME PAGE --------------------
if menu == "Home":
    st.title("💬 Sentiment Analysis Web App")
    st.markdown(
        """
        This **Machine Learning-based Sentiment Analysis application**
        predicts whether a given review is **Positive** or **Negative**.

        ### 🔧 Built With
        - Python
        - Machine Learning
        - NLP (TF-IDF)
        - Streamlit
        """
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Model", "Logistic Regression")
    col2.metric("Vectorizer", "TF-IDF")
    col3.metric("Deployment", "Streamlit Cloud")

# -------------------- PREDICTION PAGE --------------------
elif menu == "Predict Sentiment":
    st.title("🧠 Predict Sentiment")

    user_input = st.text_area(
        "✍️ Enter your review below:",
        height=150,
        placeholder="Example: This product is amazing and works perfectly!"
    )

    if st.button("🔮 Predict"):
        if user_input.strip() == "":
            st.warning("⚠️ Please enter some text.")
        else:
            vectorized_text = vectorizer.transform([user_input])
            prediction = model.predict(vectorized_text)[0]

            if prediction == 1:
                st.success("😊 Positive Sentiment")
            else:
                st.error("😠 Negative Sentiment")

# -------------------- VISUALIZATION PAGE --------------------
elif menu == "Visualizations":
    st.title("📊 Model Visualizations")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Sentiment Distribution")
        img1 = "output/sentiment_distribution.png"
        st.image(img1, use_container_width=True)

    with col2:
        st.subheader("Confusion Matrix")
        img2 = "output/confusion_matrix.png"
        st.image(img2, use_container_width=True)

# -------------------- ABOUT PAGE --------------------
elif menu == "About":
    st.title("👩‍💻 About This Project")

    st.markdown(
        """
        **Sentiment Analysis Web App**  
        Developed as a Machine Learning mini-project.

        ### 🎯 Objectives
        - Understand NLP fundamentals  
        - Apply ML classification  
        - Build interactive ML web apps  

        ### 👩‍🎓 Author
        **Lakshita Sharma**  
        Final Year B.Tech Student  
        Aspiring Software Developer
        """
    )

# -------------------- FOOTER --------------------
st.markdown(
    """
    <hr>
    <center>
    Made with ❤️ using Streamlit | © 2025
    </center>
    """,
    unsafe_allow_html=True
)
