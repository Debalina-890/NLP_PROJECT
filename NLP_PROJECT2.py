import streamlit as st
import nltk
import spacy
import pandas as pd
import matplotlib.pyplot as plt
import re

from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.stem import PorterStemmer, LancasterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from gensim.models import Word2Vec

# ===============================
# DOWNLOAD NLTK DATA
# ===============================
nltk.download("punkt")
nltk.download("stopwords")

# ===============================
# LOAD SPACY MODEL
# ===============================
nlp = spacy.load("en_core_web_sm")

# ===============================
# STREAMLIT CONFIG
# ===============================
st.set_page_config(
    page_title="NLP Preprocessing App",
    layout="wide"
)

# ===============================
# TITLE
# ===============================
st.title("NLP Preprocessing App")
st.write("TF-IDF and Word Embedding (Word2Vec based on TF-IDF words)")

# ===============================
# USER INPUT
# ===============================
text = st.text_area(
    "Enter text for NLP processing",
    height=150,
    placeholder="Example: Aman is the HOD of HIT and loves NLP!!! 2025 😊"
)

# ===============================
# SIDEBAR OPTIONS
# ===============================
option = st.sidebar.radio(
    "Select NLP Technique",
    [
        "Tokenization",
        "Text Cleaning",
        "Stemming",
        "Lemmatization",
        "TF-IDF",
        "Word Embedding"
    ]
)

# ===============================
# PROCESS
# ===============================
if st.button("Process Text"):

    if text.strip() == "":
        st.warning("Please enter some text.")

    # ===============================
    # TOKENIZATION
    # ===============================
    elif option == "Tokenization":
        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("Sentence Tokenization")
            st.write(sent_tokenize(text))

        with col2:
            st.subheader("Word Tokenization")
            st.write(word_tokenize(text))

        with col3:
            st.subheader("Character Tokenization")
            st.write(list(text))

    # ===============================
    # TEXT CLEANING (REGEX)
    # ===============================
    elif option == "Text Cleaning":
        text_lower = text.lower()
        cleaned_text = re.sub(r"[^a-zA-Z\s]", "", text_lower)
        cleaned_text = re.sub(r"\s+", " ", cleaned_text).strip()

        doc = nlp(cleaned_text)
        final_words = [token.text for token in doc if not token.is_stop]

        st.subheader("Cleaned Text")
        st.write(" ".join(final_words))

    # ===============================
    # STEMMING
    # ===============================
    elif option == "Stemming":
        words = word_tokenize(text)

        porter = PorterStemmer()
        lancaster = LancasterStemmer()

        df = pd.DataFrame({
            "Original Word": words,
            "Porter Stemmer": [porter.stem(w) for w in words],
            "Lancaster Stemmer": [lancaster.stem(w) for w in words]
        })

        st.dataframe(df, use_container_width=True)

    # ===============================
    # LEMMATIZATION
    # ===============================
    elif option == "Lemmatization":
        doc = nlp(text)

        df = pd.DataFrame(
            [(token.text, token.pos_, token.lemma_) for token in doc],
            columns=["Word", "POS", "Lemma"]
        )

        st.dataframe(df, use_container_width=True)

    # ===============================
    # TF-IDF
    # ===============================
    elif option == "TF-IDF":
        vectorizer = TfidfVectorizer(stop_words="english")
        X = vectorizer.fit_transform([text])

        df = pd.DataFrame({
            "Word": vectorizer.get_feature_names_out(),
            "TF-IDF Score": X.toarray()[0]
        }).sort_values(by="TF-IDF Score", ascending=False)

        st.subheader("TF-IDF Representation")
        st.dataframe(df, use_container_width=True)

        # Pie Chart
        df_top = df.head(10)
        fig, ax = plt.subplots()
        ax.pie(
            df_top["TF-IDF Score"],
            labels=df_top["Word"],
            autopct="%1.2f%%",
            startangle=90
        )
        ax.axis("equal")
        st.pyplot(fig)

    # ===============================
    #  WORD EMBEDDING
    # ===============================
    elif option == "Word Embedding":

        # ---------- REGEX CLEAN ----------
        text_lower = text.lower()
        cleaned_text = re.sub(r"[^a-z\s]", "", text_lower)
        cleaned_text = re.sub(r"\s+", " ", cleaned_text).strip()

        # ---------- TF-IDF ----------
        vectorizer = TfidfVectorizer(stop_words="english")
        X = vectorizer.fit_transform([cleaned_text])

        tfidf_words = vectorizer.get_feature_names_out()

        tfidf_df = pd.DataFrame({
            "Word": tfidf_words,
            "TF-IDF Score": X.toarray()[0]
        }).sort_values(by="TF-IDF Score", ascending=False)


        # ---------- WORD EMBEDDING ----------
        word_list = tfidf_df["Word"].tolist()

        if len(word_list) < 2:
            st.warning("Not enough TF-IDF words for Word Embedding.")
        else:
            model = Word2Vec(
                sentences=[word_list],
                vector_size=50,
                window=3,
                min_count=1
            )

            embedding_df = pd.DataFrame(
                model.wv.vectors,
                index=model.wv.index_to_key
            )

            st.subheader("Word Embedding Vectors (TF-IDF Words Only)")
            st.dataframe(embedding_df, use_container_width=True)

            st.info(
                f"Each TF-IDF word is represented as a {embedding_df.shape[1]}-dimensional vector"
            )
