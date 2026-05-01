import streamlit as st
import pandas as pd
import numpy as np
import faiss
import pickle
from sklearn.preprocessing import normalize

# -------------------------------
# LOAD ARTIFACTS (IMPORTANT)
# -------------------------------
@st.cache_resource
def load_all():
    index = faiss.read_index("artifacts/vehicles.index")
    
    with open("artifacts/vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
      
    df = pd.read_csv("artifacts/vehicles_meta.csv")
    
    return index, vectorizer, df

index, vectorizer, df = load_all()

# -------------------------------
# SEARCH FUNCTION
# -------------------------------
def search(query, top_k=5):
    q_vec = vectorizer.transform([query]).toarray().astype("float32")
    q_vec = normalize(q_vec)

    distances, indices = index.search(q_vec, top_k)

    results = df.iloc[indices[0]].copy()
    results["similarity_score"] = distances[0]

    return results

# -------------------------------
# UI
# -------------------------------
st.title("Vehicle Similarity Search")
st.write("Find similar cars using AI")

query = st.text_input("Enter your car query:")

top_k = st.slider("Number of results", 1, 10, 5)

if st.button("Search"):
    if query.strip() == "":
        st.warning("Please enter a query!")
    else:
        results = search(query, top_k)
        st.success("Results found!")
        st.dataframe(results)