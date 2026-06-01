import pickle
from pathlib import Path

import streamlit as st

MODELS = Path(__file__).parent / "models"

st.set_page_config(page_title="Movie Recommender", page_icon="🎬")
st.title("🎬 Movie Recommender")


@st.cache_resource
def load_artifacts():
    with open(MODELS / "movies.pkl", "rb") as f:
        movies = pickle.load(f)
    with open(MODELS / "similarity.pkl", "rb") as f:
        similarity = pickle.load(f)
    return movies, similarity


movies, similarity = load_artifacts()

selected = st.selectbox("Select a movie", movies["title"].values)

if st.button("Recommend"):
    idx = movies[movies["title"] == selected].index[0]
    ranked = sorted(enumerate(similarity[idx]), reverse=True, key=lambda x: x[1])[1:6]
    st.subheader("You might also like:")
    for i, score in ranked:
        st.write(f"• {movies.iloc[i].title}  _(similarity: {score:.3f})_")
