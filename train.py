import ast
import pickle
import sys
from pathlib import Path

import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)


def convert(text):
    return [i["name"] for i in ast.literal_eval(text)]


def convert_cast(text, limit=3):
    out = []
    for i in ast.literal_eval(text):
        if len(out) == limit:
            break
        out.append(i["name"])
    return out


def fetch_director(text):
    for i in ast.literal_eval(text):
        if i["job"] == "Director":
            return [i["name"]]
    return []


def collapse(items):
    return [str(x).replace(" ", "") for x in items]


def main():
    movies = pd.read_csv(DATA / "tmdb_5000_movies.csv")
    credits = pd.read_csv(DATA / "tmdb_5000_credits.csv")
    print(f"movies: {movies.shape}, credits: {credits.shape}")

    movies = movies.merge(credits, on="title")
    movies = movies[["movie_id", "title", "overview", "genres", "keywords", "cast", "crew"]]
    movies = movies.dropna().reset_index(drop=True)

    movies["genres"] = movies["genres"].apply(convert)
    movies["keywords"] = movies["keywords"].apply(convert)
    movies["cast"] = movies["cast"].apply(convert_cast)
    movies["crew"] = movies["crew"].apply(fetch_director)
    movies["overview"] = movies["overview"].apply(lambda x: x.split())

    for col in ["genres", "keywords", "cast", "crew"]:
        movies[col] = movies[col].apply(collapse)

    movies["tags"] = (
        movies["overview"] + movies["genres"] + movies["keywords"] + movies["cast"] + movies["crew"]
    )

    new_df = movies[["movie_id", "title", "tags"]].copy()
    new_df["tags"] = new_df["tags"].apply(lambda x: " ".join(x).lower())

    cv = CountVectorizer(max_features=5000, stop_words="english")
    vectors = cv.fit_transform(new_df["tags"]).toarray()
    similarity = cosine_similarity(vectors)
    print(f"vectors: {vectors.shape}, similarity: {similarity.shape}")

    with open(MODELS / "movies.pkl", "wb") as f:
        pickle.dump(new_df, f)
    with open(MODELS / "similarity.pkl", "wb") as f:
        pickle.dump(similarity, f)
    print(f"saved -> {MODELS / 'movies.pkl'}, {MODELS / 'similarity.pkl'}")

    sample = "Avatar"
    if sample in new_df["title"].values:
        idx = new_df[new_df["title"] == sample].index[0]
        ranked = sorted(enumerate(similarity[idx]), reverse=True, key=lambda x: x[1])[1:6]
        print(f"\nTop 5 for '{sample}':")
        for i, _ in ranked:
            print(" -", new_df.iloc[i].title)


if __name__ == "__main__":
    main()
