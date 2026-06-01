# Movie Recommendation System

A content-based movie recommender built on the **TMDB 5000** dataset.
Uses `CountVectorizer` + cosine similarity over a combined "tags" field
(overview, genres, keywords, top cast, director) and serves recommendations
through a Streamlit web app.

---

## Demo

Pick any movie from the dropdown and get the top 5 most similar movies, ranked
by cosine similarity.

```
Top 5 for 'Avatar':
 - Titan A.E.
 - Small Soldiers
 - Independence Day
 - Ender's Game
 - Aliens vs Predator: Requiem
```

---

## Project structure

```
movie-recommendation-system/
├── data/                 # raw CSVs (gitignored — see "Dataset" below)
├── models/               # pickled artifacts produced by train.py (gitignored)
├── train.py              # builds movies.pkl and similarity.pkl
├── app.py                # Streamlit UI
├── requirements.txt
└── README.md
```

---

## Quick start

### 1. Clone & install

```bash
git clone https://github.com/AVIRALUTTAM/movie-recommendation-system.git
cd movie-recommendation-system
pip install -r requirements.txt
```

### 2. Get the dataset

Download these two CSVs into the `data/` folder:

- `tmdb_5000_movies.csv`
- `tmdb_5000_credits.csv`

Sources (pick whichever is easiest):

- **Kaggle (canonical):** [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)
- **GitHub mirrors (no login needed):**
  - movies: https://raw.githubusercontent.com/vamshi121/TMDB-5000-Movie-Dataset/main/tmdb_5000_movies.csv
  - credits: https://raw.githubusercontent.com/harshitcodes/tmdb_movie_data_analysis/master/tmdb-5000-movie-dataset/tmdb_5000_credits.csv

### 3. Train

```bash
python train.py
```

Produces `models/movies.pkl` (~2 MB) and `models/similarity.pkl` (~177 MB).

### 4. Launch the app

```bash
streamlit run app.py
```

Open http://localhost:8501.

---

## How it works

1. Merge `movies` and `credits` on `title`.
2. Parse the JSON-like columns (`genres`, `keywords`, `cast`, `crew`) with
   `ast.literal_eval`, keeping the top 3 cast members and only the director
   from crew.
3. Collapse multi-word tokens so "Sam Worthington" → `SamWorthington` — this
   prevents shared first names from dominating similarity.
4. Concatenate everything into a single lowercase `tags` string per movie.
5. Vectorize with `CountVectorizer(max_features=5000, stop_words='english')`.
6. Compute pairwise cosine similarity → 4806 × 4806 matrix.
7. To recommend: look up the input movie's row, sort other movies by
   similarity, return the top 5.

---

## Tech stack

- Python 3.13
- pandas, numpy
- scikit-learn (`CountVectorizer`, `cosine_similarity`)
- Streamlit

---

## Roadmap

- [ ] Movie posters via the TMDB API
- [ ] Search-as-you-type instead of a dropdown
- [ ] Top-rated / trending sections
- [ ] Hybrid recommender (content-based + collaborative filtering on user ratings)
- [ ] Replace `CountVectorizer` with TF-IDF and compare quality
- [ ] Add Porter stemming to reduce vocabulary noise

---

## License

MIT — do whatever, attribution appreciated.
