# Movie Recommender

Content-based movie recommender using the TMDB 5000 dataset.

## Setup

```bash
pip install -r requirements.txt
```

Place `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv` in `data/`.

## Train

```bash
python train.py
```

Generates `models/movies.pkl` and `models/similarity.pkl`.

## Run

```bash
streamlit run app.py
```
