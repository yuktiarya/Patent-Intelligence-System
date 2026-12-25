
# This file loads patent data, adds patent titles, and finds similar patents using TF-IDF and cosine similarity.

from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


# Locate the main project directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "patent_similarity_vectorizer.joblib"

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "patent_classification_filtered.csv"
)

FULL_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "final_patent_dataset.csv"
)


# Load the saved TF-IDF vectorizer.
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Vectorizer not found: {MODEL_PATH}")

vectorizer = joblib.load(MODEL_PATH)


# Load the filtered patent dataset.
if not DATA_PATH.exists():
    raise FileNotFoundError(f"Patent dataset not found: {DATA_PATH}")

patent_df = pd.read_csv(
    DATA_PATH,
    dtype={"application_number": "string"}
)


# Load patent titles from the complete dataset.
if not FULL_DATA_PATH.exists():
    raise FileNotFoundError(f"Complete patent dataset not found: {FULL_DATA_PATH}")

title_df = pd.read_csv(
    FULL_DATA_PATH,
    usecols=["application_number", "title"],
    dtype={"application_number": "string"}
)


# Clean application numbers before merging.
patent_df["application_number"] = (
    patent_df["application_number"].str.strip()
)

title_df["application_number"] = (
    title_df["application_number"].str.strip()
)


# Keep one title record per application number.
title_df = title_df.drop_duplicates(
    subset=["application_number"]
)


# Add patent titles to the similarity dataset.
patent_df = patent_df.merge(
    title_df,
    on="application_number",
    how="left",
    validate="one_to_one"
)


# Check the required columns.
required_columns = [
    "application_number",
    "text_for_model",
    "main_cpc_label",
    "title"
]

missing_columns = [
    column for column in required_columns
    if column not in patent_df.columns
]

if missing_columns:
    raise ValueError(f"Missing dataset columns: {missing_columns}")


# Replace missing titles with a readable fallback.
patent_df["title"] = patent_df["title"].fillna("Title not available")


# Remove records without usable patent text.
patent_df = patent_df.dropna(
    subset=["text_for_model"]
).copy()

patent_df["text_for_model"] = (
    patent_df["text_for_model"].astype(str).str.strip()
)

patent_df = patent_df[
    patent_df["text_for_model"] != ""
].reset_index(drop=True)


# Create TF-IDF vectors for all stored patents.
patent_vectors = vectorizer.transform(
    patent_df["text_for_model"]
)


def search_similar_patents(query_text, top_k=10):

    # Convert the user's query into a TF-IDF vector.
    query_vector = vectorizer.transform([query_text])

    # Check whether the query contains known vocabulary.
    if query_vector.nnz == 0:
        return []

    # Compare the query against every stored patent.
    similarity_scores = cosine_similarity(
        query_vector,
        patent_vectors
    ).flatten()

    # Find the indexes of the highest similarity scores.
    top_indices = similarity_scores.argsort()[::-1]

    results = []

    for index in top_indices:

        score = float(similarity_scores[index])

        # Ignore patents with no similarity.
        if score <= 0:
            continue

        patent = patent_df.iloc[index]

        results.append({
            "application_number": str(patent["application_number"]),
            "title": str(patent["title"]),
            "main_cpc_label": str(patent["main_cpc_label"]),
            "similarity_score": round(score, 4)
        })

        if len(results) == top_k:
            break

    return results


print("Patent similarity service loaded successfully!")
print("Total patent documents:", len(patent_df))
print("TF-IDF matrix shape:", patent_vectors.shape)
print("Available patent titles:", patent_df["title"].notna().sum())

print("\nSample patent titles:")
print(patent_df[["application_number", "title"]].head())
