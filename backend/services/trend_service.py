
# This file analyzes patent filing trends using filing dates and CPC categories.

from pathlib import Path

import pandas as pd


# Locate the main project directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "final_patent_dataset.csv"
)


# Load the required patent information.
if not DATA_PATH.exists():
    raise FileNotFoundError(f"Patent dataset not found: {DATA_PATH}")

patent_df = pd.read_csv(
    DATA_PATH,
    usecols=["application_number", "filing_date", "main_cpc_label"]
)


# Clean filing dates and CPC labels.
patent_df["filing_date"] = pd.to_datetime(
    patent_df["filing_date"],
    errors="coerce",
    format="mixed"
)

patent_df["main_cpc_label"] = (
    patent_df["main_cpc_label"].astype("string").str.strip()
)

patent_df = patent_df.dropna(
    subset=["filing_date", "main_cpc_label"]
).copy()

patent_df = patent_df[
    patent_df["main_cpc_label"] != ""
].copy()


# Extract the filing year.
patent_df["filing_year"] = patent_df["filing_date"].dt.year


def get_technology_trends(top_k=10):

    # Calculate the number of patent applications filed each year.
    yearly_counts = (
        patent_df.groupby("filing_year")
        .size()
        .reset_index(name="patent_count")
        .sort_values("filing_year")
    )

    # Find the most frequent CPC categories.
    top_categories = (
        patent_df["main_cpc_label"]
        .value_counts()
        .head(top_k)
    )

    # Calculate yearly patent counts for the selected categories.
    category_trends = (
        patent_df[
            patent_df["main_cpc_label"].isin(top_categories.index)
        ]
        .groupby(["filing_year", "main_cpc_label"])
        .size()
        .unstack(fill_value=0)
    )

    # Convert results into JSON-friendly records.
    yearly_results = yearly_counts.to_dict(orient="records")

    category_results = [
        {
            "cpc_category": str(category),
            "total_patents": int(count)
        }
        for category, count in top_categories.items()
    ]

    trend_results = [
        {
            "year": int(year),
            "categories": {
                str(category): int(count)
                for category, count in row.items()
            }
        }
        for year, row in category_trends.iterrows()
    ]

    return {
        "total_patent_records": int(len(patent_df)),
        "number_of_years": int(patent_df["filing_year"].nunique()),
        "yearly_patent_counts": yearly_results,
        "top_cpc_categories": category_results,
        "category_trends": trend_results
    }


print("Technology trend service loaded successfully!")
print("Total usable patent records:", len(patent_df))
print("Available filing years:", sorted(patent_df["filing_year"].unique().tolist()))
