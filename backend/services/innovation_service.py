
# This file analyzes inventor information from the patent dataset.

from pathlib import Path
import ast
import json

import pandas as pd


# Locate the main project directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "final_patent_dataset.csv"
)


def parse_inventor_data(value):
    # Convert stored inventor data into a Python list.
    if isinstance(value, list):
        return value

    if isinstance(value, dict):
        return [value]

    if not isinstance(value, str) or not value.strip():
        return []

    try:
        parsed = json.loads(value)
    except (json.JSONDecodeError, TypeError):
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return []

    if isinstance(parsed, dict):
        return [parsed]

    if isinstance(parsed, list):
        return parsed

    return []


def extract_inventor_name(inventor):
    # Combine first, middle and last name into one full name.
    if isinstance(inventor, str):
        return inventor.strip()

    if not isinstance(inventor, dict):
        return ""

    name_parts = [
        inventor.get("inventor_name_first", ""),
        inventor.get("inventor_name_middle", ""),
        inventor.get("inventor_name_last", "")
    ]

    return " ".join(
        str(part).strip()
        for part in name_parts
        if part and str(part).strip()
    )


def get_innovation_landscape(top_k=10):
    # Load patent records and validate the required column.
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Patent dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(
        DATA_PATH,
        usecols=["application_number", "inventor_list"]
    )

    required_columns = ["application_number", "inventor_list"]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    inventor_records = []

    # Create one record for each inventor-patent relationship.
    for _, patent in df.iterrows():

        inventors = parse_inventor_data(patent["inventor_list"])

        for inventor in inventors:

            inventor_name = extract_inventor_name(inventor)

            if not inventor_name:
                continue

            if not isinstance(inventor, dict):
                inventor = {}

            inventor_records.append({
                "application_number": str(
                    patent["application_number"]
                ),
                "inventor_name": inventor_name,
                "city": str(
                    inventor.get("inventor_city") or ""
                ).strip(),
                "state": str(
                    inventor.get("inventor_state") or ""
                ).strip(),
                "country": str(
                    inventor.get("inventor_country") or ""
                ).strip()
            })

    if not inventor_records:
        return {
            "total_patent_records": len(df),
            "total_inventor_records": 0,
            "unique_inventors": 0,
            "top_inventors": [],
            "top_countries": [],
            "top_cities": []
        }

    inventor_df = pd.DataFrame(inventor_records)

    # Count each inventor once per patent application.
    inventor_df = inventor_df.drop_duplicates(
        subset=["application_number", "inventor_name"]
    )

    # Count the number of patents associated with each inventor.
    top_inventors = (
        inventor_df.groupby("inventor_name")["application_number"]
        .nunique()
        .sort_values(ascending=False)
        .head(top_k)
        .reset_index(name="patent_count")
    )

    # Count inventor records by country.
    country_df = inventor_df[
        inventor_df["country"].str.strip() != ""
    ]

    top_countries = (
        country_df.groupby("country")["inventor_name"]
        .count()
        .sort_values(ascending=False)
        .head(top_k)
        .reset_index(name="inventor_records")
    )

    # Count inventor records by city.
    city_df = inventor_df[
        inventor_df["city"].str.strip() != ""
    ]

    top_cities = (
        city_df.groupby("city")["inventor_name"]
        .count()
        .sort_values(ascending=False)
        .head(top_k)
        .reset_index(name="inventor_records")
    )

    # Return the analysis in a JSON-friendly format.
    return {
        "total_patent_records": int(len(df)),
        "total_inventor_records": int(len(inventor_df)),
        "unique_inventors": int(
            inventor_df["inventor_name"].nunique()
        ),
        "top_inventors": top_inventors.to_dict(
            orient="records"
        ),
        "top_countries": top_countries.to_dict(
            orient="records"
        ),
        "top_cities": top_cities.to_dict(
            orient="records"
        )
    }


print("Innovation landscape service loaded successfully!")
