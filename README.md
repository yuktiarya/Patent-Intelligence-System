# Patent & Innovation Intelligence System

An NLP and traditional Machine Learning-based platform for exploring
patent applications through CPC classification, similar-patent search,
technology trend analysis, and innovation landscape analysis.

## Table of Contents

-   [Overview](#overview)
-   [Problem Statement](#problem-statement)
-   [Objectives](#objectives)
-   [Features](#features)
-   [Technology Stack](#technology-stack)
-   [Dataset](#dataset)
-   [Architecture](#architecture)
-   [Project Structure](#project-structure)
-   [How It Works](#how-it-works)
-   [API Endpoints](#api-endpoints)
-   [Installation](#installation)
-   [Run the Application](#run-the-application)
-   [Using the Dashboard](#using-the-dashboard)
-   [NLP and Machine Learning](#nlp-and-machine-learning)
-   [Limitations](#limitations)
-   [Responsible Use](#responsible-use)
-   [Future Improvements](#future-improvements)

------------------------------------------------------------------------

## Overview

The Patent & Innovation Intelligence System helps users explore
technical patent information. It provides four main capabilities:

1.  Predict a Cooperative Patent Classification (CPC) category from a
    patent title and abstract.
2.  Find textually similar patent applications.
3.  Explore filing counts and frequently occurring CPC categories.
4.  Analyze inventor contributions and the geographical distribution of
    inventor records.

The application uses a Streamlit dashboard, a FastAPI backend, processed
patent data, and saved machine-learning artifacts.

## Problem Statement

Patent documents contain large amounts of technical information.
Manually reviewing and organizing them can be time-consuming. It can
also be difficult to find related patent applications, understand
frequently occurring technology categories, and explore inventor
activity.

This project applies NLP, traditional machine learning, text similarity,
and data analysis to make patent information easier to explore.

## Objectives

-   Build a text-based patent classification system.
-   Retrieve potentially related patent applications using text
    similarity.
-   Summarize patent filing activity and CPC category frequencies.
-   Analyze inventor contributions and available geographical
    information.
-   Expose analysis functionality through REST API endpoints.
-   Provide an interactive dashboard.

## Features

### 1. Patent Classification

-   Accepts a patent title and abstract.
-   Combines the input text for prediction.
-   Uses a trained Scikit-learn classification model to predict a CPC
    label.
-   Displays the predicted category in the dashboard.

### 2. Similar Patent Search

-   Accepts a title and abstract as a search query.
-   Converts the query into TF-IDF features using a saved vectorizer.
-   Compares the query with stored patent vectors using cosine
    similarity.
-   Returns matching applications with application number, title, CPC
    label, and similarity score.

A similarity score represents textual similarity in the vector space. It
is not a legal assessment of novelty, infringement, or validity.

### 3. Technology Trend Analysis

-   Groups patent application counts by filing year.
-   Displays frequently occurring CPC categories.
-   Presents results using charts and tables.

**Important dataset note:** the current downloaded sample contains
records from 2016 only. Its yearly chart therefore shows one filing year
and cannot establish a multi-year trend. A broader date range is
required for historical trend analysis.

### 4. Innovation Landscape Analysis

-   Reports patent-record, inventor-record, and unique-inventor counts.
-   Identifies frequently appearing inventor names.
-   Summarizes inventor records by available country and city
    information.
-   Displays inventor, country, and city visualizations.

Geographical charts count inventor records; they should not
automatically be interpreted as counts of unique people.

## Technology Stack

  Area                      Technologies
  ------------------------- ------------------------------------------------
  Programming               Python
  Data handling             Pandas, NumPy
  NLP and text processing   NLTK, spaCy where used
  Feature extraction        Scikit-learn TF-IDF
  Machine learning          Scikit-learn
  Similarity search         Cosine similarity
  Model persistence         Joblib
  Backend                   FastAPI, Uvicorn
  Dashboard                 Streamlit
  Data files                CSV, Feather, JSON
  Development               VS Code, Jupyter Notebook, virtual environment
  Version control           Git, GitHub

The main classification and similarity workflows use traditional NLP and
machine-learning techniques, not transformer-based language models.

## Dataset

### Harvard USPTO Patent Dataset (HUPD)

Dataset page: <https://huggingface.co/datasets/HUPD/hupd>

The complete dataset is very large. This implementation uses a January
2016 sample rather than the complete HUPD collection.

Downloaded data included: - `hupd_metadata_jan16_2022-02-22.feather` -
`sample-jan-2016.tar.gz`, containing individual patent application JSON
records after extraction.

### Data preparation

The metadata Feather file and JSON records were matched using
`application_number`.

The preparation workflow: 1. Loaded and inspected metadata and JSON
records. 2. Extracted title, abstract, claims, filing date, CPC labels,
decision, and inventor information. 3. Merged the sources using
`application_number`. 4. Cleaned text and created `text_for_model`. 5.
Checked missing values and duplicate application numbers. 6. Created
processed datasets for classification and analysis.

### Processed data files

  -----------------------------------------------------------------------------------------
  File                                                  Purpose
  ----------------------------------------------------- -----------------------------------
  `data/processed/final_patent_dataset.csv`             Consolidated processed patent
                                                        dataset

  `data/processed/patent_classification_dataset.csv`    Text and target CPC label for
                                                        classification

  `data/processed/patent_classification_filtered.csv`   Filtered classification dataset
                                                        used by model workflows

  `data/processed/cpc_class_distribution.csv`           CPC class distribution from EDA

  `data/processed/yearly_patent_counts.csv`             Yearly filing-count analysis

  `data/processed/top_cpc_categories.csv`               Most frequent CPC categories
  -----------------------------------------------------------------------------------------

Some files are generated by notebooks or service workflows. In a fresh
checkout, run the relevant preparation notebooks if generated files are
absent.

### Important dataset fields

-   `application_number`: patent application identifier.
-   `title`: patent title.
-   `abstract`: short technical summary.
-   `claims`: claims associated with the application.
-   `text_for_model`: combined text used by the ML and similarity
    workflows.
-   `filing_date`: application filing date.
-   `main_cpc_label`: primary CPC classification label.
-   `cpc_labels`: CPC labels associated with the application.
-   `inventor_list`: inventor information extracted from the record.

**CPC** means Cooperative Patent Classification. It is a system for
organizing patent documents by technical subject matter. A patent
application can have multiple CPC labels; this project's main
classification workflow uses `main_cpc_label` as its target.

## Architecture

``` text
User / Browser
      |
      v
Streamlit Dashboard (frontend/app.py)
      |
      | HTTP requests
      v
FastAPI Backend (backend/main.py)
      |
      +------------------+--------------------+
      |                  |                    |
      v                  v                    v
Classification       Similarity          Trend and Innovation
service              service             services
      |                  |                    |
      v                  v                    v
Saved ML model      TF-IDF vectorizer     Processed patent and
and artifacts       and patent vectors    inventor data
```

-   **Streamlit** collects input and displays results.
-   **FastAPI** exposes endpoints to the dashboard.
-   **Backend services** contain classification, similarity, trend, and
    innovation logic.
-   **Models** store trained estimators and vectorizers.
-   **Processed data** stores cleaned datasets and analysis inputs.

## Project Structure

The main repository structure is approximately:

``` text
Patent-Intelligence-System/
├── backend/
│   ├── main.py
│   ├── routes/
│   │   ├── similarity.py
│   │   └── trend.py
│   ├── schemas/
│   │   └── similarity.py
│   └── services/
│       ├── similarity_service.py
│       └── trend_service.py
├── data/
│   ├── raw/
│   └── processed/
├── frontend/
│   └── app.py
├── models/
│   ├── best_patent_classifier.joblib
│   ├── patent_similarity_vectorizer.joblib
│   └── patent_similarity_matrix.npz
├── notebooks/
│   ├── 01_dataset_understanding.ipynb
│   ├── 02_eda_cpc_class_analysis.ipynb
│   ├── 03_cpc_class_selection.ipynb
│   ├── 04_nlp_preprocessing.ipynb
│   ├── 05_text_vectorization_tfidf.ipynb
│   ├── 06_patent_classification_models.ipynb
│   ├── 07_model_evaluation_error_analysis.ipynb
│   ├── 08_model_improvement_tuning.ipynb
│   ├── 09_advanced_model_improvement.ipynb
│   ├── 10_patent_similarity_search.ipynb
│   ├── 11_technology_trend_analysis.ipynb
│   └── 12_innovation_landscape_analysis.ipynb
├── tests/
├── requirements.txt
└── README.md
```

This is a high-level tree; additional routes, source modules, model
artifacts, and database files may exist in the repository.

## How It Works

### Classification workflow

1.  The user enters a title and abstract.
2.  Streamlit sends the input to `POST /predict-cpc`.
3.  The backend prepares the text and passes it to the saved classifier.
4.  The API returns the predicted CPC label.
5.  Streamlit displays the prediction.

### Similarity workflow

1.  The user enters a title and abstract.
2.  Streamlit sends them to `POST /similarity-search`.
3.  The backend combines the text and transforms it with the saved
    TF-IDF vectorizer.
4.  Cosine similarity compares the query vector with stored patent
    vectors.
5.  The service returns the top matches.
6.  Streamlit displays the results and scores.

### Technology trend workflow

1.  The dashboard requests `GET /technology-trends`.
2.  The trend service reads processed patent data.
3.  Filing dates are grouped by year and CPC labels are counted.
4.  The API returns yearly counts and top CPC categories.
5.  Streamlit displays charts and tables.

### Innovation landscape workflow

1.  The dashboard requests `GET /innovation-landscape`.
2.  The service processes inventor information linked to patent
    applications.
3.  It calculates patent, inventor-record, and unique-inventor counts.
4.  It aggregates inventor records by inventor, country, and city where
    available.
5.  The API returns summary data for the dashboard.

## API Endpoints

The application workflow includes these endpoints:

  ----------------------------------------------------------------------------------
  Method                  Endpoint                           Purpose
  ----------------------- ---------------------------------- -----------------------
  `GET`                   `/`                                Backend welcome or
                                                             health response

  `POST`                  `/predict-cpc`                     Predict a CPC category

  `POST`                  `/similarity-search`               Search for similar
                                                             patent applications

  `GET`                   `/technology-trends?top_k=10`      Return yearly counts
                                                             and top CPC categories

  `GET`                   `/innovation-landscape?top_k=10`   Return inventor and
                                                             geographical summaries
  ----------------------------------------------------------------------------------

The exact request and response schemas are defined in the route and
schema files. Confirm the currently registered endpoints in the live API
documentation:

<http://127.0.0.1:8000/docs>

## Installation

### Prerequisites

-   Python version compatible with the packages in `requirements.txt`.
-   Git.
-   VS Code or another Python IDE.

### 1. Clone the repository

``` bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Patent-Intelligence-System
```

Replace the placeholder with your actual repository URL.

### 2. Create a virtual environment

Windows PowerShell:

``` powershell
python -m venv venv
```

### 3. Activate the environment

``` powershell
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation in the current terminal session:

``` powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

``` bash
pip install -r requirements.txt
```

### 5. Prepare data and model artifacts

The application expects processed datasets and serialized model
artifacts in the project folders.

For a fresh setup: 1. Download the required HUPD sample. 2. Place the
source files under `data/raw/`. 3. Run the data-preparation notebooks to
generate processed datasets. 4. Run the model-training and vectorization
notebooks if the required model artifacts are not already available.

Large raw data files and generated model artifacts may not be included
in a Git checkout. Check the repository and generate or obtain missing
assets before starting the application.

## Run the Application

Run the backend and frontend in two separate terminals from the project
root. Activate the virtual environment in both terminals.

### Terminal 1: FastAPI

``` bash
uvicorn backend.main:app --reload
```

Backend URL: <http://127.0.0.1:8000>

API documentation: <http://127.0.0.1:8000/docs>

### Terminal 2: Streamlit

``` bash
streamlit run frontend/app.py
```

Dashboard URL: <http://localhost:8501>

Keep the FastAPI server running while using Streamlit because the
dashboard sends HTTP requests to the backend.

## Using the Dashboard

### Patent Classification

1.  Open the Patent Classification tab.
2.  Enter a patent title and abstract.
3.  Select **Predict CPC Category**.
4.  Review the predicted CPC label.

### Similar Patent Search

1.  Open Similar Patent Search.
2.  Enter a title and abstract describing an invention.
3.  Choose the number of results.
4.  Select **Search Similar Patents**.
5.  Review the matching applications and similarity scores.

### Technology Trends

1.  Open Technology Trends.
2.  Select **Load Technology Trends**.
3.  Review yearly filing counts and top CPC categories.

### Innovation Landscape

1.  Open Innovation Landscape.
2.  Choose the number of top results.
3.  Select **Load Innovation Landscape**.
4.  Review inventor metrics and country/city distributions.

## NLP and Machine Learning

### Text preparation

Patent titles and abstracts are cleaned and combined into
`text_for_model`. This field is used as input to the classification and
similarity workflows.

### TF-IDF

TF-IDF means **Term Frequency--Inverse Document Frequency**. It converts
text into numerical features based on term importance within a document
relative to the document collection.

### Classification

The classification workflow uses a saved Scikit-learn model. Its input
is patent text and its target is `main_cpc_label`. The project notebooks
cover training, evaluation, error analysis, and model improvement.

### Cosine similarity

Cosine similarity compares the direction of numerical vectors. Here it
compares the TF-IDF representation of a user query with the
representations of stored patent documents. A higher score indicates
greater textual similarity in this feature space.

## Limitations

1.  **Limited date coverage:** the downloaded sample is from 2016, so
    the current trend analysis contains only one filing year.
2.  **Sample dataset:** this implementation does not use the complete
    HUPD dataset.
3.  **CPC class imbalance:** some labels have far fewer examples than
    others. Filtering rare labels changes the categories available to
    the classifier.
4.  **Text similarity is not legal similarity:** TF-IDF and cosine
    similarity compare text patterns, not claim scope, novelty, or
    infringement.
5.  **Inventor identity:** name-based grouping may not distinguish
    people with the same name or consistently merge name variations for
    the same person.
6.  **Geographical coverage:** country and city summaries depend on
    location information available in the records.
7.  **Application status:** patent applications and their
    decisions/statuses should not be treated as equivalent to granted
    patents.

## Responsible Use

This system is intended for research, exploration, and decision support.
It is not a substitute for: - A professional patentability or novelty
search. - Legal advice about infringement or validity. - Review by a
qualified patent attorney or patent examiner. - Verification of inventor
identity or ownership.

Inspect original patent documents and authoritative records before
making legal, commercial, or research decisions.

## Future Improvements

-   Add a larger and more recent dataset for multi-year trend analysis.
-   Evaluate classification performance on a carefully separated test
    set.
-   Explore hierarchical CPC prediction at broader classification
    levels.
-   Improve inventor-name normalization and entity resolution.
-   Add assignee and organization analysis where reliable data is
    available.
-   Add filters for filing year, CPC category, country, and city.
-   Add pagination and advanced search filters.
-   Add automated tests for API routes and service functions.
-   Add Docker-based setup and deployment configuration.
-   Improve deployment configuration and secure environment-variable
    management.

## Author

**Your Name**

Update this section with your preferred name, GitHub profile, and
project links before publishing the repository.

## Acknowledgements

-   Harvard USPTO Patent Dataset (HUPD):
    <https://huggingface.co/datasets/HUPD/hupd>
-   Scikit-learn: <https://scikit-learn.org/>
-   FastAPI: <https://fastapi.tiangolo.com/>
-   Streamlit: <https://streamlit.io/>
