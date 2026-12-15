# Agoda Property Intelligence Dashboard

An interactive Streamlit dashboard for exploring the cleaned Agoda property
listings dataset. It analyzes property ratings, review popularity, facilities,
location information, manager languages, description text, and country-level
patterns.

## Features

- Country filter for all charts and statistics
- Property, average-rating, review-count, and country KPI cards
- Pearson and Spearman correlation analysis
- Popularity-versus-rating scatter plots
- Facility-count and location-rating analysis
- Description-length and description-sentiment analysis
- TF-IDF and NMF description topic modeling
- Manager-language comparisons
- Review-score distribution and top-country charts
- Tabbed dashboard layout

## Project files

- `app.py` - Streamlit dashboard application
- `Agoda Properties Listings cleaned.csv` - Source property-listings dataset
- `.streamlit/config.toml` - Dashboard theme configuration
- `requirements.txt` - Python dependencies

## Requirements

- Python 3.11 or later
- A virtual environment is recommended

## Setup

From the project directory:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate the environment with:

```bash
venv\Scripts\activate
```

## Run the dashboard

```bash
streamlit run app.py
```

The app will open at the local Streamlit URL, normally
`http://localhost:8501`.

To run on a specific port:

```bash
streamlit run app.py --server.port 8501
```

## Dashboard tabs

### Overview

Displays the review-score distribution, top countries, and the strongest
available rating relationships.

### Rating relationships

Compares popularity and location ratings with overall property ratings.

### Text mining

Analyzes description length, a simple word-based sentiment score, and
TF-IDF/NMF description topics.

### Features

Examines popular facilities, surrounding locations, and manager languages.

### Correlation table

Shows Pearson and Spearman correlations, p-values, and sample sizes for every
engineered feature.

## Analysis notes

- Correlation does not establish causation.
- The topic model requires enough descriptions and repeated text terms.
- For small country selections, some correlations may be unstable or undefined.
- Pearson correlation measures linear relationships.
- Spearman correlation measures monotonic rank relationships.
- Statistical significance is affected by the selected sample size.
