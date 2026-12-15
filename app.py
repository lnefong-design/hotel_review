import ast
import json
from collections import Counter

import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer


DATA_FILE = "Agoda Properties Listings cleaned.csv"


def parse_value(value):
    if pd.isna(value) or not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        try:
            return ast.literal_eval(value)
        except (SyntaxError, ValueError):
            return value


def count_items(value):
    parsed = parse_value(value)
    if isinstance(parsed, list):
        return len(parsed)
    if isinstance(parsed, dict):
        return len(parsed)
    return 0


@st.cache_data
def load_and_engineer_data():
    df = pd.read_csv(DATA_FILE)

    df["facility_count"] = df["most_popular_facilities"].apply(count_items)
    df["surrounding_count"] = df["property_surroundings"].apply(count_items)
    df["language_count"] = df["manager_language_spoken"].apply(count_items)
    df["amenity_count"] = df["amenities_and_facilities"].apply(count_items)
    df["room_count"] = df["rooms_available"].apply(count_items)
    df["description"] = df["description"].fillna("")
    df["description_word_count"] = df["description"].str.split().str.len()
    df["description_character_count"] = df["description"].str.len()

    location_scores = []
    location_badges = []
    for value in df["location_rating_score"]:
        parsed = parse_value(value)
        if isinstance(parsed, dict):
            try:
                location_scores.append(float(parsed.get("rating_score")))
            except (TypeError, ValueError):
                location_scores.append(np.nan)
            location_badges.append(parsed.get("location_badge"))
        else:
            location_scores.append(np.nan)
            location_badges.append(None)
    df["location_rating_score_numeric"] = location_scores
    df["location_rating_badge"] = location_badges

    helpful_item_counts = []
    helpful_value_counts = []
    for value in df["some_helpful_facts"]:
        parsed = parse_value(value)
        if not isinstance(parsed, list):
            helpful_item_counts.append(0)
            helpful_value_counts.append(0)
            continue
        helpful_item_counts.append(len(parsed))
        total_values = 0
        for item in parsed:
            if isinstance(item, dict):
                nested = item.get("value")
                if isinstance(nested, list):
                    total_values += len(nested)
                elif nested is not None:
                    total_values += 1
        helpful_value_counts.append(total_values)
    df["helpful_fact_item_count"] = helpful_item_counts
    df["helpful_fact_value_count"] = helpful_value_counts

    positive_words = {
        "excellent", "exceptional", "comfortable", "clean", "friendly", "beautiful",
        "convenient", "wonderful", "great", "lovely", "perfect", "amazing",
        "modern", "spacious", "helpful", "quiet", "luxury", "enjoy",
    }
    negative_words = {
        "poor", "dirty", "uncomfortable", "terrible", "bad", "noisy", "old",
        "small", "broken", "rude", "problem", "limited", "crowded", "unpleasant",
    }

    def sentiment(text):
        words = str(text).lower().replace("-", " ").split()
        positive = sum(word.strip(".,!?():;/")
                       in positive_words for word in words)
        negative = sum(word.strip(".,!?():;/")
                       in negative_words for word in words)
        return (positive - negative) / max(len(words), 1)

    df["description_sentiment"] = df["description"].apply(sentiment)

    return df


@st.cache_data
def build_description_topics(df, topic_count=5):
    descriptions = df["description"].fillna("").replace("", np.nan).dropna()
    if len(descriptions) < 20:
        return pd.Series(index=df.index, dtype="object")

    vectorizer = None
    matrix = None
    for min_df in (3, 2, 1):
        for max_df in (0.85, 1.0):
            candidate = TfidfVectorizer(
                stop_words="english",
                max_df=max_df,
                min_df=min_df,
                ngram_range=(1, 2),
            )
            try:
                candidate_matrix = candidate.fit_transform(descriptions)
            except ValueError:
                continue
            if candidate_matrix.shape[1] >= 2:
                vectorizer = candidate
                matrix = candidate_matrix
                break
        if matrix is not None:
            break

    if matrix is None:
        return pd.Series(index=df.index, dtype="object")

    available_topic_count = min(topic_count, len(
        descriptions) // 10, matrix.shape[1])
    if available_topic_count < 2:
        return pd.Series(index=df.index, dtype="object")

    topic_count = available_topic_count
    try:
        model = NMF(
            n_components=topic_count,
            random_state=42,
            max_iter=500,
            init="nndsvda",
        )
        weights = model.fit_transform(matrix)
    except ValueError:
        return pd.Series(index=df.index, dtype="object")
    terms = np.array(vectorizer.get_feature_names_out())

    topic_labels = []
    for component in model.components_:
        top_terms = terms[np.argsort(component)[-3:][::-1]]
        topic_labels.append(" / ".join(top_terms))

    dominant_topics = weights.argmax(axis=1)
    labels = pd.Series(index=descriptions.index, dtype="object")
    for position, index in enumerate(descriptions.index):
        labels.loc[index] = topic_labels[dominant_topics[position]]
    return labels


def correlation_table(df, feature_columns):
    rows = []
    for feature in feature_columns:
        for target in ("review_score", "number_of_reviews"):
            valid = df[[feature, target]].dropna()
            if len(valid) < 3:
                continue
            pearson_result = pearsonr(valid[feature], valid[target])
            spearman_result = spearmanr(valid[feature], valid[target])
            pearson_r = float(np.asarray(
                pearson_result.statistic).reshape(-1)[0])
            pearson_p = float(np.asarray(pearson_result.pvalue).reshape(-1)[0])
            spearman_r = float(np.asarray(
                spearman_result.statistic).reshape(-1)[0])
            spearman_p = float(np.asarray(
                spearman_result.pvalue).reshape(-1)[0])
            rows.append(
                {
                    "Feature": feature,
                    "Target": target,
                    "Pearson r": round(pearson_r, 3),
                    "Pearson p": round(pearson_p, 4),
                    "Spearman rho": round(spearman_r, 3),
                    "Spearman p": round(spearman_p, 4),
                    "Rows": len(valid),
                }
            )
    return pd.DataFrame(rows)


def echarts_scatter(df, x, y, title, x_name, y_name):
    source = df[[x, y]].dropna().rename(
        columns={x: x_name, y: y_name}
    )
    if len(source) > 3000:
        source = source.sample(3000, random_state=42)
    return {
        "title": {"text": title, "left": "center"},
        "tooltip": {"trigger": "item"},
        "dataset": {"source": source},
        "xAxis": {"type": "value", "name": x_name},
        "yAxis": {"type": "value", "name": y_name},
        "series": [{"type": "scatter", "symbolSize": 7}],
    }


st.set_page_config(
    page_title="Agoda property analytics",
    page_icon=":material/hotel:",
    layout="wide",
)

df = load_and_engineer_data()

countries = ["All countries"] + \
    sorted(df["country"].dropna().unique().tolist())
with st.sidebar:
    st.markdown("### Dashboard filters")
    selected_country = st.selectbox(
        "Country",
        countries,
        key="country_filter",
        help="Filter all charts and statistics by country.",
    )
    st.divider()
    st.caption("Dataset")
    st.markdown("**1,000** properties across **97** countries")
    st.divider()
    st.caption(
        "Pearson measures linear relationships. Spearman measures rank relationships."
    )

if selected_country != "All countries":
    filtered = df[df["country"] == selected_country].copy()
else:
    filtered = df.copy()

feature_columns = [
    "number_of_reviews",
    "facility_count",
    "location_rating_score_numeric",
    "helpful_fact_item_count",
    "helpful_fact_value_count",
    "description_word_count",
    "description_character_count",
    "description_sentiment",
    "language_count",
    "surrounding_count",
    "amenity_count",
    "room_count",
]
correlations = correlation_table(filtered, feature_columns)

st.title("Agoda property intelligence", anchor=False)
st.caption(
    "Explore listing popularity, guest ratings, location signals, facilities, "
    "and description themes."
)

with st.container(horizontal=True, vertical_alignment="center"):
    st.badge(
        selected_country,
        icon=":material/location_on:",
        color="blue",
    )
    st.caption("Exploratory analysis | Correlation does not imply causation")

with st.grid(4, row_height=110):
    st.metric(
        "Properties",
        f"{len(filtered):,}",
        border=True,
        height="stretch",
    )
    st.metric(
        "Average rating",
        f"{filtered['review_score'].mean():.2f}",
        border=True,
        height="stretch",
    )
    st.metric(
        "Average review count",
        f"{filtered['number_of_reviews'].mean():.0f}",
        border=True,
        height="stretch",
    )
    st.metric(
        "Countries",
        f"{filtered['country'].nunique():,}",
        border=True,
        height="stretch",
    )

overview_tab, rating_tab, text_tab, feature_tab, table_tab = st.tabs(
    [
        ":material/analytics: Overview",
        ":material/star: Rating relationships",
        ":material/text_fields: Text mining",
        ":material/tune: Features",
        ":material/table: Correlation table",
    ]
)

with overview_tab:
    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            st.markdown("**Review score distribution**")
            score_bands = pd.cut(
                filtered["review_score"],
                bins=[-0.01, 7.49, 8.49, 9.49, 10],
                labels=["Below 7.5", "7.5-8.49", "8.5-9.49", "9.5-10"],
            )
            score_summary = (
                score_bands.value_counts(sort=False)
                .rename_axis("Score band")
                .reset_index(name="Properties")
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": score_summary},
                    "xAxis": {"type": "category", "name": "Score band"},
                    "yAxis": {"type": "value", "name": "Properties"},
                    "series": [
                        {
                            "type": "bar",
                            "itemStyle": {"borderRadius": [6, 6, 0, 0]},
                            "showBackground": True,
                        }
                    ],
                },
                alt="Bar chart of property counts by review-score band",
                height=320,
            )
    with col2:
        with st.container(border=True):
            st.markdown("**Top countries**")
            country_summary = (
                filtered["country"]
                .value_counts()
                .head(12)
                .rename_axis("Country")
                .reset_index(name="Properties")
                .sort_values("Properties")
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": country_summary},
                    "xAxis": {"type": "value", "name": "Properties"},
                    "yAxis": {"type": "category"},
                    "series": [
                        {
                            "type": "bar",
                            "itemStyle": {"borderRadius": [0, 6, 6, 0]},
                        }
                    ],
                },
                alt="Horizontal bar chart of the countries with the most selected properties",
                height=320,
            )

    st.markdown("**Strongest available signals**")
    overview_signals = correlations[
        correlations["Target"] == "review_score"
    ].copy()
    overview_signals["Absolute r"] = overview_signals["Pearson r"].abs()
    overview_signals = overview_signals.sort_values(
        "Absolute r", ascending=False).head(4)
    signal_cols = st.columns(min(4, len(overview_signals)))
    for col, (_, row) in zip(signal_cols, overview_signals.iterrows()):
        direction = "positive" if row["Pearson r"] >= 0 else "negative"
        col.metric(
            row["Feature"].replace("_", " ").title(),
            f"{row['Pearson r']:+.3f}",
            delta_description=f"{direction} Pearson relationship",
            border=True,
        )

with rating_tab:
    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            st.echarts_chart(
                echarts_scatter(
                    filtered,
                    "number_of_reviews",
                    "review_score",
                    "Popularity vs rating",
                    "Number of reviews",
                    "Review score",
                ),
                alt="Scatter plot of property review counts against overall review scores",
                height=360,
            )
    with col2:
        with st.container(border=True):
            st.echarts_chart(
                echarts_scatter(
                    filtered,
                    "location_rating_score_numeric",
                    "review_score",
                    "Location rating vs overall rating",
                    "Location rating",
                    "Review score",
                ),
                alt="Scatter plot of location ratings against overall review scores",
                height=360,
            )

    col3, col4 = st.columns(2)
    with col3:
        with st.container(border=True):
            st.echarts_chart(
                echarts_scatter(
                    filtered,
                    "location_rating_score_numeric",
                    "number_of_reviews",
                    "Location rating vs popularity",
                    "Location rating",
                    "Number of reviews",
                ),
                alt="Scatter plot of location ratings against property review counts",
                height=360,
            )
    with col4:
        with st.container(border=True):
            st.echarts_chart(
                echarts_scatter(
                    filtered,
                    "surrounding_count",
                    "review_score",
                    "Surroundings vs rating",
                    "Surrounding count",
                    "Review score",
                ),
                alt="Scatter plot of surrounding-place counts against overall ratings",
                height=360,
            )

with text_tab:
    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            st.echarts_chart(
                echarts_scatter(
                    filtered,
                    "description_word_count",
                    "number_of_reviews",
                    "Description length vs popularity",
                    "Description word count",
                    "Number of reviews",
                ),
                alt="Scatter plot of description word counts against property review counts",
                height=360,
            )
    with col2:
        with st.container(border=True):
            st.echarts_chart(
                echarts_scatter(
                    filtered,
                    "description_sentiment",
                    "review_score",
                    "Lexicon sentiment vs rating",
                    "Description sentiment score",
                    "Review score",
                ),
                alt="Scatter plot of description sentiment scores against overall ratings",
                height=360,
            )

    st.markdown("**Description topics**")
    topic_labels = build_description_topics(filtered)
    topic_df = filtered.copy()
    topic_df["topic"] = topic_df.index.map(topic_labels)
    topic_summary = (
        topic_df.dropna(subset=["topic"])
        .groupby("topic", as_index=False)
        .agg(
            properties=("hotel_id", "count"),
            average_rating=("review_score", "mean"),
            average_review_count=("number_of_reviews", "mean"),
        )
        .sort_values("average_rating", ascending=False)
    )
    if not topic_summary.empty:
        topic_col, table_col = st.columns([2, 1])
        with topic_col:
            with st.container(border=True):
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "dataset": {
                            "source": topic_summary[["topic", "average_rating"]]
                        },
                        "xAxis": {
                            "type": "category",
                            "axisLabel": {"rotate": 25, "width": 180, "overflow": "truncate"},
                        },
                        "yAxis": {
                            "type": "value",
                            "min": 0,
                            "max": 10,
                            "name": "Average rating",
                        },
                        "series": [{"type": "bar", "itemStyle": {"borderRadius": [6, 6, 0, 0]}}],
                    },
                    alt="Bar chart of average property ratings by detected description topic",
                    height=390,
                )
        with table_col:
            st.dataframe(
                topic_summary.round(
                    {"average_rating": 2, "average_review_count": 1}
                ),
                hide_index=True,
                alt="Description topic counts and average ratings",
                height=390,
            )
    else:
        st.info(
            "Topic modeling needs at least 20 descriptions and enough repeated "
            "text terms. Choose a broader country filter or keep all countries."
        )

with feature_tab:
    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            st.echarts_chart(
                echarts_scatter(
                    filtered,
                    "facility_count",
                    "review_score",
                    "Popular facilities vs rating",
                    "Popular facility count",
                    "Review score",
                ),
                alt="Scatter plot of popular facility counts against overall review scores",
                height=360,
            )
    with col2:
        with st.container(border=True):
            st.echarts_chart(
                echarts_scatter(
                    filtered,
                    "surrounding_count",
                    "number_of_reviews",
                    "Surroundings vs popularity",
                    "Surrounding count",
                    "Number of reviews",
                ),
                alt="Scatter plot of surrounding-place counts against property review counts",
                height=360,
            )

    facility_counter = Counter()
    for value in filtered["most_popular_facilities"]:
        parsed = parse_value(value)
        if isinstance(parsed, list):
            facility_counter.update(parsed)

    top_facilities = pd.DataFrame(
        facility_counter.most_common(12),
        columns=["Facility", "Properties"],
    )
    left, right = st.columns([3, 2])
    with left:
        if not top_facilities.empty:
            with st.container(border=True):
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "dataset": {
                            "source": top_facilities.sort_values("Properties")
                        },
                        "xAxis": {"type": "value", "name": "Properties"},
                        "yAxis": {"type": "category"},
                        "series": [
                            {
                                "type": "bar",
                                "itemStyle": {"borderRadius": [0, 6, 6, 0]},
                            }
                        ],
                    },
                    alt="Horizontal bar chart of the most common facilities in selected properties",
                    height=380,
                )

    with right:
        language_rows = []
        for language in sorted(
            set(
                language
                for languages in df["manager_language_spoken"].apply(parse_value)
                if isinstance(languages, list)
                for language in languages
            )
        ):
            mask = df["manager_language_spoken"].apply(
                lambda value, language=language: language in parse_value(value)
                if isinstance(parse_value(value), list)
                else False
            )
            subset = df[mask]
            if selected_country != "All countries":
                subset = subset[subset["country"] == selected_country]
            if len(subset) >= 5:
                language_rows.append(
                    {
                        "Language": language,
                        "Properties": len(subset),
                        "Average rating": subset["review_score"].mean(),
                        "Average review count": subset["number_of_reviews"].mean(),
                    }
                )

        language_summary = pd.DataFrame(language_rows)
        if not language_summary.empty:
            language_summary = language_summary.sort_values(
                "Properties", ascending=False
            )
        if not language_summary.empty:
            st.markdown("**Manager languages**")
            st.dataframe(
                language_summary.round(
                    {"Average rating": 2, "Average review count": 1}
                ),
                hide_index=True,
                alt="Property counts and averages by manager language",
                height=380,
            )

with table_tab:
    st.markdown("**All engineered correlation results**")
    st.dataframe(
        correlations,
        hide_index=True,
        column_config={
            "Pearson r": st.column_config.NumberColumn(format="%.3f"),
            "Pearson p": st.column_config.NumberColumn(format="%.4f"),
            "Spearman rho": st.column_config.NumberColumn(format="%.3f"),
            "Spearman p": st.column_config.NumberColumn(format="%.4f"),
        },
        alt="Table of Pearson and Spearman correlations for engineered property features",
        height=520,
    )
    st.caption(
        "p < 0.05 indicates statistical evidence against no correlation, "
        "but does not measure practical importance."
    )
