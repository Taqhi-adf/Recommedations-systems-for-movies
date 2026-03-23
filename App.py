# app.py
import streamlit as st
import pandas as pd
import ast
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.stem.porter import PorterStemmer


# Ensure required NLTK data
nltk.download('punkt')
ps = PorterStemmer()

# ------------------------------
# Helper functions
# ------------------------------

def convert(obj):
    L = []
    try:
        for i in ast.literal_eval(obj):
            L.append(i['name'])
    except (ValueError, TypeError):
        pass
    return L

def convert3(obj):
    L = []
    counter = 0
    for i in obj:
        if counter != 3:
            L.append(i)
            counter += 1
        else:
            break
    return L

def stem(text):
    y = []
    for i in text.split():
        y.append(ps.stem(i))
    return ' '.join(y)

def recommend(movie):
    if movie not in new_df['title'].values:
        st.warning("Movie not found in the dataset.")
        return []
    movie_index = new_df[new_df['title'] == movie].index[0]
    distances = similarity[movie_index]
    movies_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:6]
    recommended_movies = [new_df.iloc[i[0]].title for i in movies_list]
    return recommended_movies

# ------------------------------
# Streamlit UI
# ------------------------------

st.title("🎬 Movie Recommendation System")
st.markdown("##### *Content-Based Filtering using Cosine Similarity*")

# Upload CSV files (optional)
uploaded_movies = st.file_uploader("Upload tmdb_5000_movies.csv", type=["csv"])
uploaded_credits = st.file_uploader("Upload tmdb_5000_credits.csv", type=["csv"])

if uploaded_movies and uploaded_credits:
    df1 = pd.read_csv(uploaded_movies)
    df2 = pd.read_csv(uploaded_credits)

    # Data Cleaning
    df1.dropna(inplace=True)
    df2.dropna(inplace=True)

    # Merge datasets
    merged_df = pd.merge(df1, df2, on='title', how='right')

    # Select useful columns
    X = merged_df[['title', 'id', 'overview', 'genres', 'keywords', 'movie_id', 'cast', 'crew']]
    X.dropna(inplace=True)

    # Feature Engineering
    X['genres'] = X['genres'].apply(convert)
    X['keywords'] = X['keywords'].apply(convert)
    X['cast'] = X['cast'].apply(convert)
    X['crew'] = X['crew'].apply(convert)
    X['cast'] = X['cast'].apply(convert3)
    X['overview'] = X['overview'].apply(lambda x: x.split())
    X['genres'] = X['genres'].apply(lambda x: [i.replace(' ', '') for i in x])
    X['keywords'] = X['keywords'].apply(lambda x: [i.replace(' ', '') for i in x])
    X['cast'] = X['cast'].apply(lambda x: [i.replace(' ', '') for i in x])
    X['crew'] = X['crew'].apply(lambda x: [i.replace(' ', '') for i in x])

    # Combine features
    X['tags'] = X['overview'] + X['genres'] + X['keywords'] + X['cast'] + X['crew']
    new_df = X[['movie_id', 'title', 'tags']]
    new_df['tags'] = new_df['tags'].apply(lambda x: ' '.join(x))
    new_df['tags'] = new_df['tags'].apply(lambda x: x.lower())
    new_df['tags'] = new_df['tags'].apply(stem)

    # Vectorization
    cv = CountVectorizer(max_features=5000, stop_words='english')
    vectors = cv.fit_transform(new_df['tags']).toarray()

    # Similarity Matrix
    similarity = cosine_similarity(vectors)

    st.success("✅ Data successfully processed and model built!")

    # Movie selection
    selected_movie = st.selectbox("🎥 Select a movie to get recommendations:", new_df['title'].values)

    if st.button("🔍 Recommend"):
        recommendations = recommend(selected_movie)
        if recommendations:
            st.subheader("Top 5 Recommended Movies:")
            for i, movie in enumerate(recommendations, start=1):
                st.write(f"**{i}. {movie}**")

else:
    st.info("👆 Please upload both CSV files (`tmdb_5000_movies.csv` and `tmdb_5000_credits.csv`) to start.")
