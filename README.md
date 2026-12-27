# 🎬 Movie Recommendation System (Content-Based Filtering)

## 📌 Overview

This project builds a **Content-Based Movie Recommendation System** using Natural Language Processing (NLP) and Machine Learning techniques.

It analyzes movie metadata such as:

* Overview
* Genres
* Keywords
* Cast
* Crew

and recommends similar movies based on **cosine similarity**.

---

## 🎯 Objective

To recommend movies similar to a given movie using:

* Text vectorization
* Feature engineering
* Similarity measurement

<img width="1436" height="726" alt="image" src="https://github.com/user-attachments/assets/1a7b8772-d6a1-480c-8b1d-af97f631f5a5" />


## 📊 Dataset

* Source: TMDB (The Movie Database)

* Files used:

  * `tmdb_5000_movies.csv`
  * `tmdb_5000_credits.csv`

* Features:

  * Title
  * Overview
  * Genres
  * Keywords
  * Cast
  * Crew

---

## 🛠️ Technologies Used

* Python 🐍
* Pandas & NumPy
* Scikit-learn
* NLTK (Text Processing)

---

## 🔄 Project Workflow (Step-by-Step)

### 1️⃣ Data Loading

* Loaded movie and credits datasets
* Merged both datasets on movie title

```python
df1 = pd.read_csv("tmdb_5000_movies.csv")
df2 = pd.read_csv("tmdb_5000_credits.csv")
merged_df = pd.merge(df1, df2, on='title')
```

---

### 2️⃣ Data Cleaning

* Removed null values
* Selected important columns

```python
df.dropna(inplace=True)
```

---

### 3️⃣ Feature Selection

Selected relevant columns:

* Overview
* Genres
* Keywords
* Cast
* Crew

---

### 4️⃣ Data Preprocessing

* Converted JSON-like strings into lists using `ast`
* Extracted names from dictionaries

```python
import ast
def convert(obj):
    return [i['name'] for i in ast.literal_eval(obj)]
```

---

### 5️⃣ Feature Engineering

* Combined all textual features into a single column: **tags**

```python
X['tags'] = X['overview'] + X['genres'] + X['keywords'] + X['cast'] + X['crew']
```

### 6️⃣ Text Processing

* Converted text to lowercase
* Removed spaces
* Applied stemming using NLTK

```python
from nltk.stem.porter import PorterStemmer
```

### 7️⃣ Text Vectorization

* Used **Bag of Words (CountVectorizer)**
* Limited to top 5000 features

```python
from sklearn.feature_extraction.text import CountVectorizer
cv = CountVectorizer(max_features=5000, stop_words='english')
vectors = cv.fit_transform(new_df['tags']).toarray()
```

---

### 8️⃣ Similarity Calculation

* Used **Cosine Similarity** to measure similarity between movies

```python
from sklearn.metrics.pairwise import cosine_similarity
similarity = cosine_similarity(vectors)
```
<img width="790" height="748" alt="image" src="https://github.com/user-attachments/assets/7e069ec4-66cf-4ce5-a58e-64460cfc1c45" />

---

### 9️⃣ Recommendation Function

```python
def recommend(movie):
    movie_index = new_df[new_df['title'] == movie].index[0]
    distances = similarity[movie_index]
    movies_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:6]

    for i in movies_list:
        print(new_df.iloc[i[0]].title)
```

---

### 🔟 Example Output

```python
recommend('Avatar')
```

📌 Output:

```text
Titanic
Guardians of the Galaxy
Interstellar
The Avengers
John Carter
```

---

## 📈 Key Concepts

* Content-Based Recommendation System
* Natural Language Processing (NLP)
* Bag of Words
* Cosine Similarity
* Feature Engineering

---

## 📊 How It Works

* Converts movie data into **numerical vectors**
* Measures **angle between vectors (cosine similarity)**
* Recommends movies with **highest similarity scores**

---
<img width="832" height="446" alt="image" src="https://github.com/user-attachments/assets/44903b74-fc79-4f09-b065-2e716a878422" />

## 📁 Project Structure

```
📁 movie-recommendation-system
│
├── data/
│   ├── tmdb_5000_movies.csv
│   ├── tmdb_5000_credits.csv
│
├── notebooks/
├── recommender.py
├── README.md
```

---

## 🚀 How to Run the Project

### 1. Clone Repository

```bash
git clone https://github.com/your-username/movie-recommendation-system.git
cd movie-recommendation-system
```

### 2. Install Dependencies

```bash
pip install pandas numpy scikit-learn nltk
```

### 3. Run the Script

```bash
python recommender.py
```

---

## 💡 Future Improvements

* Add collaborative filtering
* Build hybrid recommendation system
* Deploy using Streamlit
* Add movie posters using API
* Optimize performance for large datasets

---

## 👨‍💻 Author

**Taqhi Ma**
Data Analyst | Machine Learning Enthusiast & Reseacher🚀

