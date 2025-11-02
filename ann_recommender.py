import os
import numpy as np
import pandas as pd
import difflib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import re
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense

def clean_text(text):
    """Clean text data by removing stopwords, lowercasing, and lemmatizing."""
    text = str(text).lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    tokens = nltk.word_tokenize(text)
    lemmatizer = WordNetLemmatizer()
    lemmatized_tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stopwords.words('english')]
    return ' '.join(lemmatized_tokens)

def load_data():
    """Load movie data safely, automatically finding movies.csv in the script folder."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(script_dir, "movies.csv")
    if not os.path.exists(csv_path):
        print("⚠️  'movies.csv' not found in current folder.")
        csv_path = input("👉 Please enter the full path to your movies.csv file: ").strip()
        if not os.path.exists(csv_path):
            print(f"❌ File not found: {csv_path}")
            exit()
    movies_data = pd.read_csv(csv_path)
    return movies_data

def recommend(movie_name, movies_data, movie_embeddings):
    """Recommend movies similar to the given movie name using movie embeddings."""
    list_of_all_titles = movies_data['title'].tolist()

    find_close_match = difflib.get_close_matches(movie_name, list_of_all_titles)
    if not find_close_match:
        print(f"❌ No close match found for '{movie_name}'. Please check spelling.")
        return []

    close_match = find_close_match[0]
    index_of_the_movie = movies_data[movies_data.title == close_match].index[0]

    similarity = cosine_similarity(movie_embeddings)
    similarity_score = list(enumerate(similarity[index_of_the_movie]))
    sorted_similar_movies = sorted(similarity_score, key=lambda x: x[1], reverse=True)

    recommended_movies = []
    for movie in sorted_similar_movies[1:30]:
        index = movie[0]
        title_from_index = movies_data.iloc[index].title
        recommended_movies.append(title_from_index)

    return recommended_movies

if __name__ == "__main__":
    print("🎬 Welcome to the ANN Movie Recommendation System 🎥\n")
    movies_data = load_data()
    selected_features = ['genres', 'keywords', 'tagline', 'cast', 'director', 'overview', 'production_companies']
    for feature in selected_features:
        movies_data[feature] = movies_data[feature].fillna('')
    for feature in selected_features:
        movies_data[feature] = movies_data[feature].apply(clean_text)

    combined_features = movies_data[selected_features].apply(lambda x: ' '.join(x), axis=1)

    vectorizer = TfidfVectorizer()
    feature_vectors = vectorizer.fit_transform(combined_features).toarray()

    print("✅ Text features vectorized!")

    # Build the autoencoder model
    input_dim = feature_vectors.shape[1]
    encoding_dim = 128

    input_layer = Input(shape=(input_dim,))
    encoder = Dense(encoding_dim, activation='relu')(input_layer)
    decoder = Dense(input_dim, activation='sigmoid')(encoder)
    autoencoder = Model(inputs=input_layer, outputs=decoder)

    autoencoder.compile(optimizer='adam', loss='mse')
    autoencoder.fit(feature_vectors, feature_vectors, epochs=10, batch_size=256, shuffle=True)

    encoder_model = Model(inputs=input_layer, outputs=encoder)
    movie_embeddings = encoder_model.predict(feature_vectors)

    print("✅ Movie embeddings created!")

    # Get user input and make recommendations
    movie_name = input("Enter your favourite movie name: ")
    recommendations = recommend(movie_name, movies_data, movie_embeddings)

    if recommendations:
        print("\n🍿 Movies recommended for you:\n")
        for i, movie in enumerate(recommendations, 1):
            print(f"{i}. {movie}")
