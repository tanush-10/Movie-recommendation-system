import os
import numpy as np
import pandas as pd
import difflib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def load_data():
    """Load movie data safely, automatically finding movies.csv in the script folder."""
    
    # Get the folder where this script (a.py) is located
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(script_dir, "movies.csv")

    # If movies.csv not found, ask the user for a path
    if not os.path.exists(csv_path):
        print("⚠️  'movies.csv' not found in current folder.")
        csv_path = input("👉 Please enter the full path to your movies.csv file: ").strip()
        if not os.path.exists(csv_path):
            print(f"❌ File not found: {csv_path}")
            exit()

    # Load the CSV
    movies_data = pd.read_csv(csv_path)
    return movies_data


def prepare_features(movies_data):
    """Prepare TF-IDF vectors for similarity comparison."""
    selected_features = ['genres', 'keywords', 'tagline', 'cast', 'director']
    for feature in selected_features:
        movies_data[feature] = movies_data[feature].fillna('')

    combined_features = (
        movies_data['genres'] + ' ' +
        movies_data['keywords'] + ' ' +
        movies_data['tagline'] + ' ' +
        movies_data['cast'] + ' ' +
        movies_data['director']
    )

    vectorizer = TfidfVectorizer()
    feature_vectors = vectorizer.fit_transform(combined_features)
    similarity = cosine_similarity(feature_vectors)

    return similarity


def recommend(movie_name, movies_data, similarity):
    """Recommend movies similar to the given movie name."""
    list_of_all_titles = movies_data['title'].tolist()

    find_close_match = difflib.get_close_matches(movie_name, list_of_all_titles)
    if not find_close_match:
        print(f"❌ No close match found for '{movie_name}'. Please check spelling.")
        return []

    close_match = find_close_match[0]
    index_of_the_movie = movies_data[movies_data.title == close_match].index[0]

    similarity_score = list(enumerate(similarity[index_of_the_movie]))
    sorted_similar_movies = sorted(similarity_score, key=lambda x: x[1], reverse=True)

    recommended_movies = []
    for movie in sorted_similar_movies[1:30]:  # skip the first one (itself)
        index = movie[0]
        title_from_index = movies_data.iloc[index].title
        recommended_movies.append(title_from_index)

    return recommended_movies


if __name__ == "__main__":
    print("🎬 Welcome to the AI Movie Recommendation System 🎥\n")

    # Step 1: Load data
    movies_data = load_data()

    # Step 2: Prepare similarity matrix
    print("🔄 Preparing data... please wait.")
    similarity = prepare_features(movies_data)
    print("✅ Data ready!\n")

    # Step 3: Take user input and show recommendations
    movie_name = input("Enter your favourite movie name: ")
    recommendations = recommend(movie_name, movies_data, similarity)

    if recommendations:
        print("\n🍿 Movies recommended for you:\n")
        for i, movie in enumerate(recommendations, 1):
            print(f"{i}. {movie}")
