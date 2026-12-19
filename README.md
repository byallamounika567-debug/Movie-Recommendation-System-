# Movie-Recommendation-System-
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Movie dataset
data = {
    'title': [
        'Avatar',
        'Titanic',
        'Avengers',
        'Iron Man',
        'Interstellar',
        'The Notebook',
        'Spider-Man',
        'Inception',
        'Joker',
        'The Dark Knight'
    ],

    'genre': [
        'Action Adventure Sci-Fi',
        'Romance Drama',
        'Action Adventure Sci-Fi',
        'Action Sci-Fi',
        'Sci-Fi Drama Adventure',
        'Romance Drama',
        'Action Adventure',
        'Sci-Fi Thriller',
        'Drama Thriller',
        'Action Crime Thriller'
    ]
}

# Create DataFrame
movies = pd.DataFrame(data)

# Convert genres into numerical features
cv = CountVectorizer()
genre_matrix = cv.fit_transform(movies['genre'])

# Calculate similarity
similarity = cosine_similarity(genre_matrix)

# Recommendation function
def recommend_movie(movie_name):

    movie_name = movie_name.lower()

    if movie_name not in movies['title'].str.lower().values:
        print("Movie not found!")
        return

    index = movies[
        movies['title'].str.lower() == movie_name
    ].index[0]

    scores = list(enumerate(similarity[index]))

    scores = sorted(
        scores,
        key=lambda x: x[1],
        reverse=True
    )

    print("\nRecommended Movies:")

    count = 0

    for i in scores[1:]:
        print(movies.iloc[i[0]]['title'])
        count += 1

        if count == 5:
            break


# Main program
print("🎬 MOVIE RECOMMENDATION SYSTEM")

print("\nAvailable Movies:")
for movie in movies['title']:
    print("-", movie)

movie = input("\nEnter your favourite movie: ")

recommend_movie(movie)
