import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Sample data for you
data = {
    'title': [
        'The Matrix', 'John Wick', 'The Notebook',
        'Avengers', 'Inception', 'Titanic',
        'The Dark Knight', 'Shutter Island'
    ],
    'description': [
        'A hacker discovers the reality is a simulation.',
        'An ex-hitman seeks revenge.',
        'A love story that spans decades.',
        'Superheroes save the world from alien invasion.',
        'A thief who enters people\'s dreams to steal secrets.',
        'A romance on the ill-fated Titanic ship.',
        'A vigilante fights crime in Gotham City.',
        'A man investigates a psychiatric hospital.'
    ]
}

# Create dataframe
df = pd.DataFrame(data)

# TF-IDF vectorization
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['description'])
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# Recommendation function
def recommend_movie(title):
    idx = df[df['title'] == title].index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:4]
    recommended = [df['title'][i[0]] for i in sim_scores]
    return recommended

# Streamlit UI
st.title("🎬 Movie Recommendation System")
st.write("Get movie suggestions based on your favorite film!")

movie_selected = st.selectbox("Choose a movie:", df['title'].values)

if st.button("Recommend"):
    recommendations = recommend_movie(movie_selected)
    st.success(f"Because you liked **{movie_selected}**, you may also like:")
    for movie in recommendations:
        st.write(f"👉 {movie}")


#streamlit run app.py for runnig the program.