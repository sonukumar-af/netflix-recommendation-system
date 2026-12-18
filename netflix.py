import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Step 1: Load Netflix dataset




file_path = Path("netflix_titles.csv")

if file_path.exists():
    df = pd.read_csv(file_path)
else:

 data = {
        "title": [
            "Stranger Things", "Dark", "Wednesday",
            "The Witcher", "Money Heist", "Breaking Bad",
            "The Crown", "Lucifer", "Squid Game",
            "All of Us Are Dead"
        ],
        "type": [
            "TV Show", "TV Show", "TV Show", "TV Show",
            "TV Show", "TV Show", "TV Show", "TV Show",
            "TV Show", "TV Show"
        ],
        "listed_in": [
            "Sci-Fi Mystery", "Sci-Fi Mystery Thriller",
            "Fantasy Mystery", "Fantasy Action",
            "Crime Thriller", "Crime Drama",
            "Historical Drama", "Fantasy Crime",
            "Survival Thriller", "Horror Thriller"
        ],
        "description": [
            "Friends discover supernatural mysteries in a small town.",
            "A time travel mystery connects four families.",
            "A girl with psychic powers investigates mysteries.",
            "A monster hunter fights supernatural creatures.",
            "Robbers plan a major heist against a bank.",
            "A chemistry teacher becomes a drug manufacturer.",
            "The life of a queen and the British royal family.",
            "A devil helps police solve criminal cases.",
            "Contestants play deadly games to win a cash prize.",
            "Students fight zombies during a school outbreak."
        ]
    }
 df = pd.DataFrame(data)

# Step 2: Clean the dataset
 for col in ["title", "type", "listed_in", "description"]:
    if col not in df.columns:
        df[col] = ""

 df = df.dropna(subset=["title"]).copy()
df["title"] = df["title"].astype(str)
df = df[df["title"].str.strip() != ""]
df = df.drop_duplicates(subset=["title"]).reset_index(drop=True)

for col in ["type", "listed_in", "description"]:
    df[col] = df[col].fillna("").astype(str)

# Step 3: Combine movie features
df["content"] = (
    df["type"] + " " +
    df["listed_in"] + " " +
    df["description"]
)

# Step 4: Convert text into numerical vectors
tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(df["content"])

# Step 5: Calculate similarity scores
similarity = cosine_similarity(tfidf_matrix)

# Step 6: Recommend similar movies
def recommend_movies(movie_name, top_n=5):
    matches = df.index[
        df["title"].str.contains(
            movie_name, case=False, regex=False
        )
    ].tolist()

    if not matches:
        print("Movie not found. Please try another title.")
        return

    movie_index = matches[0]
    scores = list(enumerate(similarity[movie_index]))

    scores = sorted(
        scores, key=lambda x: x[1], reverse=True
    )

    print(f"\nRecommendations for: {df.loc[movie_index, 'title']}")
    print("-" * 50)

    count = 0
    for index, score in scores:
        if index == movie_index:
            continue

        print(
            f"{count + 1}. {df.loc[index, 'title']} "
            f"({df.loc[index, 'type']})"
        )
        print(f"   Similarity score: {score:.2f}")

        count += 1
        if count == top_n:
            break

# Step 7: Run the recommendation system
print("NETFLIX RECOMMENDATION SYSTEM")
print("Available titles:")
print(df["title"].to_string(index=False))

movie = input("\nEnter a movie or show name: ")
recommend_movies(movie)