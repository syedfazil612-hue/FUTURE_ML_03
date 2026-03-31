# ==========================================
# 📌 TASK 3: Resume Screening System
# ==========================================

import os
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ==============================
# 📌 Step 1: Load Resumes
# ==============================

RESUME_FOLDER = "resumes"

resumes = []
names = []

for file in os.listdir(RESUME_FOLDER):
    if file.endswith(".txt"):
        with open(os.path.join(RESUME_FOLDER, file), "r", encoding="utf-8") as f:
            resumes.append(f.read())
            names.append(file)

print("✅ Resumes Loaded:", names)

# ==============================
# 📌 Step 2: Job Description
# ==============================

job_description = """
Looking for a Machine Learning Engineer with skills in Python,
Machine Learning, Data Analysis, NLP, and Deep Learning.
"""

# ==============================
# 📌 Step 3: Text Cleaning
# ==============================

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text

resumes_cleaned = [clean_text(r) for r in resumes]
job_cleaned = clean_text(job_description)

# ==============================
# 📌 Step 4: TF-IDF
# ==============================

vectorizer = TfidfVectorizer(stop_words='english')

all_text = resumes_cleaned + [job_cleaned]
tfidf_matrix = vectorizer.fit_transform(all_text)

resume_vectors = tfidf_matrix[:-1]
job_vector = tfidf_matrix[-1]

# ==============================
# 📌 Step 5: Similarity
# ==============================

scores = cosine_similarity(job_vector, resume_vectors)

# ==============================
# 📌 Step 6: Ranking
# ==============================

results = pd.DataFrame({
    "Candidate": names,
    "Score": scores.flatten()
})

results = results.sort_values(by="Score", ascending=False)

# ==============================
# 📌 Step 7: Output
# ==============================

print("\n📊 Candidate Ranking:\n")
print(results)

# ==============================
# 📌 Step 8: Save Output
# ==============================

results.to_csv("candidate_ranking.csv", index=False)

print("\n✅ Results saved as candidate_ranking.csv")