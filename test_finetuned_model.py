from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load fine-tuned model
model = SentenceTransformer("fine_tuned_resume_jd_model")

# Example test
resume = "Python developer with 2 years of backend experience using Flask and SQL."
jd = "Looking for backend developer skilled in Python, Flask, and MySQL."

emb_resume = model.encode([resume])
emb_jd = model.encode([jd])
score = cosine_similarity(emb_resume, emb_jd)[0][0]

print(f"🔹 Similarity Score: {round(score*100, 2)}%")
