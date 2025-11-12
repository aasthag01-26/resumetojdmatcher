# ==========================
# Resume-to-JD Matcher Model
# ==========================

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import accuracy_score, f1_score, classification_report
import pandas as pd

# 1️⃣ Load Dataset
df = pd.read_csv("synthetic_resume_jd.csv")

print("✅ Dataset Loaded:")
print(df.head(), "\n")

# 2️⃣ Load Sentence Transformer model
print("🔹 Loading model...")
model = SentenceTransformer('all-MiniLM-L6-v2')

# 3️⃣ Encode Resumes and JDs into embeddings
resume_embeddings = model.encode(df["resume_text"].tolist(), convert_to_numpy=True)
jd_embeddings = model.encode(df["jd_text"].tolist(), convert_to_numpy=True)

# 4️⃣ Compute cosine similarity between Resume & JD
similarities = [cosine_similarity([r], [j])[0][0] for r, j in zip(resume_embeddings, jd_embeddings)]

df["similarity_score"] = similarities

# 5️⃣ Decide threshold for good/bad match
threshold = 0.5
df["predicted_label"] = df["similarity_score"].apply(lambda x: 1 if x > threshold else 0)

# 6️⃣ Evaluate Model
acc = accuracy_score(df["label"], df["predicted_label"])
f1 = f1_score(df["label"], df["predicted_label"])

print(f"✅ Accuracy: {acc:.2f}")
print(f"✅ F1 Score: {f1:.2f}")
print("\nDetailed Report:\n", classification_report(df["label"], df["predicted_label"]))

# 7️⃣ Show some examples
print("\n📊 Sample Results:")
print(df.sample(5)[["resume_text", "jd_text", "similarity_score", "predicted_label", "label"]])
