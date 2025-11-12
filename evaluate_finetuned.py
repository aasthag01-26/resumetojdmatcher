import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import accuracy_score, f1_score, classification_report

# Load fine-tuned model
model = SentenceTransformer('fine_tuned_resume_jd_model')

# Load dataset
df = pd.read_csv("synthetic_resume_jd.csv")

# Encode resumes and JDs
resume_embeddings = model.encode(df["resume_text"].tolist(), convert_to_numpy=True)
jd_embeddings = model.encode(df["jd_text"].tolist(), convert_to_numpy=True)

# Compute cosine similarity
similarities = [cosine_similarity([r], [j])[0][0] for r, j in zip(resume_embeddings, jd_embeddings)]

# Predict labels using a threshold
threshold = 0.5
df["predicted_label"] = [1 if s > threshold else 0 for s in similarities]

# Evaluate
acc = accuracy_score(df["label"], df["predicted_label"])
f1 = f1_score(df["label"], df["predicted_label"])
for t in [0.4, 0.5, 0.6, 0.7]:
    preds = [1 if s > t else 0 for s in similarities]
    print(f"Threshold {t}: Accuracy = {accuracy_score(df['label'], preds):.2f}")


print(f"✅ Fine-tuned Model Accuracy: {acc:.2f}")
print(f"✅ F1 Score: {f1:.2f}")
print("\nDetailed Report:\n", classification_report(df["label"], df["predicted_label"]))
