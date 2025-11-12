import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# 1️⃣ Load your fine-tuned model
model = SentenceTransformer('fine_tuned_resume_jd_model')

# 2️⃣ Load dataset
df = pd.read_csv("synthetic_resume_jd.csv")

# 3️⃣ Encode both resumes and JDs
resume_embeddings = model.encode(df["resume_text"].tolist())
jd_embeddings = model.encode(df["jd_text"].tolist())

# 4️⃣ Reduce dimensions to 2D using PCA
pca = PCA(n_components=2)
all_embeddings = list(resume_embeddings) + list(jd_embeddings)
reduced = pca.fit_transform(all_embeddings)

# Split back into resumes & JDs
resume_points = reduced[:len(df)]
jd_points = reduced[len(df):]

# 5️⃣ Plot
plt.figure(figsize=(8, 6))
for i, label in enumerate(df["label"]):
    color = "green" if label == 1 else "red"
    plt.plot([resume_points[i,0], jd_points[i,0]], [resume_points[i,1], jd_points[i,1]], color=color, alpha=0.6)
plt.scatter(resume_points[:,0], resume_points[:,1], color='blue', label='Resumes')
plt.scatter(jd_points[:,0], jd_points[:,1], color='orange', label='Job Descriptions')

plt.title("🧠 Resume vs JD Embedding Visualization (PCA)")
plt.xlabel("PCA Dimension 1")
plt.ylabel("PCA Dimension 2")
plt.legend()
plt.grid(True)
plt.show()
