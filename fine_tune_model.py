from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader
import pandas as pd

# Load your dataset
df = pd.read_csv("synthetic_resume_jd.csv")

# Create InputExamples for training
train_examples = []
for _, row in df.iterrows():
    train_examples.append(
        InputExample(
            texts=[row["resume_text"], row["jd_text"]],
            label=float(row["label"])
        )
    )

# Create dataloader
train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=8)

# Load base model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Define loss (Cosine Similarity Loss works best for semantic tasks)
train_loss = losses.CosineSimilarityLoss(model)

# Fine-tune the model
model.fit(
    train_objectives=[(train_dataloader, train_loss)],
    epochs=2,  # You can increase to 3–4 later
    warmup_steps=10,
    show_progress_bar=True
)

# Save your fine-tuned model
model.save("fine_tuned_resume_jd_model")

print("✅ Fine-tuning complete! Model saved as 'fine_tuned_resume_jd_model'")
