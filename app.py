import gradio as gr
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load pre-trained model (same as used in training)
model = SentenceTransformer('fine_tuned_resume_jd_model')

# Define similarity function
def match_score(resume_text, jd_text):
    if not resume_text.strip() or not jd_text.strip():
        return "⚠️ Please enter both Resume and Job Description!"
    
    resume_emb = model.encode([resume_text])
    jd_emb = model.encode([jd_text])
    
    score = cosine_similarity(resume_emb, jd_emb)[0][0]
    score_percent = round(score * 100, 2)
    
    if score >= 0.7:
        result = f"✅ Strong Match ({score_percent}%)"
    elif score >= 0.4:
        result = f"🟡 Moderate Match ({score_percent}%)"
    else:
        result = f"❌ Weak Match ({score_percent}%)"
    
    return result

# Create Gradio interface
demo = gr.Interface(
    fn=match_score,
    inputs=[
        gr.Textbox(lines=6, placeholder="Paste Resume text here...", label="Resume"),
        gr.Textbox(lines=6, placeholder="Paste Job Description here...", label="Job Description")
    ],
    outputs="text",
    title="📄 Resume-to-JD Matcher",
    description="Check how well a Resume matches a Job Description using AI-powered semantic similarity."
)

# Launch the web app
demo.launch()
