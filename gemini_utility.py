import os
import json
import io
from PIL import Image
import google.generativeai as genai

# ---------------- Configuration ----------------
working_directory = os.path.dirname(os.path.abspath(__file__))

config_file_path = os.path.join(working_directory, "config.json")
try:
    with open(config_file_path) as f:
        config_data = json.load(f)
except Exception as e:
    raise RuntimeError(f"Failed to load config.json: {e}")

GOOGLE_API_KEY = config_data.get("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found in config.json")

# Configure Google Generative AI
genai.configure(api_key=GOOGLE_API_KEY)

# ---------------- Models ----------------
def load_gemini_model():
    """
    Loads the Gemini chat model for conversation.
    """
    return genai.GenerativeModel("gemini-2.5-pro")

# ---------------- Image Captioning ----------------
def gemini_pro_vision_response(prompt, image: Image.Image):
    """
    Sends a prompt + image to Gemini Pro Vision and returns the caption.
    """
    model = genai.GenerativeModel("gemini-pro-vision")

    # Convert PIL image to bytes
    img_bytes = io.BytesIO()
    image.save(img_bytes, format="PNG")
    img_bytes = img_bytes.getvalue()

    # Send prompt + image bytes directly
    response = model.generate_content([prompt, img_bytes])
    return response.text

# ---------------- Text Embeddings ----------------
def get_text_embeddings(text: str):
    """
    Returns vector embeddings for the given text.
    """
    embedding_model = "models/embedding-001"
    result = genai.embed_content(model=embedding_model, content=text)
    return result["embedding"]
