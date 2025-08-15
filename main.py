import os
import streamlit as st
from PIL import Image
from streamlit_option_menu import option_menu
from gemini_utility import (
    load_gemini_model,
    gemini_pro_vision_response,
    get_text_embeddings
)

# Page config
st.set_page_config(
    page_title="Gemini AI",
    page_icon="🧠",
    layout="centered"
)

# Sidebar menu with proper icons
with st.sidebar:
    selected = option_menu(
        "Gemini AI",
        ["ChatBot", "Image Captioning", "Embed Text", "Ask Me Anything"],
        menu_icon="robot",
        icons=["chat-dots-fill", "image-fill", "file-earmark-text-fill", "patch-question-fill"],
        default_index=0
    )

# Map Gemini roles to Streamlit roles
def translate_role_for_streamlit(user_role):
    return "assistant" if user_role == "model" else user_role

# ---------------- ChatBot ----------------
if selected == "ChatBot":
    st.title("🤖 ChatBot")
    model = load_gemini_model()

    if "chat_sessions" not in st.session_state:
        st.session_state.chat_sessions = model.start_chat(history=[])

    for message in st.session_state.chat_sessions.history:
        with st.chat_message(translate_role_for_streamlit(message.role)):
            st.markdown(message.parts[0].text)

    user_input = st.chat_input("Ask Gemini Pro anything...")
    if user_input:
        st.chat_message("user").markdown(user_input)
        response = st.session_state.chat_sessions.send_message(user_input)
        with st.chat_message("assistant"):
            st.markdown(response.candidates[0].content.parts[0].text)

# ---------------- Image Captioning ----------------
if selected == "Image Captioning":
    st.title("📷 Snap Narrate")
    uploaded_image = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if uploaded_image:
        image = Image.open(uploaded_image)
        col1, col2 = st.columns(2)
        with col1:
            st.image(image.resize((800, 500)))
        if st.button("Generate Caption"):
            prompt = "Describe the image in detail."
            caption = gemini_pro_vision_response(prompt, image)
            with col2:
                st.info(caption)

# ---------------- Embed Text ----------------
if selected == "Embed Text":
    st.title("🔡 Text Embeddings")
    text_input = st.text_area("Enter text to generate embeddings:")
    if st.button("Generate Embeddings"):
        if text_input.strip():
            embeddings = get_text_embeddings(text_input)
            st.success("✅ Embeddings generated!")
            st.write(embeddings)
            st.caption(f"Embedding length: {len(embeddings)}")
        else:
            st.warning("⚠ Please enter some text.")

# ---------------- Ask Me Anything (ChatGPT-style) ----------------
if selected == "Ask Me Anything":
    st.title("💬 Ask Me Anything")
    model = load_gemini_model()

    if "qa_sessions" not in st.session_state:
        st.session_state.qa_sessions = model.start_chat(history=[])

    for message in st.session_state.qa_sessions.history:
        with st.chat_message(translate_role_for_streamlit(message.role)):
            st.markdown(message.parts[0].text)

    question = st.chat_input("Type your question...")
    if question:
        st.chat_message("user").markdown(question)
        response = st.session_state.qa_sessions.send_message(question)
        with st.chat_message("assistant"):
            st.markdown(response.candidates[0].content.parts[0].text)
