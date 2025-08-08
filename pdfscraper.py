# app.py
import os
import pickle
import faiss
import numpy as np
import google.generativeai as genai
import streamlit as st
from PyPDF2 import PdfReader
from io import BytesIO

# === CONFIGURATION ===
# Access the API key from Streamlit secrets.
# For local testing, you can use a .streamlit/secrets.toml file.
# For deployment, set the secret in the Streamlit Cloud dashboard.
try:
    genai.configure(api_key=st.secrets["GEMINI_API_KEY"])
except KeyError:
    st.error("Please add your Gemini API key to Streamlit secrets.")
    st.stop()

# --- App Settings ---
CHUNK_SIZE = 300
CHUNK_OVERLAP = 30
TOP_K = 5
EMBEDDING_MODEL = "models/embedding-001"
GENERATIVE_MODEL = "gemini-2.5-flash"


# === CORE LOGIC ===
@st.cache_resource
def setup_rag_pipeline(pdf_file_path):
    """
    Sets up the entire RAG pipeline for the given PDF.
    This function is cached, so it only runs once per file upload.
    """
    st.info("📄 Extracting text from PDF...")
    try:
        reader = PdfReader(pdf_file_path)
        full_text = ""
        for page in reader.pages:
            full_text += page.extract_text() + "\n"
    except Exception as e:
        st.error(f"Error extracting text from PDF: {e}")
        return None, None

    st.info("✂️ Chunking text...")
    words = full_text.split()
    chunks = []
    for i in range(0, len(words), CHUNK_SIZE - CHUNK_OVERLAP):
        chunk = " ".join(words[i:i + CHUNK_SIZE])
        if len(chunk) > 50:
            chunks.append(chunk)

    st.info(f"🧠 Embedding {len(chunks)} chunks and building FAISS index...")
    valid_chunks = []
    embeddings = []
    for chunk in chunks:
        try:
            res = genai.embed_content(
                model=EMBEDDING_MODEL,
                content=chunk,
                task_type="retrieval_document"
            )
            embeddings.append(res["embedding"])
            valid_chunks.append(chunk)
        except Exception as e:
            st.warning(f"Skipping a chunk due to an embedding error: {e}")

    embedding_dim = len(embeddings[0])
    index = faiss.IndexFlatL2(embedding_dim)
    index.add(np.array(embeddings).astype("float32"))
    
    return index, valid_chunks

def get_answer(index, chunks, question):
    """
    Gets the most relevant context and generates an answer using the generative model.
    """
    try:
        # Get query embedding
        query_embed = genai.embed_content(
            model=EMBEDDING_MODEL,
            content=question,
            task_type="retrieval_query"
        )["embedding"]

        # Search top_k chunks
        D, I = index.search(np.array([query_embed], dtype="float32"), TOP_K)
        top_chunks = [chunks[i] for i in I[0]]
        context = "\n---\n".join(top_chunks)
        
        # Generate answer with the generative model
        model = genai.GenerativeModel(model_name=GENERATIVE_MODEL)
        response = model.generate_content(f"""
        You are a helpful assistant.
        Here is some context:
        {context}

        Based on the above, answer the question:
        {question}
        """)
        return response.text, context
    except Exception as e:
        return f"Error generating answer: {e}", None


# === STREAMLIT APP LAYOUT ===
st.set_page_config(page_title="PDF Chatbot", layout="wide")

st.title("📄 PDF Chatbot")
st.markdown("Upload a PDF and ask questions about its content.")

# Initialize session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar for file upload
with st.sidebar:
    st.header("Upload PDF")
    uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")

    if uploaded_file:
        # Clear cache and reset chat history for a new file
        if st.session_state.get("last_uploaded_file") != uploaded_file.name:
            st.cache_resource.clear()
            st.session_state.messages = []
            st.session_state["last_uploaded_file"] = uploaded_file.name

        with st.spinner("Processing PDF and setting up the chatbot..."):
            index, chunks = setup_rag_pipeline(BytesIO(uploaded_file.getvalue()))
        
        if index and chunks:
            st.success(f"Successfully processed {uploaded_file.name}!")
            st.session_state.index = index
            st.session_state.chunks = chunks

# Main chat interface
if not st.session_state.get("index"):
    st.warning("Please upload a PDF file to begin.")
else:
    # Display chat messages from history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Accept user input
    if prompt := st.chat_input("Ask a question about the PDF..."):
        # Display user message in chat message container
        with st.chat_message("user"):
            st.markdown(prompt)
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Generate and display assistant response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response_text, context = get_answer(st.session_state.index, st.session_state.chunks, prompt)
            st.markdown(response_text)
            st.session_state.messages.append({"role": "assistant", "content": response_text})

            if st.session_state.get("debug_mode", False):
                with st.expander("Show Context"):
                    st.code(context)