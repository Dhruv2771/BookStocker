import streamlit as st
import os
import torch
import docx
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import faiss
import numpy as np

# Suppress symlink warning
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# --- CONFIGURATION ---
DATA_DIR = "Data"
IMAGE_DIR = os.path.join(DATA_DIR, "images")
# VECTOR_DB_PATH and CHUNKS_PATH will be generated dynamically per book
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
LLM_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
CHUNK_SIZE = 300
CHUNK_OVERLAP = 100

st.set_page_config(page_title="Book Assistant", layout="wide")

@st.cache_resource
def load_models():
    # Load Embedding Model
    with st.spinner("Loading Embedding Model..."):
        embedder = SentenceTransformer(EMBEDDING_MODEL_NAME, device='cpu')
    return embedder

@st.cache_resource
def load_local_llm():
    with st.spinner(f"Loading Local LLM ({LLM_MODEL_NAME})..."):
        tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME)
        model = AutoModelForCausalLM.from_pretrained(LLM_MODEL_NAME)
        return pipeline("text-generation", model=model, tokenizer=tokenizer, max_new_tokens=250, do_sample=False)

@st.cache_resource
def process_data(_embedder, book_filename):
    vector_db_path = f"vector_db_{book_filename}.index"
    chunks_path = f"chunks_{book_filename}.txt"

    if os.path.exists(vector_db_path) and os.path.exists(chunks_path):
        # Load existing index
        index = faiss.read_index(vector_db_path)
        with open(chunks_path, 'r', encoding='utf-8') as f:
            chunks = f.read().split('<CHUNK_SEP>')
        return index, chunks

    # If no existing index, create one
    with st.spinner(f"Reading {book_filename} and building Vector Database... This might take a minute."):
        doc = docx.Document(os.path.join(DATA_DIR, book_filename))
        paragraphs = [para.text.strip() for para in doc.paragraphs if para.text.strip()]
        
        # Paragraph-aware chunking to preserve formatting
        chunks = []
        current_chunk = ""
        current_word_count = 0
        
        for para in paragraphs:
            para_word_count = len(para.split())
            if current_word_count + para_word_count > CHUNK_SIZE and current_chunk:
                chunks.append(current_chunk.strip())
                current_chunk = para + "\n\n"
                current_word_count = para_word_count
            else:
                current_chunk += para + "\n\n"
                current_word_count += para_word_count
                
        if current_chunk:
            chunks.append(current_chunk.strip())

        # Embed and index
        if not chunks:
             # Fallback if empty document
             chunks = ["Empty document"]
        embeddings = _embedder.encode(chunks, convert_to_numpy=True)
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatL2(dimension)
        index.add(embeddings)

        # Save to disk
        faiss.write_index(index, vector_db_path)
        with open(chunks_path, 'w', encoding='utf-8') as f:
            f.write('<CHUNK_SEP>'.join(chunks))

        return index, chunks

def generate_answer(query, index, chunks, embedder, local_pipe):
    # Retrieve top 3 chunks
    query_embed = embedder.encode([query], convert_to_numpy=True)
    distances, indices = index.search(query_embed, 3)
    
    top_chunks = [chunks[i] for i in indices[0]]
    context = "\n\n".join(top_chunks)
    
    try:
        prompt_answer = f"<|im_start|>system\nYou are an expert assistant. Provide a detailed answer to the question based ONLY on the context.<|im_end|>\n<|im_start|>user\nContext: {context}\n\nQuestion: {query}<|im_end|>\n<|im_start|>assistant\n"
        answer = local_pipe(prompt_answer, max_new_tokens=150, return_full_text=False)[0]['generated_text'].strip()
    except Exception as e:
        answer = f"**Error generating answer with Local AI:** {str(e)}"
    
    # Extract original text (the most relevant chunk, approx 1-2 paragraphs)
    original_text = top_chunks[0]
    # Ensure blockquote applies to all paragraphs
    formatted_original = original_text.replace('\n', '\n> ')
    
    # Assemble the final formatted response directly from the book text
    final_output = f"### AI Answer\n{answer}\n\n"
    final_output += f"### Most Relevant Excerpt from Book\n> {formatted_original}\n\n"
    
    return final_output

# Main App
st.title("Book AI Assistant")
st.markdown("Ask any question about the Books.")

embedder = load_models()

local_pipe = load_local_llm()

# Book selection logic
st.sidebar.title("Books")
available_books = [f for f in os.listdir(DATA_DIR) if f.endswith('.docx')]
if not available_books:
    st.error("No DOCX files found in the Data directory.")
    st.stop()

selected_book = st.sidebar.selectbox("Select a book to query:", available_books)

# Ensure chat resets when book changes
if "current_book" not in st.session_state or st.session_state.current_book != selected_book:
    st.session_state.current_book = selected_book
    st.session_state.messages = [] # Reset chat when book changes

index, chunks = process_data(embedder, selected_book)

st.sidebar.markdown("---")
# Image viewer logic
st.sidebar.title("Image Viewer")
st.sidebar.markdown("Images available in the book:")
if os.path.exists(IMAGE_DIR):
    images = [f for f in os.listdir(IMAGE_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    selected_img = st.sidebar.selectbox("Select an image to view:", ["None"] + images)
    if selected_img != "None":
        st.sidebar.image(os.path.join(IMAGE_DIR, selected_img))

# Chat interface
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask a question about the book..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = generate_answer(prompt, index, chunks, embedder, local_pipe)
            st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})
