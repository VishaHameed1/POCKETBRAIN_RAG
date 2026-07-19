import os
import streamlit as st
import requests
import chromadb
from sentence_transformers import SentenceTransformer

# --- Page Configuration ---
st.set_page_config(page_title="PocketBrain RAG", page_icon="🧠", layout="centered")
st.title("🧠 PocketBrain - Upload & Chat")
st.write("Upload your text files and ask questions directly to your local data.")

# Create a local directory to save uploaded files if it doesn't exist
DB_DIR = os.path.join(os.getcwd(), "chroma_storage")
if not os.path.exists(DB_DIR):
    os.makedirs(DB_DIR)

# --- Database & Model Setup ---
@st.cache_resource
def initialize_rag():
    # 1. Initialize embedding model
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    
    # 2. Setup Persistent ChromaDB (Saves data to your hard drive)
    chroma_client = chromadb.PersistentClient(path=DB_DIR)
    collection = chroma_client.get_or_create_collection(name="user_knowledge_base")
    
    return embedding_model, collection

embedding_model, collection = initialize_rag()

# --- Sidebar for File Upload ---
with st.sidebar:
    st.header("📁 Document Control Room")
    uploaded_file = st.file_uploader("Upload a text file (.txt)", type=["txt"])
    
    if uploaded_file is not None:
        # File ka content read karein
        file_contents = uploaded_file.read().decode("utf-8")
        
        # Simple Chunking: Paragraphs ke hisaab se text ko todna (Splitting by empty lines)
        # Yeh rules optimize karne ke liye hote hain taaki data manageable ho
        chunks = [chunk.strip() for chunk in file_contents.split("\n\n") if chunk.strip()]
        
        if st.button("🚀 Index Document Chunks"):
            with st.spinner("Processing text and creating embeddings..."):
                # Har chunk ke liye unique ID generate karna aur store karna
                embeddings = embedding_model.encode(chunks).tolist()
                ids = [f"{uploaded_file.name}_chunk_{i}" for i in range(len(chunks))]
                
                collection.add(
                    documents=chunks,
                    embeddings=embeddings,
                    ids=ids
                )
                st.success(f"Successfully added {len(chunks)} chunks from '{uploaded_file.name}' to Local DB!")

    # Database state metadata overview
    st.markdown("---")
    try:
        total_docs = collection.count()
        st.metric(label="Total Chunks in DB", value=total_docs)
    except:
        st.metric(label="Total Chunks in DB", value=0)

# --- Main UI Chat Input ---
user_question = st.text_input("Ask something about your documents:", placeholder="What does my document say about...?")

if user_question:
    if collection.count() == 0:
        st.warning("⚠️ Drop/Upload a text file in the sidebar first and hit index!")
    else:
        with st.spinner("Searching local brains..."):
            # 3. Retrieve context matching the user's question
            query_embedding = embedding_model.encode([user_question]).tolist()
            results = collection.query(query_embeddings=query_embedding, n_results=2) # Top 2 chunks pull kar rahe hain
            
            # Sub-lists flatten kar rahe hain extracted materials ke liye
            retrieved_chunks = results['documents'][0]
            context_string = "\n\n".join(retrieved_chunks)
            
            # Collapsible view inside Streamlit layout
            with st.expander("🔍 View Matching Context From Files"):
                for idx, chunk in enumerate(retrieved_chunks):
                    st.info(f"Chunk {idx+1}: {chunk}")
            
            # 4. Prompting local Llama 3 via Ollama
            system_prompt = (
                "You are an AI assistant. Answer the question using ONLY the provided context. "
                "If the context is insufficient, state clearly that you don't know based on available docs."
            )
            user_prompt = f"Context:\n{context_string}\n\nQuestion: {user_question}"
            
            url = "http://localhost:11434/api/generate"
            payload = {
                "model": "llama3",
                "system": system_prompt,
                "prompt": user_prompt,
                "stream": False
            }
            
            try:
                response = requests.post(url, json=payload)
                answer = response.json().get("response", "No response generated.")
                
                st.subheader("🤖 PocketBrain Response:")
                st.success(answer)
                
            except requests.exceptions.ConnectionError:
                st.error("Error: Make sure Ollama app is running on your machine!")