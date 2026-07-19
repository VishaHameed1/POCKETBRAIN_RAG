# 🧠 PocketBrain RAG

PocketBrain RAG is a 100% free, fully local Retrieval-Augmented Generation (RAG) system built with **Python**, **Streamlit**, **ChromaDB**, and **Ollama**. It allows you to upload personal text documents and query them privately without sending any data over the internet or requiring paid cloud API keys (like OpenAI).

---

## 🚀 Features

*   **100% Local & Private:** Your files, vector database, embedding calculations, and LLM inferences run completely offline on your own machine.
*   **Persistent Storage:** Uses a local persistent vector database (`ChromaDB`) to remember your indexed documents even after an app restart.
*   **Interactive Web UI:** Built with Streamlit for clean drag-and-drop document uploading and an intuitive QA chat dashboard.
*   **Dual-Stage Retrieval:** Extracts the top matching context chunks mathematically using local text embeddings before generating responses.

---

## 🛠️ Tech Stack

*   **Frontend:** [Streamlit](https://streamlit.io/)
*   **Vector Database:** [ChromaDB](https://www.trychroma.com/) (Persistent Local Storage)
*   **Embedding Model:** `all-MiniLM-L6-v2` via [Sentence-Transformers](https://sbert.net/) (~100MB lightweight model running on CPU/GPU)
*   **Local LLM Framework:** [Ollama](https://ollama.com/) (Running `Llama 3`)

---

## ⚙️ Prerequisites & Setup

### 1. Install Ollama and Llama 3
1. Download and install **Ollama** from [ollama.com](https://ollama.com).
2. Open your terminal/command prompt and download the Llama 3 model:
   ```bash
   ollama run llama3

```

*(Note: Once the download completes, you can close that prompt window. Ollama will keep running quietly in your background.)*

### 2. Clone the Repository

```bash
git clone [https://github.com/VishaHameed1/POCKETBRAIN_RAG.git](https://github.com/VishaHameed1/POCKETBRAIN_RAG.git)
cd POCKETBRAIN_RAG

```

### 3. Install Python Dependencies

Install the required packages using `pip`:

```bash
pip install streamlit chromadb sentence-transformers requests

```

---

## 🏃 How to Run the Project

Instead of running a standard Python invocation, launch the web dashboard using Streamlit:

```bash
streamlit run local_rag.py

```

Your default browser should automatically open a new tab at `http://localhost:8501`.

---

## 📖 How it Works

1. **Document Intake:** Drop a `.txt` file into the sidebar uploader.
2. **Chunking & Embedding:** The script partitions text into paragraph-sized chunks. The `SentenceTransformer` converts those chunks into dense vector representations.
3. **Local Storage:** The vectors along with original document strings are stored inside the local directory `chroma_storage/`.
4. **Semantic Search:** When you ask a question, your query is mathematically evaluated against your stored chunks to pull the most matching contextual information.
5. **Response Generation:** The query and the specific matching chunks are bundled inside a rigid system prompt and evaluated locally by `Llama 3` via Ollama's local API endpoint.

