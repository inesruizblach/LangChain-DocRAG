---
title: "LangChain-DocRAG"
colorFrom: "purple"
colorTo: "blue"
sdk: "streamlit"
sdk_version: "1.26.0"
app_file: "app.py"
pinned: true
---

# LangChain-DocRAG – Chat with Your PDF Documents using Hugging Face + Local Embeddings

**LangChain-DocRAG** is an AI app that lets you **upload PDF documents** and ask questions about them interactively.  
It uses **LangChain + Hugging Face LLMs + Sentence-Transformers embeddings + ChromaDB** to provide **retrieval-augmented answers** grounded in your documents.

---

## ✨ Features
- Upload one or multiple PDF documents.
- Automatically splits PDFs into chunks for efficient retrieval.
- Local embeddings using **Sentence-Transformers** (no external API calls).
- Vector storage and retrieval via **ChromaDB**.
- Hugging Face hosted LLM generates context-aware answers.
- Source-aware answers with page references.
- Runs in your browser via **Streamlit**.
- Fully open-source and privacy-friendly (no OpenAI dependency).

---

## 🛠️ Tech Stack
- **Python 3.10+**
- **Streamlit** for UI
- **LangChain** for RAG orchestration
- **Hugging Face Inference API** (Mistral or other models) for LLM
- **Sentence-Transformers** for local embeddings
- **ChromaDB** for vector storage
- **PyPDF** for document loading

---

## 📦 Installation

1. **Clone the repository**

```bash
git clone https://github.com/yourusername/LangChain-DocRAG.git
cd LangChain-DocRAG
```

2. **Create Python environment**

```bash
python -m venv venv
source venv/bin/activate   # macOS/Linux
venv\Scripts\activate      # Windows
```

or using conda:

```bash
Copiar código
conda create -n docrag python=3.10 -y
conda activate docrag
```

3. **Install dependencies**

```bash
pip install -r requirements.txt
```

## 🔑 Hugging Face Setup

1. Go to [Hugging Face Tokens](https://huggingface.co/settings/tokens)  
2. Create a **new token** with **read** access  
3. Create a `.env` file in your project root with the following content:

```ini
HUGGINGFACEHUB_API_TOKEN=hf_XXXXXXXXXXXXXXXX
```

4. Add `.env` to `.gitignore` (already included) to avoid exposing your token

---

## Run the App

```bash
streamlit run app.py
```

- Upload PDF documents  
- Click **📚 Process documents** to index PDFs  
- Ask questions in the text input and get answers  
- Answers include **sources** (document name + page)

## ⚙️ Configurable Settings

| Setting         | Description                      | Default                                  |
|-----------------|----------------------------------|-----------------------------------------|
| chunk_size      | Length of text chunks             | 1000                                     |
| chunk_overlap   | Overlap between chunks            | 200                                      |
| k               | Top-K chunks retrieved per query  | 4                                        |
| LLM_REPO        | Hugging Face model repository     | mistralai/Mistral-7B-Instruct-v0.2     |
| EMBEDDING_MODEL | Sentence-Transformers model       | all-mpnet-base-v2                        |

---

## 🖼️ Example Workflow

1. Upload PDFs
2. Click **Process documents** → embeddings stored in `chroma/`  
3. Ask: `"What is the main conclusion of the research paper?"`  
4. LLM responds **using retrieved document content**  
5. Sources show: `"research_paper.pdf · p. 12"`

#### See LangChain-DocRAG in action below - Querying a CV and getting context-aware answers
![LangChain-DocRAG UI](assets/example.png)

---

## 💡 Notes

- Always set the Hugging Face API token in `.env`  
- Embeddings are computed **locally**, LLM uses Hugging Face API  
- For large PDFs, increase `chunk_size` or `k` for broader context   

---

## 📜 License

This project is open-source and available under the **MIT License**.
