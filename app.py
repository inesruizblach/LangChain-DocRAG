import os
import shutil
import tempfile
from typing import List

import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


# ENV
load_dotenv()
HF_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN") or os.getenv("HF_TOKEN")

if not HF_TOKEN:
    st.warning(
        "⚠️ Hugging Face API token not found. "
        "Create a .env file with HUGGINGFACEHUB_API_TOKEN or HF_TOKEN."
    )

# CONFIG
PERSIST_DIR = "chroma"
EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
LLM_REPO = "mistralai/Mistral-7B-Instruct-v0.2"

# HELPERS
def _save_uploaded_pdfs(uploaded_files) -> List[str]:
    tmp_dir = tempfile.mkdtemp(prefix="pdfchat_")
    paths = []
    for uf in uploaded_files:
        path = os.path.join(tmp_dir, uf.name)
        with open(path, "wb") as f:
            f.write(uf.getbuffer())
        paths.append(path)
    return paths


def load_pdfs(paths: List[str]) -> List:
    docs = []
    for path in paths:
        loader = PyPDFLoader(path)
        loaded = loader.load()
        fname = os.path.basename(path)
        for d in loaded:
            d.metadata["source"] = fname
        docs.extend(loaded)
    return docs


# VECTORSTORE

def build_vectorstore(docs: List, chunk_size: int, chunk_overlap: int, persist_dir: str) -> Chroma:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    splits = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    vs = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory=persist_dir,
        collection_name="doc_rag",
    )
    return vs


def format_sources(retrieved_docs: List) -> List[str]:
    out = []
    for d in retrieved_docs:
        src = d.metadata.get("source", "unknown")
        page = d.metadata.get("page")
        if page is not None:
            out.append(f"{src} · p. {int(page) + 1}")
        else:
            out.append(src)

    seen, unique = set(), []
    for x in out:
        if x not in seen:
            unique.append(x)
            seen.add(x)
    return unique


def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)


# RAG (LangChain 1.x LCEL)

def build_rag_chain(vs: Chroma, k: int):
    retriever = vs.as_retriever(search_kwargs={"k": k})

    llm = HuggingFaceEndpoint(
        repo_id=LLM_REPO,
        task="text-generation",
        max_new_tokens=512,
        temperature=0.0,
        huggingfacehub_api_token=HF_TOKEN,
    )

    chat = ChatHuggingFace(llm=llm)

    system_prompt = (
        "You are a document question answering assistant.\n"
        "Answer ONLY using the provided CONTEXT.\n"
        "If the answer is not present, say: "
        "'I cannot find that information in the uploaded documents.'\n\n"
        "CONTEXT:\n{context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{question}")
    ])

    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | chat
        | StrOutputParser()
    )

    return rag_chain, retriever


# STREAMLIT UI

st.set_page_config(page_title="LangChain-DocRAG", layout="wide")
st.title("📄 LangChain-DocRAG")
st.write("Chat with your PDF documents using Hugging Face LLMs and local embeddings.")

uploaded_files = st.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)
chunk_size = st.sidebar.slider("Chunk size", 500, 2000, 1000)
chunk_overlap = st.sidebar.slider("Chunk overlap", 50, 500, 200)
k = st.sidebar.slider("Top-K retrieved chunks", 1, 10, 4)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# PROCESS DOCUMENTS
if st.button("📚 Process documents") and uploaded_files:
    # Ensure persist directory exists and is writable
    try:
        if os.path.isdir(PERSIST_DIR):
            # Remove extended attributes (macOS ACLs)
            os.system(f"xattr -c {PERSIST_DIR}")
            shutil.rmtree(PERSIST_DIR, ignore_errors=True)

        os.makedirs(PERSIST_DIR, exist_ok=True)
        os.chmod(PERSIST_DIR, 0o700)  # owner read/write/execute

    except Exception as e:
        st.warning(f"Cannot write to '{PERSIST_DIR}'. Using temporary folder instead.")
        PERSIST_DIR = tempfile.mkdtemp(prefix="chroma_")

    with st.spinner("Processing documents..."):
        # Save uploaded PDFs
        paths = _save_uploaded_pdfs(uploaded_files)
        docs = load_pdfs(paths)

        # Build vectorstore
        vs = build_vectorstore(docs, chunk_size, chunk_overlap, PERSIST_DIR)

        # Build RAG chain + retriever
        rag_chain, retriever = build_rag_chain(vs, k)

        # Save in session_state
        st.session_state["vs"] = vs
        st.session_state["rag_chain"] = rag_chain
        st.session_state["retriever"] = retriever

    st.success(f"Documents indexed successfully! Vectorstore at: {PERSIST_DIR}")


# CHAT
question = st.text_input("Ask a question about your documents")

if question and "rag_chain" in st.session_state:
    with st.spinner("Thinking..."):
        rag_chain = st.session_state["rag_chain"]
        retriever = st.session_state["retriever"]

        answer = rag_chain.invoke(question)
        ctx_docs = retriever.invoke(question)

        sources = format_sources(ctx_docs)

        st.session_state.chat_history.append(f"User: {question}")
        st.session_state.chat_history.append(f"Assistant: {answer}")

        st.markdown("### Answer")
        st.write(answer)

        if sources:
            st.markdown("### Sources")
            for s in sources:
                st.write(f"- {s}")


if st.session_state.chat_history:
    st.markdown("### Chat History")
    for msg in st.session_state.chat_history:
        st.write(msg)
