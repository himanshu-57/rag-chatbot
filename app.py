import hashlib
import chromadb
import streamlit as st
from pypdf import PdfReader
from transformers import pipeline

st.title("PDF Chatbot (RAG)")

@st.cache_resource                      # load once, not on every click
def load_llm():
    return pipeline("text-generation", model="Qwen/Qwen2.5-0.5B-Instruct")

@st.cache_resource
def load_db():
    return chromadb.Client()

def chunk(text, size=800, overlap=150):
    step = size - overlap
    return [text[i:i + size] for i in range(0, len(text), step)]

file = st.file_uploader("Upload a PDF", type="pdf")
if not file:
    st.stop()

text = "\n".join(p.extract_text() or "" for p in PdfReader(file).pages)
if not text.strip():
    st.error("No readable text. Is this a scanned PDF?")
    st.stop()

name = "doc_" + hashlib.md5(file.getvalue()).hexdigest()
col = load_db().get_or_create_collection(name, metadata={"hnsw:space": "cosine"})
if col.count() == 0:
    chunks = chunk(text)
    col.add(documents=chunks, ids=[str(i) for i in range(len(chunks))])

question = st.text_input("Ask a question about the PDF")
if question:
    hits = col.query(query_texts=[question], n_results=3)["documents"][0]
    context = "\n---\n".join(hits)
    messages = [
        {"role": "system", "content": "Answer only from the context. If it isn't there, say you don't know."},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]
    with st.spinner("Thinking..."):
        out = load_llm()(messages, max_new_tokens=200, do_sample=False)
    st.write(out[0]["generated_text"][-1]["content"])
    with st.expander("Retrieved passages"):
        for h in hits:
            st.write(h)