# PDF Chatbot (RAG)

Upload a PDF and ask questions about it. The app retrieves the most relevant passages and asks a small language model to answer from them.

**Live demo:** https://rag-chatbot-zbkjvaggqpwtodtyeeozkx.streamlit.app/

## How it works

PDF → text → chunks → embeddings → ChromaDB → top 3 chunks → LLM → answer

1. `pypdf` extracts the text.
2. The text is split into 800-character chunks with 150 characters of overlap.
3. ChromaDB embeds each chunk with its default model (all-MiniLM-L6-v2) and stores it in memory.
4. The question is embedded and the 3 closest chunks are retrieved by cosine distance.
5. Qwen2.5-0.5B-Instruct answers using those chunks as context.

The retrieved passages are shown in the app so answers can be checked.

## Tech stack

Python, Streamlit, ChromaDB, Hugging Face Transformers, PyTorch, pypdf

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Limitations

- Scanned PDFs are not supported (no OCR).
- The small model can give weak or incorrect answers, even with the right passages.
- Each question is answered independently, with no chat history.
- The index is held in memory and is lost when the app restarts.