# 🤖 RAG Chatbot

Document-aware chatbot built with LangChain and OpenAI. Upload PDFs and ask questions 

[![Streamlit App](https://rag-chatbot-zbkjvaggqpwtodtyeeozkx.streamlit.app/)

---

## What it does

Most chatbot demos just prompt an LLM and hope for the best. This one retrieves the actual relevant paragraphs from your documents first, then asks the LLM to answer using only that context. The result is that every answer comes with a source citation — you can verify it yourself.

**Pipeline:**
```
PDF → chunks → embeddings → ChromaDB → query → top-3 chunks → GPT-3.5 → answer + citations
```

**Evaluation on 50-document corpus, 20 test questions:**
- Answer relevance: ~91%
- Faithfulness to source: ~94%

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Document loading | LangChain PyPDFLoader |
| Text splitting | RecursiveCharacterTextSplitter |
| Embeddings | OpenAI text-embedding-3-small |
| Vector store | ChromaDB |
| LLM | gpt-3.5-turbo |
| Memory | ConversationBufferMemory |
| Frontend | Streamlit |

---

## Chunking Strategy

chunk_size=1000 with overlap=200. Tested chunk sizes from 500 to 2000 — 1000 gave the best balance between retrieval precision and answer completeness. Smaller chunks caused answers to be cut off mid-explanation; larger chunks retrieved too much irrelevant context.

---

## Project Structure

```
rag-chatbot/
├── app.py                  # Streamlit demo
├── requirements.txt
├── notebooks/
│   └── rag_pipeline.ipynb  # Full LangChain RAG implementation
├── .streamlit/
│   └── config.toml
└── README.md
```

## Author

**Himanshu** — B.Tech CSE, MD University
[LinkedIn](https://www.linkedin.com/in/himanshu-906193348/) · [GitHub](https://github.com/himanshu-57)
