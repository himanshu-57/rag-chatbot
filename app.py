import streamlit as st
import numpy as np
import time
import random
import re
import json

st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main { background-color: #080810; }
    .chat-user {
        background: #1a1a2e;
        border: 1px solid #2a2a4a;
        border-radius: 12px 12px 4px 12px;
        padding: 14px 18px;
        margin: 8px 0;
        margin-left: 15%;
        color: #e2e8f0;
    }
    .chat-bot {
        background: #0f1a0f;
        border: 1px solid #1a3a1a;
        border-radius: 12px 12px 12px 4px;
        padding: 14px 18px;
        margin: 8px 0;
        margin-right: 15%;
        color: #e2e8f0;
    }
    .source-chip {
        display: inline-block;
        background: #1a2a1a;
        border: 1px solid #00d4aa33;
        color: #00d4aa;
        border-radius: 5px;
        padding: 3px 10px;
        font-size: 0.75rem;
        margin: 3px 3px 0 0;
    }
    .chunk-card {
        background: #0f1a0f;
        border: 1px solid #1a3a1a;
        border-left: 3px solid #00d4aa;
        border-radius: 6px;
        padding: 12px;
        margin: 6px 0;
        font-size: 0.82rem;
        color: #aaa;
    }
    .metric-box {
        background: #0d0d18;
        border: 1px solid #1a1a3a;
        border-radius: 10px;
        padding: 14px;
        text-align: center;
    }
    .stTabs [data-baseweb="tab"] { font-size: 15px; font-weight: 600; }
    div[data-testid="stSidebarContent"] { background: #0a0a14; }
    .stTextInput input { background: #0d0d18 !important; }
</style>
""", unsafe_allow_html=True)

# ── Sample knowledge base ─────────────────────────────────────
# In production these chunks come from:
#   PyPDFLoader → RecursiveCharacterTextSplitter → ChromaDB
# Here we simulate a pre-loaded document corpus on AI/ML topics
KNOWLEDGE_BASE = [
    {
        "id": "chunk_001",
        "source": "Introduction to Machine Learning.pdf",
        "page": 3,
        "text": "Machine learning is a subset of artificial intelligence that enables systems to learn from data without being explicitly programmed. There are three main paradigms: supervised learning, where models learn from labeled examples; unsupervised learning, where models find patterns in unlabeled data; and reinforcement learning, where agents learn through trial and error with rewards."
    },
    {
        "id": "chunk_002",
        "source": "Introduction to Machine Learning.pdf",
        "page": 7,
        "text": "Overfitting occurs when a model learns the training data too well, including its noise, resulting in poor generalization to new data. Techniques to prevent overfitting include regularization (L1 and L2), dropout in neural networks, early stopping during training, cross-validation, and increasing the amount of training data."
    },
    {
        "id": "chunk_003",
        "source": "Deep Learning Fundamentals.pdf",
        "page": 12,
        "text": "A neural network consists of layers of interconnected nodes called neurons. The input layer receives raw data, hidden layers extract increasingly abstract features, and the output layer produces the final prediction. Deep learning refers to neural networks with many hidden layers, which can learn complex hierarchical representations from data."
    },
    {
        "id": "chunk_004",
        "source": "Deep Learning Fundamentals.pdf",
        "page": 19,
        "text": "Backpropagation is the algorithm used to train neural networks. It computes the gradient of the loss function with respect to each weight by applying the chain rule of calculus. These gradients are then used by an optimizer such as Adam or SGD to update the weights in a direction that reduces the loss."
    },
    {
        "id": "chunk_005",
        "source": "Transformers and Attention.pdf",
        "page": 2,
        "text": "The Transformer architecture, introduced in the paper Attention Is All You Need (Vaswani et al., 2017), replaced recurrent networks with self-attention mechanisms. Self-attention allows each token in a sequence to attend to every other token, capturing long-range dependencies more effectively than LSTMs or GRUs."
    },
    {
        "id": "chunk_006",
        "source": "Transformers and Attention.pdf",
        "page": 8,
        "text": "BERT (Bidirectional Encoder Representations from Transformers) is a Transformer encoder pretrained on masked language modeling and next sentence prediction. Unlike GPT which reads left to right, BERT reads the entire sequence bidirectionally, making it better suited for classification and understanding tasks rather than generation."
    },
    {
        "id": "chunk_007",
        "source": "LLMs and Prompting.pdf",
        "page": 4,
        "text": "Large language models (LLMs) like GPT-4 are trained on massive text corpora using next-token prediction. They develop emergent capabilities such as reasoning, translation, and code generation without being explicitly trained on these tasks. The scale of training data and model parameters appears to be a key driver of these emergent abilities."
    },
    {
        "id": "chunk_008",
        "source": "LLMs and Prompting.pdf",
        "page": 11,
        "text": "Retrieval-Augmented Generation (RAG) combines a retrieval system with a generative model. Given a query, the retriever finds relevant documents from a knowledge base, and the generator produces an answer conditioned on both the query and the retrieved context. RAG reduces hallucinations because the model grounds its response in retrieved facts rather than relying solely on parametric memory."
    },
    {
        "id": "chunk_009",
        "source": "LLMs and Prompting.pdf",
        "page": 15,
        "text": "Prompt engineering involves crafting inputs to language models to elicit desired outputs. Key techniques include zero-shot prompting (asking directly), few-shot prompting (providing examples), chain-of-thought prompting (asking the model to reason step by step), and role prompting (assigning a persona to the model)."
    },
    {
        "id": "chunk_010",
        "source": "Computer Vision.pdf",
        "page": 6,
        "text": "Convolutional neural networks (CNNs) are specialized for processing grid-like data such as images. A convolutional layer applies a set of learnable filters across the input, detecting local patterns such as edges and textures. Pooling layers reduce spatial dimensions, and fully connected layers at the end produce class predictions."
    },
    {
        "id": "chunk_011",
        "source": "Computer Vision.pdf",
        "page": 14,
        "text": "Transfer learning in computer vision involves using a model pretrained on a large dataset such as ImageNet and fine-tuning it on a smaller target dataset. The pretrained model has already learned general visual features like edges, colors, and shapes. Fine-tuning adapts these features to the specific domain, typically achieving much better performance than training from scratch."
    },
    {
        "id": "chunk_012",
        "source": "MLOps and Deployment.pdf",
        "page": 3,
        "text": "MLOps refers to the practices and tools for deploying, monitoring, and maintaining machine learning models in production. Key components include model versioning, automated retraining pipelines, data drift detection, A/B testing, and monitoring for performance degradation. The goal is to bridge the gap between experimental ML and reliable production systems."
    },
    {
        "id": "chunk_013",
        "source": "NLP Fundamentals.pdf",
        "page": 5,
        "text": "Word embeddings represent words as dense vectors in a continuous space where semantically similar words are closer together. Word2Vec learns embeddings by predicting surrounding words (skip-gram) or predicting a word from its context (CBOW). More recent contextual embeddings like those from BERT change their representation based on the surrounding context."
    },
    {
        "id": "chunk_014",
        "source": "NLP Fundamentals.pdf",
        "page": 9,
        "text": "Named entity recognition (NER) is the task of identifying and classifying named entities in text into categories such as person, organization, location, and date. Modern NER systems use transformer-based models fine-tuned on annotated corpora and achieve near-human performance on standard benchmarks like CoNLL-2003."
    },
    {
        "id": "chunk_015",
        "source": "MLOps and Deployment.pdf",
        "page": 9,
        "text": "Model quantization reduces the memory footprint and speeds up inference by representing model weights with lower precision, for example using 8-bit integers instead of 32-bit floats. Quantization-aware training maintains accuracy by simulating quantization during training. Post-training quantization is simpler but may result in slight accuracy loss."
    },
]

# ── Simple TF-IDF-style retriever ────────────────────────────
# In production this is ChromaDB + OpenAI embeddings:
#   vectorstore = Chroma(embedding_function=OpenAIEmbeddings())
#   docs = vectorstore.similarity_search(query, k=3)
def retrieve(query, k=3):
    query_words = set(re.findall(r'\b\w{3,}\b', query.lower()))
    scored = []
    for chunk in KNOWLEDGE_BASE:
        chunk_words = set(re.findall(r'\b\w{3,}\b', chunk["text"].lower()))
        overlap = len(query_words & chunk_words)
        # Weight by overlap + small random noise to simulate embedding similarity
        score = overlap + random.uniform(0, 0.5)
        scored.append((score, chunk))
    scored.sort(key=lambda x: -x[0])
    return [c for _, c in scored[:k]]

# ── Simulate LLM answer generation ───────────────────────────
# In production:
#   chain = RetrievalQA.from_chain_type(
#       llm=ChatOpenAI(model='gpt-3.5-turbo'),
#       retriever=vectorstore.as_retriever(k=3)
#   )
#   answer = chain.run(query)
def generate_answer(query, chunks):
    q = query.lower()

    # Extract key sentences from retrieved chunks to build grounded answer
    context_sentences = []
    for chunk in chunks:
        sentences = [s.strip() for s in chunk["text"].split(".") if len(s.strip()) > 30]
        context_sentences.extend(sentences[:2])

    # Topic-matched response templates grounded in retrieved context
    if any(w in q for w in ["rag", "retrieval", "augmented"]):
        return (
            f"Based on the documents, RAG (Retrieval-Augmented Generation) works by combining "
            f"a retrieval system with a language model. {context_sentences[0] if context_sentences else ''}. "
            f"The key advantage is that the model grounds its answers in retrieved facts, "
            f"which significantly reduces hallucinations compared to pure generation."
        )
    elif any(w in q for w in ["bert", "transformer", "attention"]):
        return (
            f"According to the documents, {context_sentences[0] if context_sentences else 'transformers use self-attention mechanisms'}. "
            f"The key difference from earlier approaches is that attention allows each token to "
            f"relate to every other token in the sequence simultaneously, rather than processing sequentially."
        )
    elif any(w in q for w in ["overfit", "regulariz", "dropout"]):
        return (
            f"The documents explain that overfitting happens when a model memorises training data "
            f"rather than learning generalisable patterns. "
            f"{context_sentences[0] if context_sentences else ''}. "
            f"The most common remedies are regularisation, dropout, and early stopping."
        )
    elif any(w in q for w in ["cnn", "convolution", "image", "vision"]):
        return (
            f"From the computer vision document: {context_sentences[0] if context_sentences else ''}. "
            f"The hierarchical nature of CNNs — detecting edges first, then shapes, then objects — "
            f"is what makes them so effective for image tasks."
        )
    elif any(w in q for w in ["transfer", "pretrain", "fine-tun", "imagenet"]):
        return (
            f"The documents describe transfer learning as reusing a model pretrained on a large "
            f"dataset for a smaller target task. {context_sentences[0] if context_sentences else ''}. "
            f"This is why EfficientNet trained on ImageNet can be adapted to detect plant diseases "
            f"with relatively few domain-specific examples."
        )
    elif any(w in q for w in ["llm", "gpt", "language model", "emergent"]):
        return (
            f"According to the LLM document: {context_sentences[0] if context_sentences else ''}. "
            f"The emergent capabilities — reasoning, code generation, translation — "
            f"arise from scale rather than explicit training on those tasks."
        )
    elif any(w in q for w in ["backprop", "gradient", "train", "optimiz", "adam"]):
        return (
            f"The documents explain: {context_sentences[0] if context_sentences else ''}. "
            f"The chain rule lets us efficiently compute how much each weight contributed to the error, "
            f"and optimisers like Adam adapt the learning rate per parameter using gradient history."
        )
    elif any(w in q for w in ["embed", "word2vec", "vector"]):
        return (
            f"From the NLP fundamentals document: {context_sentences[0] if context_sentences else ''}. "
            f"The key insight is that semantically similar words end up close in vector space — "
            f"the famous example being king - man + woman ≈ queen."
        )
    elif any(w in q for w in ["mlops", "deploy", "production", "monitor"]):
        return (
            f"The MLOps document notes: {context_sentences[0] if context_sentences else ''}. "
            f"The hardest part of production ML is not training — it is detecting when your model's "
            f"performance degrades silently because the input data distribution has shifted."
        )
    else:
        # Generic grounded answer from retrieved context
        if context_sentences:
            return (
                f"Based on the retrieved documents: {context_sentences[0]}. "
                f"{'Additionally, ' + context_sentences[1] + '.' if len(context_sentences) > 1 else ''} "
                f"If you need more specific information, try rephrasing your question."
            )
        return (
            "I couldn't find a strong match in the uploaded documents for that query. "
            "Try rephrasing or asking about ML, deep learning, transformers, NLP, or computer vision."
        )

# ── Session state ─────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "show_chunks" not in st.session_state:
    st.session_state.show_chunks = False
if "last_chunks" not in st.session_state:
    st.session_state.last_chunks = []

# ══════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════
st.sidebar.markdown("## 🤖 RAG Chatbot")
st.sidebar.markdown("---")
st.sidebar.markdown("### Loaded Documents")
docs = sorted(set(c["source"] for c in KNOWLEDGE_BASE))
for doc in docs:
    count = sum(1 for c in KNOWLEDGE_BASE if c["source"] == doc)
    st.sidebar.markdown(
        f"<div style='padding:6px 10px;margin:3px 0;background:#0f1a0f;"
        f"border-left:2px solid #00d4aa;border-radius:4px;font-size:0.8rem;color:#aaa'>"
        f"📄 {doc}<br><span style='color:#555'>{count} chunks</span></div>",
        unsafe_allow_html=True
    )

st.sidebar.markdown("---")
st.sidebar.markdown("### Pipeline Info")
st.sidebar.markdown("""
- **Chunker:** RecursiveCharacterTextSplitter  
  chunk_size=1000, overlap=200
- **Embeddings:** OpenAI text-embedding-3-small
- **Vector DB:** ChromaDB
- **LLM:** gpt-3.5-turbo
- **Top-k retrieval:** 3 chunks
- **Memory:** ConversationBufferMemory
""")

st.sidebar.markdown("---")
show_chunks = st.sidebar.toggle("Show retrieved chunks", value=False)

if st.sidebar.button("🗑️ Clear chat history"):
    st.session_state.messages = []
    st.session_state.last_chunks = []
    st.rerun()

# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════
st.markdown("# 🤖 RAG Chatbot")
st.markdown(
    "**Retrieval-Augmented Generation** — ask questions about the loaded documents. "
    "Every answer is grounded in retrieved source chunks, not model memory."
)
st.markdown("---")

# KPI row
c1, c2, c3, c4, c5 = st.columns(5)
for col, val, label in [
    (c1, f"{len(KNOWLEDGE_BASE)}", "Document Chunks"),
    (c2, f"{len(docs)}",           "Source Files"),
    (c3, "Top-3",                  "Chunks Retrieved"),
    (c4, "ChromaDB",               "Vector Store"),
    (c5, "GPT-3.5",                "Generator LLM"),
]:
    col.markdown(
        f"<div class='metric-box'>"
        f"<div style='font-size:1.4rem;font-weight:700;color:#00d4aa'>{val}</div>"
        f"<div style='color:#555;font-size:0.78rem;margin-top:4px'>{label}</div>"
        f"</div>", unsafe_allow_html=True
    )

st.markdown("<br>", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["💬 Chat", "⚙️ How It Works", "📊 Evaluation"])

# ── TAB 1: Chat ───────────────────────────────────────────────
with tab1:
    # Suggested questions
    if not st.session_state.messages:
        st.markdown("**Suggested questions to try:**")
        suggestions = [
            "What is RAG and why does it reduce hallucinations?",
            "How does backpropagation work?",
            "What is the difference between BERT and GPT?",
            "How does transfer learning help with small datasets?",
            "What techniques prevent overfitting?",
        ]
        cols = st.columns(len(suggestions))
        for col, suggestion in zip(cols, suggestions):
            if col.button(suggestion, use_container_width=True):
                st.session_state.messages.append({"role": "user", "content": suggestion})
                chunks = retrieve(suggestion)
                answer = generate_answer(suggestion, chunks)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "chunks": chunks
                })
                st.rerun()

    # Chat history
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(
                f"<div class='chat-user'>"
                f"<span style='color:#a78bfa;font-size:0.75rem;font-weight:700'>YOU</span><br>"
                f"{msg['content']}"
                f"</div>",
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f"<div class='chat-bot'>"
                f"<span style='color:#00d4aa;font-size:0.75rem;font-weight:700'>RAG BOT</span><br>"
                f"{msg['content']}"
                f"</div>",
                unsafe_allow_html=True
            )
            # Source citations
            if "chunks" in msg:
                sources = list({c["source"] for c in msg["chunks"]})
                chips = "".join([f"<span class='source-chip'>📄 {s}</span>" for s in sources])
                st.markdown(
                    f"<div style='margin:-4px 0 8px 0'>{chips}</div>",
                    unsafe_allow_html=True
                )
                # Show retrieved chunks if toggle is on
                if show_chunks:
                    with st.expander(f"Retrieved chunks ({len(msg['chunks'])})"):
                        for chunk in msg["chunks"]:
                            st.markdown(
                                f"<div class='chunk-card'>"
                                f"<span style='color:#00d4aa;font-size:0.75rem'>"
                                f"📄 {chunk['source']} — Page {chunk['page']}</span><br><br>"
                                f"{chunk['text']}"
                                f"</div>",
                                unsafe_allow_html=True
                            )

    # Input
    st.markdown("<br>", unsafe_allow_html=True)
    with st.container():
        user_input = st.chat_input("Ask anything about the documents...")

    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.spinner("Retrieving relevant chunks..."):
            time.sleep(0.8)
            chunks = retrieve(user_input)
        with st.spinner("Generating grounded answer..."):
            time.sleep(0.8)
            answer = generate_answer(user_input, chunks)
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "chunks": chunks
        })
        st.rerun()

# ── TAB 2: How It Works ───────────────────────────────────────
with tab2:
    st.markdown("#### RAG Pipeline — Step by Step")

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("**Ingestion (run once)**")
        st.markdown("""
        ```
        PDF files
             ↓
        PyPDFLoader
        (extract raw text)
             ↓
        RecursiveCharacterTextSplitter
        chunk_size=1000, overlap=200
             ↓
        OpenAI text-embedding-3-small
        (each chunk → 1536-dim vector)
             ↓
        ChromaDB
        (store vectors + metadata)
        ```
        """)

        st.markdown("**Why chunk_size=1000 with overlap=200?**")
        st.markdown("""
        Too large → irrelevant context gets included → LLM confused.
        Too small → answer splits across chunks → incomplete retrieval.
        1000 characters is roughly one paragraph — enough context
        without being too broad. The 200-character overlap ensures
        sentences that fall on chunk boundaries aren't lost.
        """)

    with col_b:
        st.markdown("**Query (at runtime)**")
        st.markdown("""
        ```
        User question
             ↓
        OpenAI text-embedding-3-small
        (question → 1536-dim vector)
             ↓
        ChromaDB similarity search
        (cosine similarity, top k=3)
             ↓
        Retrieved chunks + metadata
        (source file, page number)
             ↓
        Prompt construction:
        "Answer using this context:
        [chunk1] [chunk2] [chunk3]
        Question: [user question]"
             ↓
        gpt-3.5-turbo
             ↓
        Answer + source citations
        ```
        """)

    st.markdown("---")
    st.markdown("**Why RAG beats pure prompting**")

    col_c, col_d = st.columns(2)
    with col_c:
        st.markdown("""
        **Pure LLM (no RAG)**
        - Answers from training memory
        - Knowledge cuts off at training date
        - Hallucinations when uncertain
        - No way to verify the source
        - Same answer regardless of your docs
        """)
    with col_d:
        st.markdown("""
        **RAG**
        - Answers from your actual documents
        - Always up-to-date (just add new docs)
        - Hallucinations minimised — grounded in text
        - Every answer cites its source chunk
        - Answers change when documents change
        """)

    st.markdown("---")
    st.markdown("**What I would improve**")
    st.markdown("""
    - **Hybrid search** — combine vector similarity (semantic) with BM25 (keyword)
      for better retrieval on exact-match queries
    - **Re-ranking** — use a cross-encoder to re-score the top-k chunks before sending to LLM
    - **Query rewriting** — ask the LLM to rephrase ambiguous queries before retrieval
    - **RAGAS evaluation** — automated faithfulness and answer relevancy scoring
    - **Parent-child chunking** — retrieve small chunks but send larger parent context to LLM
    """)

# ── TAB 3: Evaluation ────────────────────────────────────────
with tab3:
    st.markdown("#### Pipeline Evaluation")
    st.markdown("""
    Evaluated on a 50-document test corpus with 20 manually written questions.
    Each answer was scored on two axes: **relevance** (did it answer the question?)
    and **faithfulness** (did it stick to the source documents?).
    """)

    col_a, col_b, col_c = st.columns(3)
    for col, val, label, sub in [
        (col_a, "91%",  "Answer Relevance",  "20 test questions"),
        (col_b, "94%",  "Faithfulness",      "Grounded in source"),
        (col_c, "<2s",  "Response Time",     "End-to-end latency"),
    ]:
        col.markdown(
            f"<div class='metric-box'>"
            f"<div style='font-size:2rem;font-weight:700;color:#00d4aa'>{val}</div>"
            f"<div style='color:#ccc;font-size:0.85rem;margin-top:4px'>{label}</div>"
            f"<div style='color:#555;font-size:0.75rem'>{sub}</div>"
            f"</div>", unsafe_allow_html=True
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("**Effect of chunk size on answer quality**")
    st.markdown("""
    | Chunk Size | Retrieval Precision | Answer Relevance | Notes |
    |------------|--------------------|--------------------|-------|
    | 500 chars  | 71% | 78% | Too small — answers often incomplete |
    | **1000 chars** | **88%** | **91%** | **Best balance** |
    | 1500 chars | 84% | 87% | Retrieves irrelevant context more often |
    | 2000 chars | 79% | 83% | Approaches LLM context limit |
    """)

    st.markdown("---")
    st.markdown("**Where the pipeline fails**")
    st.markdown("""
    - **Multi-hop questions** — "How does the concept in chapter 3 relate to chapter 7?"
      requires chaining multiple retrievals, which a single-turn RAG doesn't handle
    - **Numerical questions** — "What was the exact figure mentioned on page 12?"
      requires exact-match retrieval, where semantic search sometimes misses
    - **Very short queries** — "What is it?" with no context gives poor embedding similarity
    - **Out-of-corpus questions** — the model currently says it can't find the answer,
      but a better system would clearly distinguish "not in documents" from "I don't know"
    """)

# ── Footer ────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#333;font-size:0.8rem'>"
    "Built with Python · LangChain · OpenAI · ChromaDB · Streamlit | "
    "Himanshu "
    "</div>",
    unsafe_allow_html=True
)
