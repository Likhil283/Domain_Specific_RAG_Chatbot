
import streamlit as st
import os
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
import faiss
import numpy as np
from google import genai

# --------------------------------------------------
# PAGE SETTINGS
# --------------------------------------------------

st.set_page_config(
    page_title="Domain-Specific RAG Chatbot",
    page_icon="🤖"
)

st.title("🤖 Domain-Specific RAG Chatbot")
st.write("Ask questions from your uploaded PDF documents.")

# --------------------------------------------------
# GEMINI
# --------------------------------------------------

api_key = os.environ.get("GEMINI_API_KEY")

if not api_key:
    st.error("Gemini API key is not configured.")
    st.stop()

client = genai.Client(api_key=api_key)

# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "chunks" not in st.session_state:
    st.session_state["chunks"] = None

if "index" not in st.session_state:
    st.session_state["index"] = None

if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

# --------------------------------------------------
# EMBEDDING MODEL
# --------------------------------------------------

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

embedding_model = load_embedding_model()

# --------------------------------------------------
# PDF UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload a PDF",
    type=["pdf"]
)

if uploaded_file is not None:

    st.success(f"Uploaded: {uploaded_file.name}")

    if st.button("Process Document"):

        pdf_path = "/content/uploaded_document.pdf"

        with open(pdf_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        # -------------------------------
        # Extract PDF text
        # -------------------------------

        reader = PdfReader(pdf_path)

        documents = []

        for page_number, page in enumerate(
            reader.pages, start=1
        ):

            text = page.extract_text()

            if text and text.strip():

                documents.append({
                    "text": text,
                    "page": page_number,
                    "source": uploaded_file.name
                })

        # -------------------------------
        # Split into chunks
        # -------------------------------

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=100
        )

        chunks = []

        for doc in documents:

            split_texts = splitter.split_text(
                doc["text"]
            )

            for text in split_texts:

                chunks.append({
                    "text": text,
                    "page": doc["page"],
                    "source": doc["source"]
                })

        # -------------------------------
        # Create embeddings
        # -------------------------------

        chunk_texts = [
            chunk["text"] for chunk in chunks
        ]

        embeddings = embedding_model.encode(
            chunk_texts
        ).astype("float32")

        # -------------------------------
        # Create FAISS index
        # -------------------------------

        dimension = embeddings.shape[1]

        index = faiss.IndexFlatL2(
            dimension
        )

        index.add(embeddings)

        # Save to session
        st.session_state["chunks"] = chunks
        st.session_state["index"] = index

        # Clear previous chat
        st.session_state["chat_history"] = []

        st.success(
            f"Document processed successfully! "
            f"{len(chunks)} chunks created."
        )

# --------------------------------------------------
# CHAT HISTORY
# --------------------------------------------------

if st.session_state["chat_history"]:

    st.subheader("Chat History")

    for chat in st.session_state["chat_history"]:

        with st.chat_message("user"):
            st.write(chat["question"])

        with st.chat_message("assistant"):
            st.write(chat["answer"])

            if chat["sources"]:

                st.caption("Sources:")

                for source in chat["sources"]:
                    st.caption(
                        f"📄 {source[0]} — Page {source[1]}"
                    )

# --------------------------------------------------
# CLEAR CHAT BUTTON
# --------------------------------------------------

if st.session_state["chat_history"]:

    if st.button("🗑️ Clear Chat"):

        st.session_state["chat_history"] = []

        st.rerun()

# --------------------------------------------------
# ASK QUESTION
# --------------------------------------------------

if st.session_state["index"] is not None:

    st.subheader("Ask a question")

    question = st.chat_input(
        "Type your question here..."
    )

    if question:

        # -------------------------------
        # Question embedding
        # -------------------------------

        question_embedding = embedding_model.encode(
            [question]
        ).astype("float32")

        # -------------------------------
        # FAISS search
        # -------------------------------

        k = min(
            3,
            len(st.session_state["chunks"])
        )

        distances, indices = st.session_state[
            "index"
        ].search(
            question_embedding,
            k
        )

        # -------------------------------
        # Retrieve chunks
        # -------------------------------

        retrieved_chunks = [
            st.session_state["chunks"][idx]
            for idx in indices[0]
        ]

        # -------------------------------
        # Create context
        # -------------------------------

        context = "\n\n".join(
            [
                f"Source: {chunk['source']}\n"
                f"Page: {chunk['page']}\n"
                f"Text: {chunk['text']}"
                for chunk in retrieved_chunks
            ]
        )

        # -------------------------------
        # RAG prompt
        # -------------------------------

        prompt = f"""
You are a document question-answering assistant.

Answer ONLY using the information in the context below.

Do not use outside knowledge.
Do not invent facts.

If the answer is not available in the context, say:

"I could not find this information in the uploaded documents."

Question:
{question}

Context:
{context}
"""

        # -------------------------------
        # Gemini
        # -------------------------------

        response = client.models.generate_content(
            model="gemini-3.5-flash",
            contents=prompt
        )

        answer = response.text

        # -------------------------------
        # Collect sources
        # -------------------------------

        sources = []

        for chunk in retrieved_chunks:

            source_info = (
                chunk["source"],
                chunk["page"]
            )

            if source_info not in sources:
                sources.append(source_info)

        # -------------------------------
        # Save chat
        # -------------------------------

        st.session_state["chat_history"].append(
            {
                "question": question,
                "answer": answer,
                "sources": sources
            }
        )

        st.rerun()
