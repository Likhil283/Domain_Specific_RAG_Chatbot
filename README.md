
# Domain-Specific RAG Chatbot

## 1. Project Overview

This project implements a Domain-Specific Retrieval-Augmented Generation (RAG) Chatbot.

The chatbot allows users to upload a PDF document and ask questions about its content. The system retrieves relevant information from the uploaded document and uses the Gemini model to generate an answer.

## 2. Technologies Used

- Python
- Google Colab
- Streamlit
- LangChain
- Sentence Transformers
- FAISS
- Google Gemini API
- PyPDF

## 3. System Workflow

PDF Upload
↓
Text Extraction
↓
Text Chunking
↓
Text Embeddings
↓
FAISS Vector Search
↓
Relevant Context Retrieval
↓
Gemini LLM
↓
Answer + Source/Page

## 4. Main Features

- Upload PDF documents
- Extract text from PDF
- Split documents into chunks
- Generate embeddings
- Store embeddings using FAISS
- Retrieve relevant document sections
- Generate answers using Gemini
- Display source document and page number
- Chat history
- Clear Chat option
- Refuse to answer when information is not available in the uploaded document

## 5. How to Run

### Step 1
Install the required libraries.

### Step 2
Configure the Gemini API key.

### Step 3
Run the Streamlit application.

### Step 4
Open the Streamlit application in the browser.

### Step 5
Upload a PDF document.

### Step 6
Click "Process Document".

### Step 7
Ask questions about the uploaded document.

## 6. Example Questions

- What is Artificial Intelligence?
- What is Machine Learning?
- What is supervised learning?
- What is classification?
- What is regression?
- What is clustering?
- What is deep learning?
- What is an embedding?
- What is a Large Language Model?

## 7. Example Output

The chatbot provides an answer based on the uploaded document and displays the source document and page number.

If the requested information is not available in the uploaded document, the chatbot responds:

"I could not find this information in the uploaded documents."

## 8. Project Files

- app.py - Streamlit application
- requirements.txt - Required Python libraries
- RAG_Chatbot_Testing.xlsx - Testing results
- README.md - Project documentation
- AI_ML_Sample_Document_for_RAG.pdf - Sample document

## 9. Conclusion

The project demonstrates how Retrieval-Augmented Generation can be used to build a domain-specific question-answering chatbot that retrieves information from uploaded PDF documents and generates grounded responses using a Large Language Model.
