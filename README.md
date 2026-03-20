# M.AI.ce
(Mace's AI ChatBot via Embeddings)

## Introduction
This is a small personal project that aims at building a local AI virtual assistant to practice RAG (Retrieval-Augmented Generation) fundamentals.
This project was made with Python. The libraries I used were Ollama, FAISS, LangChain and Streamlit.

## Features
- Chat interface powered by the Llama 3.1:8b model running locally via Ollama
- RAG system that retrieves relevant context from uploaded documents to enhance responses
- Supports uploading .txt, .pdf, .docx and .csv files as knowledge base documents
- Session-based chat history saved as individual JSON files
- Sidebar with document upload and browsable chat history from previous sessions
- Custom assistant instructions loaded from a configuration file

## How It Works
1. Documents in the `docs/` folder are loaded, split into chunks, and embedded using the Nomic Embed Text model
2. Embeddings are stored in a FAISS index for fast similarity search
3. When the user sends a message, the most relevant chunks are retrieved and injected as context into the prompt
4. The Llama 3.1:8b model generates a response using both the conversation history and the retrieved context
5. The response is displayed in the chat interface and added to the conversation history

## How to Run
1. Install Ollama and pull the `llama3.1:8b` and `nomic-embed-text` models and make sure they are running locally
2. Install the required Python packages: `pip install -r requirements.txt`
3. Run the application: `streamlit run main.py`

## Important Notice
This project requires Ollama to be installed and running locally with the `llama3.1:8b` and `nomic-embed-text` models pulled.
The `docs/` folder should contain at least one document for the RAG system to index (`docs/ignore.txt`).