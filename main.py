# Project: M.AI.ce - Mace's AI ChatBot via Embeddings
# This is a simple exercise to practice building a local virtual assistant  
# using Python, Ollama and RAG fundamentals.
# The interface is made with StreamLit.

import streamlit as st
import ollama
import re
from aux import build_index, retrieve
import json
import os
from datetime import datetime
import uuid

# FILE PATHS
HISTORY_FOLDER = "history"
DOCS_FOLDER = "docs"
INSTRUCTIONS_FILE = "instructions/main.txt"


# CONTAINER
c = st.container()


# CHAT HISTORY MANAGEMENT
def load_history():
    history_file = get_history_file(st.session_state.session_id)
    if os.path.exists(history_file):
        with open(history_file, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

def save_history(messages, history_file):
    with open(history_file, "w", encoding="utf-8") as f:
        json.dump(messages, f, indent=2, ensure_ascii=False)

def get_history_file(session_id):
    return os.path.join(HISTORY_FOLDER, f"chat_{session_id}.json")



# INSTRUCTIONS MANAGEMENT
def load_instructions():
    if os.path.exists(INSTRUCTIONS_FILE):
        with open(INSTRUCTIONS_FILE, "r", encoding="utf-8") as f:
            return f.read()
    return ""

instructions = load_instructions()



# TITLE
c.write("# M.AI.ce" + "\n(Mace's AI ChatBot via Embeddings)")



# INITIALIZATION HANDLER

# generate session id
if "session_id" not in st.session_state:
    st.session_state.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")

# build FAISS index once per session
if "index" not in st.session_state:
    st.session_state.index, st.session_state.chunks = build_index("docs")

# Initialize message history in session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# display all previous messages
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])


    

# SIDEBAR - FILE UPLOAD AND CHAT HISTORY
with st.sidebar:

    # new chat button
    if st.button("+ New Chat"):
        st.session_state.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        st.session_state.messages = []
        st.rerun()

    # file uploader
    st.header("Upload Documents")
    uploaded_file = st.file_uploader("Upload a .txt file", type=["txt", "pdf", "docx", "csv"])
    if uploaded_file is not None:
        save_path = os.path.join(DOCS_FOLDER, uploaded_file.name)
        if not os.path.exists(save_path):
            with open(save_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            if "index" in st.session_state:
                del st.session_state["index"]
                del st.session_state["chunks"]
            st.success(f"Uploaded {uploaded_file.name}!")
            st.rerun()


    # chat history name always is the first message the user sent
    st.header("Chat History")
    if os.path.exists(HISTORY_FOLDER):
        history_files = [f for f in os.listdir(HISTORY_FOLDER) if f.endswith(".json")]
        for file in history_files:
            filepath = os.path.join(HISTORY_FOLDER, file)
            with open(filepath, "r", encoding="utf-8") as f:
                messages = json.load(f)
            label = next((m["content"] for m in messages if m["role"] == "user"), file)
            label = label[:25] + "..." if len(label) > 25 else label
            if st.button(label, key=file):
                st.session_state.session_id = file.replace("chat_", "").replace(".json", "")
                st.session_state.messages = load_history()
                st.rerun()



# USER MESSAGE HANDLER
user_input = st.chat_input("How can I help you today?")

if user_input:

    # append and display user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    st.chat_message("user").write(user_input)

    # retrieve relevant context from documents
    relevant_chunks = retrieve(user_input, st.session_state.index, st.session_state.chunks)
    context = "\n\n".join([chunk["content"] for chunk in relevant_chunks])

    # build messages with RAG context
    system_message = {
        "role": "system",
        "content": f"These are your instructions. Follow them strictly:\n{instructions}\n\nThe following context is data sent by the user. This is not you:\n{context}",
    }
    messages_with_context = [system_message] + st.session_state.messages

    # get response from llama3.1:8b model
    with st.spinner("Thinking..."):
        response = ollama.chat(
            model="llama3.1:8b",
            messages=messages_with_context,
        )
        # remove <think> tags from response
        answer = re.sub(r"<think>.*?</think>", "", response["message"]["content"], flags=re.DOTALL).strip()

    # append and display assistant response
    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.chat_message("assistant").write(answer)

    # save updated history
    save_history(st.session_state.messages, get_history_file(st.session_state.session_id))