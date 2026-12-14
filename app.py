import streamlit as st
from rag_chain import load_qa_chain, ask
from PIL import Image
import os

st.set_page_config(page_title="RuleRoad - TN Traffic Rules", page_icon="🚦", layout="centered")

# Header
col1, col2 = st.columns([1, 5])
with col1:
    if os.path.exists("rule_road_logo.png"):
        st.image(Image.open("rule_road_logo.png"), width=70)
with col2:
    st.title("RuleRoad")
    st.caption("Ask anything about Tamil Nadu Traffic Rules")

# Check if vector store exists
if not os.path.exists("faiss_index"):
    st.error("Vector store not found! Please run `python ingest.py` first.")
    st.stop()

# Load chain once
@st.cache_resource
def get_chain():
    return load_qa_chain()

retriever, chain = get_chain()

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Input
if question := st.chat_input("Ask about TN traffic rules..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching TN Traffic Rules..."):
            answer, sources = ask(retriever, chain, question)
        st.markdown(answer.replace("<br>", "\n").replace("<br/>", "\n").replace("<BR>", "\n"))

        with st.expander("📄 Source Excerpts"):
            for i, doc in enumerate(sources, 1):
                st.markdown(f"**Chunk {i}:** {doc.page_content[:300]}...")

    st.session_state.messages.append({"role": "assistant", "content": answer.replace("<br>", "\n").replace("<br/>", "\n").replace("<BR>", "\n")})
