from __future__ import annotations

import os

import requests
import streamlit as st


API_URL = os.getenv("QA_PIPELINE_API_URL", "http://localhost:8000")


st.set_page_config(page_title="RAG Q&A Demo", page_icon=":mag:", layout="wide")
st.title("Q&A Pipeline Demo")
st.caption("Ask questions about the curated AI/ML Wikipedia dataset.")

default_question = "What is retrieval-augmented generation and why is it useful?"
question = st.text_input("Question", value=default_question)

if st.button("Ask", type="primary") and question.strip():
    with st.spinner("Querying the pipeline..."):
        response = requests.post(
            f"{API_URL}/qa",
            json={"question": question},
            timeout=180,
        )
        response.raise_for_status()
        payload = response.json()

    st.subheader("Answer")
    st.write(payload["answer"])

    st.subheader("Sources")
    if payload["sources"]:
        for source in payload["sources"]:
            st.write(f"- {source}")
    else:
        st.write("No confident supporting sources were found.")

    with st.expander("Retrieved context"):
        for item in payload["context"]:
            st.markdown(f"**{item['title']}**")
            st.write(item["text"])
            st.caption(
                f"retrieval_score={item['retrieval_score']:.3f}, "
                f"rerank_score={item['rerank_score']:.3f}"
            )
