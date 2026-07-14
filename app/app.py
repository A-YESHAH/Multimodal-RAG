import os
import tempfile

import streamlit as st
from PIL import Image

import config
from ingest import run_ingestion
from retrieval import Retriever
from llm import ask_llm, sanitize_table_html, OllamaUnavailableError

st.set_page_config(page_title="Multimodal RAG", page_icon="📄", layout="wide")

st.title("📄 Multimodal RAG")
st.write("Upload a PDF, then ask questions about its text, tables, and figures.")

@st.cache_resource(show_spinner=False)
def load_retriever(_db_version: int):
    """`_db_version` is a cache-busting key: bump it after re-ingesting a
    new PDF so a fresh Retriever (pointing at the new DB) gets loaded,
    instead of Streamlit reusing the old cached one."""
    return Retriever.load()


if "db_version" not in st.session_state:
    st.session_state.db_version = 0
if "ingested_filename" not in st.session_state:
    st.session_state.ingested_filename = None

with st.sidebar:
    st.header("1. Upload a PDF")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])

    if uploaded_file is not None:
        already_ingested = st.session_state.ingested_filename == uploaded_file.name
        if not already_ingested:
            if st.button("Process this PDF", type="primary"):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.getvalue())
                    tmp_path = tmp.name

                status_box = st.status("Processing PDF...", expanded=True)
                try:
                    run_ingestion(tmp_path, progress_callback=status_box.write)
                    status_box.update(label="Done!", state="complete")
                    st.session_state.ingested_filename = uploaded_file.name
                    st.session_state.db_version += 1  # bust the retriever cache
                    load_retriever.clear()
                    st.rerun()
                except Exception as e:
                    status_box.update(label="Failed", state="error")
                    st.error(f"Could not process this PDF: {e}")
                finally:
                    os.unlink(tmp_path)
        else:
            st.success(f"✅ Using: {uploaded_file.name}")

    if st.session_state.ingested_filename:
        st.caption(f"Indexed document: **{st.session_state.ingested_filename}**")


if not st.session_state.ingested_filename:
    st.info("👈 Upload a PDF and click **Process this PDF** to get started.")
    st.stop()

retriever = load_retriever(st.session_state.db_version)

question = st.text_input(
    "Ask a question",
    placeholder="Example: Explain the IDS architecture",
)

if st.button("Search"):
    if question.strip() == "":
        st.warning("Please enter a question.")
        st.stop()

    with st.spinner("Retrieving documents..."):
        retrieved = retriever.retrieve(question)

    with st.spinner("Generating answer..."):
        try:
            answer = ask_llm(question, retrieved)
        except OllamaUnavailableError as e:
            st.error(str(e))
            st.stop()

    st.header("Answer")
    st.write(answer)

    if retrieved["images"]:
        st.header(f"Retrieved Images ({len(retrieved['images'])})")
        cols = st.columns(2)
        for i, image in enumerate(retrieved["images"]):
            try:
                img = Image.open(image["image_path"])
                with cols[i % 2]:
                    caption = f"Page {image['page']}"
                    if "distance" in image:
                        caption += f" · similarity dist {image['distance']:.3f}"
                    st.image(img, caption=caption, use_container_width=True)
            except Exception as e:
                st.error(e)

    if retrieved["tables"]:
        st.header("Retrieved Tables")
        for table in retrieved["tables"]:
            st.subheader(f"Page {table.metadata['page']}")
            html = sanitize_table_html(table.metadata.get("html"))
            if html:
                st.markdown(html, unsafe_allow_html=True)
            else:
                st.text(table.page_content)

    with st.expander("Retrieved Text Chunks"):
        for i, doc in enumerate(retrieved["text"], start=1):
            st.markdown(f"### Chunk {i}")
            st.caption(f"Page {doc.metadata['page']}")
            st.write(doc.page_content)
