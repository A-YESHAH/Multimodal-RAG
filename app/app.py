import streamlit as st
from PIL import Image

from retrieval import retrieve
from llm import ask_llm

st.set_page_config(
    page_title="Multimodal RAG",
    page_icon="📄",
    layout="wide"
)

st.title("📄 Multimodal RAG")
st.write("Ask questions about your PDF.")

question = st.text_input(
    "Ask a question",
    placeholder="Example: Explain the IDS architecture"
)


if st.button("Search"):

    if question.strip() == "":
        st.warning("Please enter a question.")
        st.stop()

    with st.spinner("Retrieving documents..."):

        retrieved = retrieve(question)

    with st.spinner("Generating answer..."):

        answer = ask_llm(
            question,
            retrieved
        )


    st.header("Answer")

    st.write(answer)

    if retrieved["images"]:

        st.header("Retrieved Images")

        cols = st.columns(2)

        for i, image in enumerate(retrieved["images"]):

            try:

                img = Image.open(image["image_path"])

                with cols[i % 2]:

                    st.image(
                        img,
                        caption=f"Page {image['page']}",
                        use_container_width=True
                    )

            except Exception as e:

                st.error(e)


    if retrieved["tables"]:

        st.header("Retrieved Tables")

        for table in retrieved["tables"]:

            st.subheader(
                f"Page {table.metadata['page']}"
            )

            html = table.metadata.get(
                "html",
                None
            )

            if html:

                st.markdown(
                    html,
                    unsafe_allow_html=True
                )

            else:

                st.text(table.page_content)


    with st.expander("Retrieved Text Chunks"):

        for i, doc in enumerate(retrieved["text"], start=1):

            st.markdown(
                f"### Chunk {i}"
            )

            st.caption(
                f"Page {doc.metadata['page']}"
            )

            st.write(doc.page_content)