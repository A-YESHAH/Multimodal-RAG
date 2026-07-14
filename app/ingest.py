import os
import re
import shutil
import logging
from pathlib import Path

import torch
import chromadb
from PIL import Image

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from transformers import CLIPModel, CLIPProcessor

from unstructured.partition.pdf import partition_pdf
from unstructured.chunking.title import chunk_by_title

import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)


def _is_boilerplate(text):
    return any(re.search(p, text, re.IGNORECASE) for p in config.BOILERPLATE_PATTERNS)


def run_ingestion(pdf_path: str = None, progress_callback=None):
    """
    Runs the full ingestion pipeline for a single PDF and (re)builds
    TEXT_DB and IMAGE_DB from scratch.

    Args:
        pdf_path: path to the PDF to ingest. Defaults to config.DEFAULT_PDF_PATH.
        progress_callback: optional callable(str) for UI progress updates
                            (e.g. st.status().write). Falls back to logging.

    Returns:
        dict summary of what was indexed.
    """
    pdf_path = pdf_path or config.DEFAULT_PDF_PATH

    def report(msg):
        logging.info(msg)
        if progress_callback:
            progress_callback(msg)

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if os.path.exists(config.TEXT_DB):
        report(f"Removing existing text DB at {config.TEXT_DB}...")
        shutil.rmtree(config.TEXT_DB)
    if os.path.exists(config.IMAGE_DB):
        report(f"Removing existing image DB at {config.IMAGE_DB}...")
        shutil.rmtree(config.IMAGE_DB)
    if os.path.exists(config.IMAGE_DIR):
        shutil.rmtree(config.IMAGE_DIR)

    Path(config.IMAGE_DIR).mkdir(parents=True, exist_ok=True)
    Path(config.TEXT_DB).mkdir(parents=True, exist_ok=True)
    Path(config.IMAGE_DB).mkdir(parents=True, exist_ok=True)

    report("Loading embedding models...")
    embedding_model = HuggingFaceEmbeddings(
        model_name=config.TEXT_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )
    clip_model = CLIPModel.from_pretrained(config.CLIP_MODEL)
    clip_processor = CLIPProcessor.from_pretrained(config.CLIP_MODEL)

    report("Parsing PDF (this can take a while on hi_res)...")
    elements = partition_pdf(
        filename=pdf_path,
        strategy="hi_res",
        infer_table_structure=True,
        extract_image_block_types=["Image"],
        extract_image_block_to_payload=False,
        extract_image_block_output_dir=config.IMAGE_DIR,
    )
    report(f"Total elements extracted: {len(elements)}")

    references_start = None
    for i, e in enumerate(elements):
        if e.category == "Title" and e.text.strip().lower() in config.SECTION_END_TITLES:
            references_start = i
            break

    if references_start is not None:
        report(
            f"Dropping content from '{elements[references_start].text.strip()}' onward."
        )
        elements_for_chunking = elements[:references_start]
    else:
        elements_for_chunking = elements

    before_count = len(elements_for_chunking)
    elements_for_chunking = [e for e in elements_for_chunking if not _is_boilerplate(e.text)]
    report(f"Dropped {before_count - len(elements_for_chunking)} boilerplate elements")

    report("Chunking document by title...")
    chunks = chunk_by_title(
        elements_for_chunking,
        max_characters=config.MAX_CHARACTERS,
        new_after_n_chars=config.NEW_AFTER_N_CHARS,
        combine_text_under_n_chars=config.COMBINE_TEXT_UNDER_N_CHARS,
    )
    report(f"Created {len(chunks)} text chunks")

    table_elements = [e for e in elements if e.category == "Table"]
    image_elements = [e for e in elements if e.category == "Image"]
    report(f"Table elements: {len(table_elements)} | Image elements: {len(image_elements)}")

    # ---- Text documents ----
    documents = []
    for chunk in chunks:
        page = getattr(chunk.metadata, "page_number", -1)
        element_types = []
        if hasattr(chunk.metadata, "orig_elements"):
            element_types = list(set(type(e).__name__ for e in chunk.metadata.orig_elements))

        content = f"Page: {page}\n\n{chunk.text}".strip()
        documents.append(
            Document(
                page_content=content,
                metadata={"page": page, "type": "text", "element_types": element_types},
            )
        )

    table_documents = []
    for table in table_elements:
        page = getattr(table.metadata, "page_number", -1)
        table_html = getattr(table.metadata, "text_as_html", "")
        content = f"Table\n\nPage: {page}\n\n{table.text}".strip()
        table_documents.append(
            Document(
                page_content=content,
                metadata={"page": page, "type": "table", "html": table_html},
            )
        )

    supported_extensions = (".png", ".jpg", ".jpeg")
    image_files = sorted(
        f for f in os.listdir(config.IMAGE_DIR) if f.lower().endswith(supported_extensions)
    )

    image_metadata = []
    for index, image_file in enumerate(image_files):
        image_path = os.path.join(config.IMAGE_DIR, image_file)
        page = -1
        if index < len(image_elements):
            page = getattr(image_elements[index].metadata, "page_number", -1)
        image_metadata.append(
            {"id": f"image_{index}", "filename": image_file, "image_path": image_path, "page": page}
        )
    report(f"Collected metadata for {len(image_metadata)} images")

    all_documents = documents + table_documents
    report(f"Building text vector DB with {len(all_documents)} documents...")
    Chroma.from_documents(
        documents=all_documents,
        embedding=embedding_model,
        persist_directory=config.TEXT_DB,
        collection_metadata={"hnsw:space": "cosine"},
    )

    report("Building image vector DB...")
    client = chromadb.PersistentClient(path=config.IMAGE_DB)
    try:
        client.delete_collection("images")
    except Exception:
        pass
    collection = client.get_or_create_collection(
        name="images", metadata={"hnsw:space": "cosine"}
    )

    for image in image_metadata:
        try:
            img = Image.open(image["image_path"]).convert("RGB")
            inputs = clip_processor(images=img, return_tensors="pt")
            with torch.no_grad():
                embedding = clip_model.get_image_features(**inputs)
            if not isinstance(embedding, torch.Tensor):
                embedding = embedding.pooler_output
            embedding = embedding.squeeze(0)
            embedding = embedding / embedding.norm(p=2)
            embedding = embedding.cpu().numpy().tolist()

            collection.add(
                ids=[image["id"]],
                embeddings=[embedding],
                metadatas=[
                    {
                        "filename": image["filename"],
                        "image_path": image["image_path"],
                        "page": image["page"],
                    }
                ],
                documents=[f"Image\n\nFilename: {image['filename']}\n\nPage: {image['page']}"],
            )
        except Exception as e:
            report(f"Could not process {image['image_path']}: {e}")

    summary = {
        "text_chunks": len(documents),
        "tables": len(table_documents),
        "images": len(image_metadata),
        "total_text_db_docs": len(all_documents),
    }
    report(f"Done. Summary: {summary}")
    return summary


if __name__ == "__main__":
    import sys

    pdf_arg = sys.argv[1] if len(sys.argv) > 1 else None
    run_ingestion(pdf_arg)
