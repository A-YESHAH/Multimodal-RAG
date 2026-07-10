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

from transformers import (
    CLIPModel,
    CLIPProcessor,
)

from unstructured.partition.pdf import partition_pdf
from unstructured.chunking.title import chunk_by_title

PDF_PATH = "data/peerj-cs-1552.pdf"

IMAGE_DIR = "extracted_images"

TEXT_DB = "db/text_chroma"

IMAGE_DB = "db/image_chroma"

TEXT_MODEL = "BAAI/bge-m3"

CLIP_MODEL = "openai/clip-vit-base-patch32"

MAX_CHARACTERS = 2000
NEW_AFTER = 1500
COMBINE = 500


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)


if os.path.exists(TEXT_DB):
    logging.info(f"Removing existing text DB at {TEXT_DB} to avoid embedding dimension mismatch...")
    shutil.rmtree(TEXT_DB)


Path(IMAGE_DIR).mkdir(parents=True, exist_ok=True)
Path(TEXT_DB).mkdir(parents=True, exist_ok=True)
Path(IMAGE_DB).mkdir(parents=True, exist_ok=True)


logging.info("Loading BGE model...")

embedding_model = HuggingFaceEmbeddings(
    model_name=TEXT_MODEL,
    encode_kwargs={"normalize_embeddings": True},
)

logging.info("Loading CLIP model...")

clip_model = CLIPModel.from_pretrained(CLIP_MODEL)

clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL)


logging.info("Parsing PDF...")

elements = partition_pdf(
    filename=PDF_PATH,

    strategy="hi_res",

    infer_table_structure=True,

    extract_image_block_types=["Image"],

    extract_image_block_to_payload=False,

    extract_image_block_output_dir=IMAGE_DIR,
)

logging.info(f"Total elements extracted: {len(elements)}")

BOILERPLATE_PATTERNS = [
    r"Submitted \d{1,2} \w+ \d{4}",
    r"Accepted \d{1,2} \w+ \d{4}",
    r"Published \d{1,2} \w+ \d{4}",
    r"Corresponding author",
    r"Academic editor",
    r"^DOI 10\.\d{4,9}/",
    r"Distributed under Creative Commons",
    r"^Copyright \d{4}",
]


def is_boilerplate(text):
    return any(re.search(p, text, re.IGNORECASE) for p in BOILERPLATE_PATTERNS)


SECTION_END_TITLES = (
    "references",
    "bibliography",
    "additional information and declarations",
)

references_start = None

for i, e in enumerate(elements):
    if e.category == "Title" and e.text.strip().lower() in SECTION_END_TITLES:
        references_start = i
        break

if references_start is not None:
    logging.info(
        f"Found end-of-content section ('{elements[references_start].text.strip()}') "
        f"at element {references_start} "
        f"(page {getattr(elements[references_start].metadata, 'page_number', '?')}); "
        f"dropping it and everything after."
    )
    elements_for_chunking = elements[:references_start]
else:
    logging.info("No end-of-content section title found; skipping section cut.")
    elements_for_chunking = elements

before_count = len(elements_for_chunking)
elements_for_chunking = [
    e for e in elements_for_chunking if not is_boilerplate(e.text)
]
logging.info(
    f"Dropped {before_count - len(elements_for_chunking)} boilerplate elements "
    f"({before_count} -> {len(elements_for_chunking)})"
)

logging.info("Chunking document...")

chunks = chunk_by_title(
    elements_for_chunking,

    max_characters=MAX_CHARACTERS,

    new_after_n_chars=NEW_AFTER,

    combine_text_under_n_chars=COMBINE,
)

logging.info(f"Created {len(chunks)} chunks")


text_elements = [
    e
    for e in elements
    if e.category not in ["Image", "Table"]
]

table_elements = [
    e
    for e in elements
    if e.category == "Table"
]

image_elements = [
    e
    for e in elements
    if e.category == "Image"
]

logging.info(f"Text elements : {len(text_elements)}")
logging.info(f"Table elements: {len(table_elements)}")
logging.info(f"Image elements: {len(image_elements)}")


logging.info("Creating text documents...")

documents = []

for chunk in chunks:

    page = getattr(chunk.metadata, "page_number", -1)

    element_types = []

    if hasattr(chunk.metadata, "orig_elements"):

        element_types = list(
            set(
                type(e).__name__
                for e in chunk.metadata.orig_elements
            )
        )

    content = f"""
Page: {page}

{chunk.text}
""".strip()

    documents.append(
        Document(
            page_content=content,
            metadata={
                "page": page,
                "type": "text",
                "element_types": element_types,
            },
        )
    )

logging.info(f"Created {len(documents)} text documents")


logging.info("Creating table documents...")

table_documents = []

for table in table_elements:

    page = getattr(table.metadata, "page_number", -1)

    table_text = table.text

    table_html = getattr(
        table.metadata,
        "text_as_html",
        ""
    )

    content = f"""
Table

Page: {page}

{table_text}
""".strip()

    table_documents.append(
        Document(
            page_content=content,
            metadata={
                "page": page,
                "type": "table",
                "html": table_html,
            },
        )
    )

logging.info(f"Created {len(table_documents)} table documents")

logging.info("Collecting image metadata...")

image_metadata = []

supported_extensions = (
    ".png",
    ".jpg",
    ".jpeg",
)

image_files = sorted(
    [
        f
        for f in os.listdir(IMAGE_DIR)
        if f.lower().endswith(supported_extensions)
    ]
)

for index, image_file in enumerate(image_files):

    image_path = os.path.join(
        IMAGE_DIR,
        image_file,
    )

    page = -1


    if index < len(image_elements):

        page = getattr(
            image_elements[index].metadata,
            "page_number",
            -1,
        )

    image_metadata.append(
        {
            "id": f"image_{index}",

            "filename": image_file,

            "image_path": image_path,

            "page": page,
        }
    )

logging.info(f"Collected metadata for {len(image_metadata)} images")

all_documents = documents + table_documents

logging.info(
    f"Total documents for text database: {len(all_documents)}"
)

logging.info("Creating text vector database...")

text_db = Chroma.from_documents(
    documents=all_documents,
    embedding=embedding_model,
    persist_directory=TEXT_DB,
    collection_metadata={"hnsw:space": "cosine"},
)

logging.info("Text database created successfully.")

logging.info("Creating image vector database...")

client = chromadb.PersistentClient(
    path=IMAGE_DB
)

# Delete previous collection if it exists
try:
    client.delete_collection("images")
except Exception:
    pass

collection = client.get_or_create_collection(
    name="images"
)

logging.info("Embedding images with CLIP...")

for image in image_metadata:

    image_path = image["image_path"]

    try:

        img = Image.open(image_path).convert("RGB")

        inputs = clip_processor(
            images=img,
            return_tensors="pt"
        )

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
                    "page": image["page"]
                }

            ],

            documents=[

                f"""
Image

Filename: {image['filename']}

Page: {image['page']}
"""

            ]

        )

    except Exception as e:

        logging.warning(
            f"Could not process {image_path}: {e}"
        )

logging.info("Image database created.")

print("\n")

print("=" * 70)

print("DATABASE SUMMARY")

print("=" * 70)

print(f"Chunks      : {len(documents)}")

print(f"Tables      : {len(table_documents)}")

print(f"Images      : {len(image_metadata)}")

print(f"Total Docs  : {len(all_documents)}")

print("=" * 70)

print("Done!")

print("=" * 70)