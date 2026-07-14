"""
Central configuration for the multimodal RAG pipeline.

Every other module (ingest.py, retrieval.py, llm.py, app.py) imports
settings from here. Nothing should redefine these values locally —
if a setting needs to change, change it in exactly one place: this file.
"""

import os

DATA_DIR = "data"
IMAGE_DIR = "extracted_images"
TEXT_DB = "db/text_chroma"
IMAGE_DB = "db/image_chroma"

DEFAULT_PDF_PATH = os.path.join(DATA_DIR, "peerj-cs-1552.pdf")

TEXT_MODEL = "BAAI/bge-m3"
CLIP_MODEL = "openai/clip-vit-base-patch32"
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
OLLAMA_MODEL = "llama3.2"

MAX_CHARACTERS = 2000
NEW_AFTER_N_CHARS = 1500
COMBINE_TEXT_UNDER_N_CHARS = 500

TOP_K = 5
DENSE_CANDIDATES = 20
BM25_CANDIDATES = 20
FUSION_CANDIDATES = 20
RRF_K = 60

IMAGE_TOP_K = 1

IMAGE_MAX_DISTANCE = 0.75

PAGE_IMAGE_TOP_N_PAGES = 1

MAX_IMAGES_DISPLAYED = 2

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

SECTION_END_TITLES = (
    "references",
    "bibliography",
    "additional information and declarations",
)
