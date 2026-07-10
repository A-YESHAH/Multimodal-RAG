import re
import hashlib
from collections import defaultdict

import torch
import chromadb
import numpy as np

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from transformers import (
    CLIPModel,
    CLIPProcessor,
)

from config import *

DENSE_CANDIDATES = 20      
BM25_CANDIDATES = 20      
FUSION_CANDIDATES = 20     
RRF_K = 60                

RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"

embedding_model = HuggingFaceEmbeddings(
    model_name=TEXT_MODEL,
    encode_kwargs={"normalize_embeddings": True},
)

text_db = Chroma(
    persist_directory=TEXT_DB,
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"},
)

print("Loading reranker model (this happens once at startup)...")

reranker = CrossEncoder(RERANKER_MODEL)

def _tokenize(text):
    return re.findall(r"\w+", text.lower())


def _content_key(text):
    return hashlib.md5(text.encode("utf-8")).hexdigest()


print("Building BM25 index over text DB...")

_raw = text_db._collection.get(include=["documents", "metadatas"])

_corpus_docs = {}  # content_key -> Document
_corpus_texts = []  # aligned list of texts, same order as _corpus_keys
_corpus_keys = []

for content, metadata in zip(_raw["documents"], _raw["metadatas"]):
    key = _content_key(content)
    if key in _corpus_docs:
        continue  # skip exact duplicates
    _corpus_docs[key] = Document(page_content=content, metadata=metadata)
    _corpus_texts.append(content)
    _corpus_keys.append(key)

_tokenized_corpus = [_tokenize(t) for t in _corpus_texts]
bm25_index = BM25Okapi(_tokenized_corpus)

print(f"BM25 index built over {len(_corpus_texts)} chunks.")

client = chromadb.PersistentClient(
    path=IMAGE_DB
)

image_collection = client.get_collection(
    "images"
)

clip_model = CLIPModel.from_pretrained(
    CLIP_MODEL
)

clip_processor = CLIPProcessor.from_pretrained(
    CLIP_MODEL
)

def dense_search(question, k=DENSE_CANDIDATES):
    results = text_db.similarity_search_with_score(question, k=k)
    # results: list of (Document, distance) -- lower distance = more similar
    ranked_keys = [_content_key(doc.page_content) for doc, _ in results]
    return ranked_keys

def bm25_search(question, k=BM25_CANDIDATES):
    tokenized_query = _tokenize(question)
    scores = bm25_index.get_scores(tokenized_query)
    top_indices = np.argsort(scores)[::-1][:k]
    ranked_keys = [_corpus_keys[i] for i in top_indices]
    return ranked_keys
def reciprocal_rank_fusion(rankings, k=RRF_K):
    """
    rankings: list of ranked key-lists (best first), e.g.
        [dense_ranked_keys, bm25_ranked_keys]
    Returns dict: key -> fused score (higher = better)
    """
    fused_scores = defaultdict(float)
    for ranking in rankings:
        for rank, key in enumerate(ranking, start=1):
            fused_scores[key] += 1.0 / (k + rank)
    return fused_scores

def rerank(question, candidate_docs, top_k):
    if not candidate_docs:
        return []

    pairs = [(question, doc.page_content) for doc in candidate_docs]
    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(candidate_docs, scores),
        key=lambda x: x[1],
        reverse=True,
    )

    return [doc for doc, _ in ranked[:top_k]]

def retrieve_text(question):

    dense_keys = dense_search(question, k=DENSE_CANDIDATES)
    bm25_keys = bm25_search(question, k=BM25_CANDIDATES)

    fused_scores = reciprocal_rank_fusion([dense_keys, bm25_keys])

    top_fused_keys = sorted(
        fused_scores.keys(),
        key=lambda key: fused_scores[key],
        reverse=True,
    )[:FUSION_CANDIDATES]

    candidate_docs = [_corpus_docs[key] for key in top_fused_keys if key in _corpus_docs]

    docs = rerank(question, candidate_docs, top_k=TOP_K)

    return docs
def retrieve_tables(text_docs):

    tables = []

    for doc in text_docs:

        if doc.metadata.get("type") == "table":

            tables.append(doc)

    return tables


def retrieve_images(question, k=3):

    inputs = clip_processor(
        text=[question],
        return_tensors="pt",
        padding=True,
    )

    with torch.no_grad():

        embedding = clip_model.get_text_features(
            **inputs
        )

    if not isinstance(embedding, torch.Tensor):
        embedding = embedding.pooler_output

    embedding = embedding.squeeze()

    embedding = embedding / embedding.norm()

    embedding = embedding.cpu().numpy().tolist()

    results = image_collection.query(

        query_embeddings=[embedding],

        n_results=k,

    )
    

    images = []

    if len(results["metadatas"]) > 0:

        for metadata in results["metadatas"][0]:

            images.append(metadata)

    return images

def retrieve_page_images(text_docs):

    page_numbers = set()

    for doc in text_docs:

        page = doc.metadata.get("page")

        if page is not None:

            page_numbers.add(page)

    page_images = []

    image_data = image_collection.get()

    for metadata in image_data["metadatas"]:

        if metadata["page"] in page_numbers:

            page_images.append(metadata)

    return page_images
def merge_images(clip_images, page_images):

    merged = {}

    for img in clip_images:

        merged[img["image_path"]] = img

    for img in page_images:

        merged[img["image_path"]] = img

    return list(merged.values())

def retrieve(question):

    text_docs = retrieve_text(question)

    table_docs = retrieve_tables(text_docs)

    clip_images = retrieve_images(question)

    page_images = retrieve_page_images(text_docs)

    images = merge_images(
        clip_images,
        page_images,
    )

    return {

        "text": text_docs,

        "tables": table_docs,

        "images": images,

    }


if __name__ == "__main__":

    while True:

        question = input(
            "\nQuestion (exit to quit): "
        )

        if question.lower() == "exit":

            break

        results = retrieve(question)

        print("\n================ TEXT ================\n")

        for i, doc in enumerate(results["text"], start=1):

            print(f"\nChunk {i}")

            print("-" * 60)

            print(doc.page_content[:500])

        print("\n================ TABLES ================\n")

        print(f"Tables Retrieved: {len(results['tables'])}")

        print("\n================ IMAGES ================\n")

        for image in results["images"]:

            print(image["image_path"])