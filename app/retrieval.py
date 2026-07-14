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

from transformers import CLIPModel, CLIPProcessor

import config


def _tokenize(text):
    return re.findall(r"\w+", text.lower())


def _content_key(text):
    return hashlib.md5(text.encode("utf-8")).hexdigest()


class Retriever:
    """Holds every loaded model/index needed for retrieval."""

    def __init__(self):
        self.embedding_model = None
        self.text_db = None
        self.reranker = None
        self.bm25_index = None
        self._corpus_docs = {}
        self._corpus_texts = []
        self._corpus_keys = []
        self.image_collection = None
        self.clip_model = None
        self.clip_processor = None

    @classmethod
    def load(cls):
        """Loads every model and index fresh. Expensive — call once and cache."""
        self = cls()

        self.embedding_model = HuggingFaceEmbeddings(
            model_name=config.TEXT_MODEL,
            encode_kwargs={"normalize_embeddings": True},
        )

        self.text_db = Chroma(
            persist_directory=config.TEXT_DB,
            embedding_function=self.embedding_model,
            collection_metadata={"hnsw:space": "cosine"},
        )

        self.reranker = CrossEncoder(config.RERANKER_MODEL)

        raw = self.text_db._collection.get(include=["documents", "metadatas"])
        for content, metadata in zip(raw["documents"], raw["metadatas"]):
            key = _content_key(content)
            if key in self._corpus_docs:
                continue
            self._corpus_docs[key] = Document(page_content=content, metadata=metadata)
            self._corpus_texts.append(content)
            self._corpus_keys.append(key)

        tokenized_corpus = [_tokenize(t) for t in self._corpus_texts]
        self.bm25_index = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

        client = chromadb.PersistentClient(path=config.IMAGE_DB)
        try:
            self.image_collection = client.get_collection("images")
        except Exception:
            self.image_collection = None  # no images indexed for this PDF

        self.clip_model = CLIPModel.from_pretrained(config.CLIP_MODEL)
        self.clip_processor = CLIPProcessor.from_pretrained(config.CLIP_MODEL)

        return self

    def _dense_search(self, question, k):
        results = self.text_db.similarity_search_with_score(question, k=k)
        return [_content_key(doc.page_content) for doc, _ in results]

    def _bm25_search(self, question, k):
        if self.bm25_index is None:
            return []
        tokenized_query = _tokenize(question)
        scores = self.bm25_index.get_scores(tokenized_query)
        top_indices = np.argsort(scores)[::-1][:k]
        return [self._corpus_keys[i] for i in top_indices]

    @staticmethod
    def _reciprocal_rank_fusion(rankings, k=config.RRF_K):
        fused_scores = defaultdict(float)
        for ranking in rankings:
            for rank, key in enumerate(ranking, start=1):
                fused_scores[key] += 1.0 / (k + rank)
        return fused_scores

    def _rerank(self, question, candidate_docs, top_k):
        if not candidate_docs:
            return []
        pairs = [(question, doc.page_content) for doc in candidate_docs]
        scores = self.reranker.predict(pairs)
        ranked = sorted(zip(candidate_docs, scores), key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in ranked[:top_k]]

    def retrieve_text(self, question):
        dense_keys = self._dense_search(question, k=config.DENSE_CANDIDATES)
        bm25_keys = self._bm25_search(question, k=config.BM25_CANDIDATES)
        fused_scores = self._reciprocal_rank_fusion([dense_keys, bm25_keys])

        top_fused_keys = sorted(fused_scores, key=lambda k: fused_scores[k], reverse=True)
        top_fused_keys = top_fused_keys[: config.FUSION_CANDIDATES]

        candidate_docs = [
            self._corpus_docs[key] for key in top_fused_keys if key in self._corpus_docs
        ]
        return self._rerank(question, candidate_docs, top_k=config.TOP_K)

    @staticmethod
    def retrieve_tables(text_docs):
        return [doc for doc in text_docs if doc.metadata.get("type") == "table"]

    def retrieve_images(self, question, k=config.IMAGE_TOP_K, max_distance=config.IMAGE_MAX_DISTANCE):
        """CLIP-based semantic image search, filtered by a distance threshold
        so irrelevant images aren't returned just to fill k slots."""
        if self.image_collection is None:
            return []

        inputs = self.clip_processor(text=[question], return_tensors="pt", padding=True)
        with torch.no_grad():
            embedding = self.clip_model.get_text_features(**inputs)
        if not isinstance(embedding, torch.Tensor):
            embedding = embedding.pooler_output
        embedding = embedding.squeeze()
        embedding = embedding / embedding.norm()
        embedding = embedding.cpu().numpy().tolist()

        results = self.image_collection.query(
            query_embeddings=[embedding],
            n_results=k,
            include=["metadatas", "distances"],
        )

        images = []
        if results["metadatas"]:
            for metadata, distance in zip(results["metadatas"][0], results["distances"][0]):
                if distance <= max_distance:
                    images.append({**metadata, "distance": distance, "source": "clip"})
        return images

    def retrieve_page_images(self, text_docs, top_n_pages=config.PAGE_IMAGE_TOP_N_PAGES):
        """Only pull images from the top-N highest-ranked text pages, not
        every page any retrieved chunk happens to touch."""
        if self.image_collection is None:
            return []

        page_numbers = set()
        for doc in text_docs[:top_n_pages]:
            page = doc.metadata.get("page")
            if page is not None:
                page_numbers.add(page)

        if not page_numbers:
            return []

        page_images = []
        image_data = self.image_collection.get()
        for metadata in image_data["metadatas"]:
            if metadata["page"] in page_numbers:
                page_images.append({**metadata, "source": "page_match"})
        return page_images

    @staticmethod
    def merge_images(clip_images, page_images, limit=config.MAX_IMAGES_DISPLAYED):
        merged = {}
        for img in clip_images:
            merged[img["image_path"]] = img
        for img in page_images:
            merged.setdefault(img["image_path"], img)
        return list(merged.values())[:limit]

    def retrieve(self, question):
        text_docs = self.retrieve_text(question)
        table_docs = self.retrieve_tables(text_docs)
        clip_images = self.retrieve_images(question)
        page_images = self.retrieve_page_images(text_docs)
        images = self.merge_images(clip_images, page_images)

        return {"text": text_docs, "tables": table_docs, "images": images}


if __name__ == "__main__":
    retriever = Retriever.load()
    while True:
        question = input("\nQuestion (exit to quit): ")
        if question.lower() == "exit":
            break
        results = retriever.retrieve(question)

        print("\n================ TEXT ================\n")
        for i, doc in enumerate(results["text"], start=1):
            print(f"\nChunk {i}\n" + "-" * 60)
            print(doc.page_content[:500])

        print(f"\n================ TABLES ({len(results['tables'])}) ================\n")
        print(f"\n================ IMAGES ({len(results['images'])}) ================\n")
        for image in results["images"]:
            print(image["image_path"], "distance:", image.get("distance"))
