"""
Embed chunks (hasil chunking_rag.py) menggunakan BGE-M3 (gratis, self-hosted)
lalu simpan ke Chroma vector store untuk RAG.

Requirement (install sekali):
    pip install sentence-transformers langchain-community langchain-chroma chromadb --break-system-packages

Catatan model:
- BAAI/bge-m3 akan otomatis di-download dari HuggingFace saat pertama kali
  dijalankan (~2.2GB), lalu di-cache lokal. Butuh koneksi internet sekali di
  awal; setelah itu bisa dipakai offline.
- Jalan di CPU tetap bisa, tapi kalau ada GPU (CUDA) akan otomatis lebih cepat.
"""

import json
from pathlib import Path

from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

# ============ KONFIGURASI ============
CHUNKS_JSON = "chunks_kebijakan_pbj.json"
PERSIST_DIR = "./chroma_db_kebijakan_pbj"   # folder tempat vector db disimpan (persisten)
COLLECTION_NAME = "kebijakan_pbj_inbound_ias"

EMBEDDING_MODEL_NAME = "BAAI/bge-m3"

# BGE-M3 direkomendasikan memakai instruction prefix untuk QUERY (bukan
# dokumen) supaya hasil retrieval lebih akurat.
QUERY_INSTRUCTION = "Represent this query for retrieving relevant passages: "


def load_chunks(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_documents(chunks: list[dict]) -> list[Document]:
    """Ubah tiap chunk JSON jadi langchain Document dengan metadata."""
    docs = []
    for c in chunks:
        docs.append(
            Document(
                page_content=c["text"],
                metadata={
                    "id": c["id"],
                    "source": c["source"],
                    "bab": c.get("bab", ""),
                    "sub_bab": c.get("sub_bab", ""),
                },
            )
        )
    return docs


def get_embedding_model() -> HuggingFaceBgeEmbeddings:
    # HuggingFaceBgeEmbeddings otomatis menambahkan QUERY_INSTRUCTION hanya
    # untuk embed_query() (saat mencari), bukan untuk embed_documents()
    # (saat menyimpan chunk) — ini sesuai rekomendasi resmi BGE untuk
    # asymmetric retrieval (query pendek vs dokumen panjang).
    return HuggingFaceBgeEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},        # ganti "cuda" kalau ada GPU
        encode_kwargs={"normalize_embeddings": True},  # penting untuk cosine similarity
        query_instruction=QUERY_INSTRUCTION,
    )


def main():
    print(f"Membaca chunks dari: {CHUNKS_JSON}")
    chunks = load_chunks(CHUNKS_JSON)
    print(f"Total chunk: {len(chunks)}")

    docs = build_documents(chunks)

    print(f"Memuat embedding model: {EMBEDDING_MODEL_NAME} (download otomatis jika belum ada cache)...")
    embeddings = get_embedding_model()

    print(f"Membuat embedding untuk {len(docs)} chunk dan menyimpan ke Chroma di '{PERSIST_DIR}'...")
    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=PERSIST_DIR,
        # PENTING: parameter yang benar untuk langchain-chroma versi terbaru
        # adalah collection_configuration (BUKAN collection_metadata yang
        # dipakai versi lama). Kalau parameter ini salah/hilang, Chroma
        # diam-diam pakai default distance "l2" (squared L2), dan
        # similarity_search_with_relevance_scores() akan menghasilkan skor
        # yang salah kalibrasi -- bisa NEGATIF untuk dokumen yang sebenarnya
        # relevan, karena rumus normalisasinya di langchain-chroma mengasumsikan
        # distance yang beda dengan yang benar-benar dikembalikan Chroma untuk
        # space "l2". Wajib "cosine" di sini.
        collection_configuration={"hnsw": {"space": "cosine"}},
    )
    print("Selesai! Vector store tersimpan dan siap dipakai.")

    # ===== Contoh query untuk uji coba retrieval =====
    print("\n=== Contoh Retrieval Test ===")
    test_query = "Apa syarat penunjukan langsung dalam pengadaan?"
    results = vectorstore.similarity_search(test_query, k=3)

    for i, r in enumerate(results, 1):
        print(f"\n[{i}] BAB: {r.metadata.get('bab')} | Sub-bab: {r.metadata.get('sub_bab')}")
        print(f"    {r.page_content[:200]}...")


if __name__ == "__main__":
    main()