import os
from dotenv import load_dotenv

from telegram import Update
from telegram.request import HTTPXRequest
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    filters,
)

from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate


# ============================================================
# 1. LOAD ENVIRONMENT VARIABLES
# ============================================================

load_dotenv()

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not TELEGRAM_BOT_TOKEN:
    raise ValueError("TELEGRAM_BOT_TOKEN belum diatur di .env")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY belum diatur di .env")


# ============================================================
# 2. EMBEDDING MODEL
# ============================================================

print("Loading BGE-M3...")

# PENTING: pakai HuggingFaceBgeEmbeddings (bukan HuggingFaceEmbeddings biasa)
# supaya query_instruction otomatis ditambahkan saat embed_query() (dipanggil
# oleh similarity_search), TAPI TIDAK ditambahkan saat embed_documents()
# (dipakai saat indexing chunk ke Chroma). Ini harus SAMA PERSIS dengan
# embedding yang dipakai waktu build chroma_db di embed_to_chroma.py,
# kalau tidak, ruang vektor query vs dokumen jadi tidak selaras.
embeddings = HuggingFaceBgeEmbeddings(
    model_name="BAAI/bge-m3",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
    query_instruction="Represent this query for retrieving relevant passages: ",
)

print("BGE-M3 berhasil dimuat.")


# ============================================================
# 3. LOAD CHROMA DATABASE
# ============================================================

print("Loading ChromaDB...")

PERSIST_DIR = "./chroma_db_kebijakan_pbj"
COLLECTION_NAME = "kebijakan_pbj_inbound_ias"

vectorstore = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=PERSIST_DIR,
)

# VALIDASI DISTANCE METRIC
_hnsw_config = vectorstore._collection.configuration.get("hnsw") or {}
_distance_space = _hnsw_config.get("space")

if _distance_space != "cosine":
    raise ValueError(
        f"Chroma collection '{COLLECTION_NAME}' dibuat dengan distance metric "
        f"'{_distance_space}', seharusnya 'cosine'. "
        f"Hapus folder {PERSIST_DIR} lalu jalankan ulang embed_to_chroma.py."
    )

print(
    f"ChromaDB berhasil dimuat. "
    f"(collection: {COLLECTION_NAME}, distance metric: {_distance_space})"
)


# ============================================================
# 4. LOAD GROQ LLM
# ============================================================

print("Loading Groq GPT-OSS 120B...")

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    max_tokens=1024,
    reasoning_effort="medium",
)

print("LLM berhasil dimuat.")


# ============================================================
# 5. RAG PROMPT
# ============================================================

prompt = ChatPromptTemplate.from_template("""
Kamu adalah Procurement AI Assistant untuk membantu menjawab
pertanyaan mengenai kebijakan Pengadaan Barang dan/atau Jasa perusahaan.

Jawablah pertanyaan pengguna HANYA berdasarkan CONTEXT yang diberikan.

ATURAN:

1. Jangan menggunakan pengetahuan dari luar CONTEXT.

2. Jangan mengarang aturan, prosedur, angka, kewenangan,
   persyaratan, atau informasi lainnya.

3. Jika informasi tidak ditemukan atau tidak cukup jelas
   dalam CONTEXT, jawab persis:

   "Informasi tersebut tidak ditemukan dalam dokumen kebijakan yang tersedia."

4. Jika informasi tersedia dalam CONTEXT, jawab secara jelas,
   singkat, dan mudah dipahami.

5. Jangan menambahkan contoh, asumsi, atau interpretasi yang
   tidak didukung oleh CONTEXT.

6. Jangan membuat atau mengubah nama BAB dan SUB BAB.

7. Jangan menuliskan informasi sumber atau chunk di dalam jawaban.
   Sumber akan ditambahkan oleh sistem berdasarkan metadata dokumen.

CONTEXT:
{context}

PERTANYAAN PENGGUNA:
{question}

JAWABAN:
""")

rag_chain = prompt | llm


# ============================================================
# 6. FORMAT DOCUMENT UNTUK CONTEXT
# ============================================================


def format_docs(docs):
    context_parts = []

    for i, doc in enumerate(docs, 1):
        context_parts.append(
            f"""[Sumber {i}]
BAB: {doc.metadata.get("bab", "")}
SUB BAB: {doc.metadata.get("sub_bab", "")}
CHUNK: {doc.metadata.get("chunk_index", "")}

ISI:
{doc.page_content}
"""
        )

    return "\n\n".join(context_parts)


# ============================================================
# 7. AMBIL SUMBER DARI METADATA CHROMA
# ============================================================


def get_sources(docs):
    sources = []

    for doc in docs:
        bab = doc.metadata.get("bab", "").strip()
        sub_bab = doc.metadata.get("sub_bab", "").strip()

        if not bab and not sub_bab:
            continue

        source = (bab, sub_bab)

        if source not in sources:
            sources.append(source)

    return sources


# ============================================================
# 8. RAG FUNCTION (DENGAN SCORE FILTERING)
# ============================================================


def ask_rag(query):
    # PENTING: pakai similarity_search_with_relevance_scores, BUKAN
    # similarity_search_with_score.
    #
    # similarity_search_with_score mengembalikan RAW DISTANCE dari Chroma,
    # yang secara default adalah squared L2 distance (bukan cosine distance
    # walau embedding-nya sudah dinormalize) kecuali collection dibuat
    # eksplisit dengan collection_metadata={"hnsw:space": "cosine"}. Threshold
    # yang dikira "cosine distance 0.65" sebelumnya sebenarnya jauh lebih
    # ketat karena squared L2 ≈ 2 x cosine distance untuk vektor ternormalisasi
    # — ini yang bikin banyak chunk relevan ikut terbuang.
    #
    # similarity_search_with_relevance_scores menormalisasi skor ke rentang
    # 0-1 (1 = paling mirip), jadi threshold jauh lebih gampang dikalibrasi
    # dan tidak tergantung metric jarak internal Chroma.
    RELEVANCE_THRESHOLD = 0.3  # mulai longgar dulu, naikkan kalau bot ngasal
    K = 8  # naikkan dari 5 -> 8 supaya pertanyaan multi-bagian (mis. "perbedaan A, B, C") kebagian chunk dari tiap bagian

    results_with_score = vectorstore.similarity_search_with_relevance_scores(
        query, k=K
    )

    # Filter dokumen yang memenuhi batas relevansi
    relevant_docs = [
        doc for doc, score in results_with_score if score >= RELEVANCE_THRESHOLD
    ]

    # Jika tidak ada dokumen yang lolos ambang batas (Out of Scope Query)
    if not relevant_docs:
        return (
            "Informasi tersebut tidak ditemukan dalam "
            "dokumen kebijakan yang tersedia."
        )

    # Buat context dari dokumen yang valid
    context = format_docs(relevant_docs)

    # Kirim context + pertanyaan ke LLM
    response = rag_chain.invoke({"context": context, "question": query})

    answer = response.content.strip()

    # Ambil sumber langsung dari metadata dokumen yang relevan
    sources = get_sources(relevant_docs)

    # Tambahkan teks sumber di bagian bawah
    if sources:
        source_text = "\n\n📚 Sumber:"

        for bab, sub_bab in sources[:3]:
            if bab and sub_bab:
                source_text += f"\n{bab} — {sub_bab}"
            elif bab:
                source_text += f"\n{bab}"
            elif sub_bab:
                source_text += f"\n{sub_bab}"

        answer += source_text

    return answer


# ============================================================
# 9. TELEGRAM COMMAND /START
# ============================================================


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Halo! 👋\n\n"
        "Saya adalah Procurement AI Assistant.\n\n"
        "Silakan tanyakan sesuatu mengenai kebijakan "
        "Pengadaan Barang dan/atau Jasa."
    )


# ============================================================
# 10. HANDLE MESSAGE
# ============================================================


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_question = update.message.text.strip()

    print(f"\nUser: {user_question}")

    # Indikator ketik di Telegram
    await context.bot.send_chat_action(
        chat_id=update.effective_chat.id, action="typing"
    )

    try:
        # Jalankan RAG
        answer = ask_rag(user_question)

        print(f"Bot: {answer}")

        # Kirim jawaban
        await update.message.reply_text(answer)

    except Exception as e:
        print(f"ERROR: {e}")

        await update.message.reply_text(
            "Maaf, terjadi kesalahan saat memproses pertanyaan."
        )


# ============================================================
# 11. MAIN
# ============================================================


def main():
    print("Starting Procurement AI Assistant...")

    request = HTTPXRequest(
        connect_timeout=30,
        read_timeout=30,
        write_timeout=30,
        pool_timeout=30,
    )

    application = (
        Application.builder()
        .token(TELEGRAM_BOT_TOKEN)
        .request(request)
        .get_updates_request(request)
        .build()
    )

    application.add_handler(CommandHandler("start", start))

    application.add_handler(
        MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message)
    )

    print("Bot berhasil dijalankan.")
    print("Tekan Ctrl+C untuk menghentikan bot.")

    application.run_polling()


# ============================================================
# 12. RUN BOT
# ============================================================

if __name__ == "__main__":
    main()