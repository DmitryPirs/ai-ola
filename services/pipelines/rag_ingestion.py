from pathlib import Path
import uuid

from zenml import step, pipeline
from qdrant_client import QdrantClient, models

# Папка с документами, имя коллекции и модель — вынесены в константы.
DATA_DIR = Path("data")
COLLECTION = "documents"
MODEL_NAME = "intfloat/multilingual-e5-large"

# Пространство имён для детерминированных UUID.
NAMESPACE = uuid.UUID("4f3a9b32-1d2c-4f4e-8f2a-9b3c4d5e6f70")


@step(enable_cache=False)
def load_documents() -> list[dict]:
    """Читает все .md файлы из data/ и возвращает список словарей:
    {"text": содержимое файла, "source": имя файла}."""
    docs = []
    for path in sorted(DATA_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8").strip()
        if text:
            docs.append({"text": text, "source": path.name})
    return docs


@step(enable_cache=False)
def chunk_documents(docs: list[dict]) -> list[dict]:
    """Режет каждый документ на чанки по абзацам с перекрытием.

    chunk_size — максимальное число слов в чанке.
    overlap — сколько слов из конца предыдущего чанка повторить в начале
    следующего, чтобы не терять контекст на границах.
    """
    chunk_size = 200
    overlap = 40
    chunks = []

    for doc in docs:
        paragraphs = [p.strip() for p in doc["text"].split("\n\n") if p.strip()]

        # current_words = []
        current_words: list[str] = []
        chunk_index = 0

        for para in paragraphs:
            para_words = para.split()

            # Если абзац сам по себе больше chunk_size — режем его на части.
            if len(para_words) > chunk_size:
                if current_words:
                    chunks.append(
                        {
                            "text": " ".join(current_words),
                            "source": doc["source"],
                            "chunk_index": chunk_index,
                        }
                    )
                    chunk_index += 1
                    current_words = current_words[-overlap:] if overlap else []

                for i in range(0, len(para_words), chunk_size - overlap):
                    piece = para_words[i : i + chunk_size]
                    if piece:
                        chunks.append(
                            {
                                "text": " ".join(piece),
                                "source": doc["source"],
                                "chunk_index": chunk_index,
                            }
                        )
                        chunk_index += 1
                continue

            # Если добавление абзаца превысит лимит — сохраняем текущий чанк.
            if len(current_words) + len(para_words) > chunk_size and current_words:
                chunks.append(
                    {
                        "text": " ".join(current_words),
                        "source": doc["source"],
                        "chunk_index": chunk_index,
                    }
                )
                chunk_index += 1
                current_words = current_words[-overlap:] if overlap else []

            current_words.extend(para_words)

        # Не забываем последний чанк документа.
        if current_words:
            chunks.append(
                {
                    "text": " ".join(current_words),
                    "source": doc["source"],
                    "chunk_index": chunk_index,
                }
            )

    return chunks


@step(enable_cache=False)
def embed_and_store(chunks: list[dict]) -> int:
    """Генерирует эмбеддинги для чанков и пишет их в Qdrant с метаданными."""
    client = QdrantClient(url="http://localhost:6333")

    # Создаём коллекцию, если её ещё нет.
    collections = [c.name for c in client.get_collections().collections]
    if COLLECTION not in collections:
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=models.VectorParams(
                size=client.get_embedding_size(MODEL_NAME),
                distance=models.Distance.COSINE,
            ),
        )

    # Payload — метаданные, которые сохранятся вместе с каждым вектором.
    payload = [
        {"source": c["source"], "chunk_index": c["chunk_index"], "text": c["text"]}
        for c in chunks
    ]

    # Детерминированные UUID из source::chunk_index.
    ids = [
        str(uuid.uuid5(NAMESPACE, f"{c['source']}::{c['chunk_index']}")) for c in chunks
    ]

    # Для E5-моделей документы должны иметь префикс "passage: ".
    vectors = [
        models.Document(text=f"passage: {c['text']}", model=MODEL_NAME) for c in chunks
    ]

    client.upload_collection(
        collection_name=COLLECTION,
        vectors=vectors,
        payload=payload,
        ids=ids,
    )
    return len(chunks)


@step(enable_cache=False)
def search(query: str, top_k: int = 5) -> list[dict]:
    """Ищет top_k ближайших чанков по семантическому сходству."""
    client = QdrantClient(url="http://localhost:6333")
    results = client.query_points(
        collection_name=COLLECTION,
        # Для E5-моделей запрос должен иметь префикс "query: ".
        query=models.Document(text=f"query: {query}", model=MODEL_NAME),
        limit=top_k,
    )
    return [
        {
            "text": p.payload["text"],
            "source": p.payload["source"],
            "chunk_index": p.payload["chunk_index"],
            "score": p.score,
        }
        for p in results.points
    ]


@pipeline
def rag_ingestion_pipeline():
    docs = load_documents()
    chunks = chunk_documents(docs)
    embed_and_store(chunks)


@pipeline
def rag_search_pipeline(query: str = "What integrations does Qdrant have?"):
    search(query)


if __name__ == "__main__":
    # Запуск ingestion-пайплайна (загрузка документов в Qdrant).
    rag_ingestion_pipeline()

    # Запуск поиска для проверки.
    results = search("What integrations does Qdrant have?")
    for r in results:
        print(f"[{r['score']:.3f}] {r['source']} :: {r['text'][:120]}...")
# from pathlib import Path
# import uuid  # ← добавьте этот импорт в начало файла
# from zenml import step, pipeline
# from qdrant_client import QdrantClient, models

# # Папка с документами и имя коллекции — вынесены в константы,
# # чтобы легко менять в одном месте.
# DATA_DIR = Path("data")
# COLLECTION = "documents"
# MODEL_NAME = "intfloat/multilingual-e5-large"
# # MODEL_NAME = "BAAI/bge-small-en-v1.5"


# @step(enable_cache=False)   # ✅ верно
# def load_documents() -> list[dict]:
#     """Читает все .md файлы из data/ и возвращает список словарей:
#     {"text": содержимое файла, "source": имя файла}."""
#     docs = []
#     for path in sorted(DATA_DIR.glob("*.md")):
#         text = path.read_text(encoding="utf-8").strip()
#         if text:
#             docs.append({"text": text, "source": path.name})
#     return docs


# @step
# def chunk_documents(docs: list[dict]) -> list[dict]:
#     """Режет каждый документ на чанки по абзацам с перекрытием.

#     chunk_size — максимальное число слов в чанке (не символов, а слов —
#     это грубее, но проще и не требует токенизатора).
#     overlap — сколько слов из конца предыдущего чанка повторить в начале
#     следующего, чтобы не терять контекст на границах.
#     """
#     chunk_size = 200
#     overlap = 40
#     chunks = []

#     for doc in docs:
#         # Разбиваем текст на абзацы (пустая строка — разделитель).
#         paragraphs = [p.strip() for p in doc["text"].split("\n\n") if p.strip()]

#         current_words = []
#         chunk_index = 0

#         for para in paragraphs:
#             para_words = para.split()

#             # Если абзац сам по себе больше chunk_size — режем его на части.
#             if len(para_words) > chunk_size:
#                 # Сначала сбрасываем накопленное.
#                 if current_words:
#                     chunks.append({
#                         "text": " ".join(current_words),
#                         "source": doc["source"],
#                         "chunk_index": chunk_index,
#                     })
#                     chunk_index += 1
#                     current_words = current_words[-overlap:] if overlap else []

#                 # Режем длинный абзац скользящим окном.
#                 for i in range(0, len(para_words), chunk_size - overlap):
#                     piece = para_words[i:i + chunk_size]
#                     if piece:
#                         chunks.append({
#                             "text": " ".join(piece),
#                             "source": doc["source"],
#                             "chunk_index": chunk_index,
#                         })
#                         chunk_index += 1
#                 continue

#             # Если добавление абзаца превысит лимит — сохраняем текущий чанк.
#             if len(current_words) + len(para_words) > chunk_size and current_words:
#                 chunks.append({
#                     "text": " ".join(current_words),
#                     "source": doc["source"],
#                     "chunk_index": chunk_index,
#                 })
#                 chunk_index += 1
#                 # Оставляем хвост для перекрытия.
#                 current_words = current_words[-overlap:] if overlap else []

#             current_words.extend(para_words)

#         # Не забываем последний чанк документа.
#         if current_words:
#             chunks.append({
#                 "text": " ".join(current_words),
#                 "source": doc["source"],
#                 "chunk_index": chunk_index,
#             })

#     return chunks


# # @step
# # def embed_and_store(chunks: list[dict]) -> int:
# #     """Генерирует эмбеддинги для чанков и пишет их в Qdrant с метаданными."""
# #     client = QdrantClient(url="http://localhost:6333")

# #     # Создаём коллекцию, если её ещё нет.
# #     collections = [c.name for c in client.get_collections().collections]
# #     if COLLECTION not in collections:
# #         client.create_collection(
# #             collection_name=COLLECTION,
# #             vectors_config=models.VectorParams(
# #                 size=client.get_embedding_size(MODEL_NAME),
# #                 distance=models.Distance.COSINE,
# #             ),
# #         )

# #     # Payload — метаданные, которые сохранятся вместе с каждым вектором.
# #     payload = [
# #         {"source": c["source"], "chunk_index": c["chunk_index"], "text": c["text"]}
# #         for c in chunks
# #     ]

# #     # IDs: используем комбинацию source + chunk_index, чтобы при повторном
# #     # запуске точки не дублировались, а перезаписывались (upsert-семантика).
# #     ids = [f"{c['source']}::{c['chunk_index']}" for c in chunks]

# #     client.upload_collection(
# #         collection_name=COLLECTION,
# #         vectors=[models.Document(text=c["text"], model=MODEL_NAME) for c in chunks],
# #         payload=payload,
# #         ids=ids,
# #     )
# #     return len(chunks)

# @step
# def embed_and_store(chunks: list[dict]) -> int:
#     """Генерирует эмбеддинги для чанков и пишет их в Qdrant с метаданными."""
#     client = QdrantClient(url="http://localhost:6333")

#     collections = [c.name for c in client.get_collections().collections]
#     if COLLECTION not in collections:
#         client.create_collection(
#             collection_name=COLLECTION,
#             vectors_config=models.VectorParams(
#                 size=client.get_embedding_size(MODEL_NAME),
#                 distance=models.Distance.COSINE,
#             ),
#         )

#     payload = [
#         {"source": c["source"], "chunk_index": c["chunk_index"], "text": c["text"]}
#         for c in chunks
#     ]

#     # ← ЗАМЕНА НАЧАЛАСЬ ЗДЕСЬ
#     NAMESPACE = uuid.UUID("4f3a9b32-1d2c-4f4e-8f2a-9b3c4d5e6f70")
#     ids = [
#         str(uuid.uuid5(NAMESPACE, f"{c['source']}::{c['chunk_index']}"))
#         for c in chunks
#     ]
#     # ← ЗАМЕНА ЗАКОНЧИЛАСЬ ЗДЕСЬ

#     client.upload_collection(
#         collection_name=COLLECTION,
#         vectors=[models.Document(text=f"passage: {c['text']}", model=MODEL_NAME) for c in chunks],
#         # vectors=[models.Document(text=c["text"], model=MODEL_NAME) for c in chunks],
#         payload=payload,
#         ids=ids,
#     )
#     return len(chunks)

# @pipeline
# def rag_ingestion_pipeline():
#     docs = load_documents()
#     chunks = chunk_documents(docs)
#     embed_and_store(chunks)


# if __name__ == "__main__":
#     rag_ingestion_pipeline()
