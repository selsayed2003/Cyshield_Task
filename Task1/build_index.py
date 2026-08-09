"""
one embedding per story (no chunking).
(1000, 4)
99
genre
Historical Adventure    20
Science Fiction         10
Fantasy                 10
Mystery                 10
Thriller                10
                        ..
Space Exploration       10
Steampunk Fantasy       10
Noir Comedy             10
Social Commentary       10
Techno-Mystery          10
Name: count, Length: 99, dtype: int64
count    1000.000000
mean      985.861000
std       430.611272
min        83.000000
25%       804.000000
50%       978.500000
75%      1163.500000
max      3093.000000

Justification: median story length is ~978 words, well within any
context limit, and the rare-word dilution risk of whole-story embeddings
is covered by the BM25 sparse retrieval path in the hybrid pipeline,
not by this dense index alone. See docs/DECISIONS.md.

"""

from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

EMBED_MODEL = "BAAI/bge-small-en-v1.5"    # 130MB tiny to be compatable with the allowed VRAM
COLLECTION = "stories"


def main():
    print("Loading dataset...")
    ds = load_dataset("FareedKhan/1k_stories_100_genre", split="train")

    print(f"Loading embedding model: {EMBED_MODEL}")
    embedder = SentenceTransformer(EMBED_MODEL)
    dim = embedder.get_sentence_embedding_dimension()

    # Local, file-based Qdrant -- no Docker needed
    client = QdrantClient(path="./qdrant_data")
    client.recreate_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )

    print(f"Embedding {len(ds)} stories (one vector each)...")
    texts = [row["story"] for row in ds]
    vectors = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=True)

    points = [
        PointStruct(
            id=int(row["id"]),
            vector=vec.tolist(),
            payload={
                "story_id": row["id"],
                "title": row["title"],
                "genre": row["genre"],
                "text": row["story"],
            },
        )
        for row, vec in zip(ds, vectors)
    ]

    print(f"Upserting {len(points)} vectors into Qdrant...")
    client.upsert(collection_name=COLLECTION, points=points)
    print("Index built:", len(points), "vectors (1 per story).")


if __name__ == "__main__":
    main()