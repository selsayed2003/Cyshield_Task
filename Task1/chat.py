"""
Router -> (Dense + BM25 fused) -> LLM generation.
Uses llama-cpp-python with a Q4_K_M GGUF model for CPU inference.
"""

from datasets import load_dataset
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from llama_cpp import Llama

from router import route_query

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
COLLECTION = "stories"
SEMANTIC_TOP_K = 2    # stories sent to the LLM for open-ended questions
GENRE_BROWSE_K = 5    # stories listed when browsing a genre
RRF_K = 60             # standard smoothing constant for reciprocal rank fusion

print("Loading dataset (for BM25 corpus + router lookups)...")
ds = load_dataset("FareedKhan/1k_stories_100_genre", split="train")
id_to_title = {row["id"]: row["title"] for row in ds}
id_to_genre = {row["id"]: row["genre"] for row in ds}
id_to_text = {row["id"]: row["story"] for row in ds}
ordered_ids = [row["id"] for row in ds]

print("Building BM25 index...")
bm25 = BM25Okapi([row["story"].lower().split() for row in ds])

print("Loading embedder...")
embedder = SentenceTransformer(EMBED_MODEL)

print("Loading Qdrant index...")
client = QdrantClient(path="./qdrant_data")

print("Loading LLM...")
llm = Llama(
    model_path="./models/microsoft_Phi-4-mini-instruct-Q4_K_M.gguf",
    n_ctx=8192,
    n_threads=8,
)


def dense_search(query, top_k=10):
    q_vec = embedder.encode(query, normalize_embeddings=True).tolist()
    result = client.query_points(collection_name=COLLECTION, query=q_vec, limit=top_k)
    return [p.payload["story_id"] for p in result.points]


def bm25_search(query, top_k=10):
    scores = bm25.get_scores(query.lower().split())
    ranked_idx = scores.argsort()[::-1][:top_k]
    return [ordered_ids[i] for i in ranked_idx]


def hybrid_retrieve(query, top_k=SEMANTIC_TOP_K):
    dense_ids = dense_search(query)
    sparse_ids = bm25_search(query)

    scores = {}
    for rank, sid in enumerate(dense_ids):
        scores[sid] = scores.get(sid, 0) + 1 / (RRF_K + rank + 1)
    for rank, sid in enumerate(sparse_ids):
        scores[sid] = scores.get(sid, 0) + 1 / (RRF_K + rank + 1)

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [sid for sid, _ in ranked[:top_k]]


def generate(query, story_ids):
    context = "\n\n---\n\n".join(
        f"Title: {id_to_title[sid]}\nGenre: {id_to_genre[sid]}\n{id_to_text[sid]}"
        for sid in story_ids
    )
    system_msg = (
        "You are a helpful assistant answering questions about short stories. "
        "Only use the context below. If the answer isn't in the context, say so."
    )
    user_msg = f"Context:\n{context}\n\nQuestion: {query}"

    output = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        max_tokens=200,
    )
    text = output["choices"][0]["message"]["content"].strip()
    usage = output.get("usage", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
    return text, usage


def answer(query):
    route = route_query(query, id_to_title, id_to_genre)

    if route["mode"] == "id_lookup" and not route["found"]:
        return "No story with that ID exists in this dataset.", route, [], {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    if route["mode"] in ("id_lookup", "title_lookup"):
        story_ids = [route["story_id"]]
        llm_query = "What is this story about?"
    elif route["mode"] == "genre_filter":
        story_ids = [sid for sid in ordered_ids if id_to_genre[sid] == route["genre"]][:GENRE_BROWSE_K]
        llm_query = query
    else:
        story_ids = hybrid_retrieve(query)
        llm_query = query

    resp, usage = generate(llm_query, story_ids)
    return resp, route, story_ids, usage


if __name__ == "__main__":
    query = input("Ask a question about the stories: ")
    resp, route, story_ids, usage = answer(query)

    print(f"\n=== Router decision: {route} ===")
    print("=== Stories used as context ===")
    for sid in story_ids:
        print(f"- [{sid}] {id_to_title[sid]} ({id_to_genre[sid]})")
    print("\n=== Answer ===")
    print(resp)