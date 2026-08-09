"""
Benchmark FP32 vs INT8 embedder: speed AND quality trade-off,
measured directly rather than assumed.
Run AFTER quantize_embedder.py -- this needs the .onnx files it produces.
"""

import time
import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer
from datasets import load_dataset

TOKENIZER = "BAAI/bge-small-en-v1.5"
FP32_PATH = "models/bge_small_fp32.onnx"
INT8_PATH = "models/bge_small_int8.onnx"
N_SAMPLES = 30  # keep this quick

print("Loading tokenizer and test stories...")
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
ds = load_dataset("FareedKhan/1k_stories_100_genre", split="train")
test_texts = [ds[i]["story"] for i in range(N_SAMPLES)]

fp32_session = ort.InferenceSession(FP32_PATH)
int8_session = ort.InferenceSession(INT8_PATH)


def embed_batch(session, texts):
    vectors = []
    times = []
    for text in texts:
        inputs = tokenizer(text, return_tensors="np", truncation=True, max_length=512)
        t0 = time.perf_counter()
        outputs = session.run(None, {
            "input_ids": inputs["input_ids"],
            "attention_mask": inputs["attention_mask"],
        })
        times.append(time.perf_counter() - t0)
        vec = outputs[0][0].mean(axis=0)  # mean pool over tokens
        vectors.append(vec)
    return np.array(vectors), times


print(f"\nEmbedding {N_SAMPLES} stories with FP32...")
fp32_vecs, fp32_times = embed_batch(fp32_session, test_texts)

print(f"Embedding {N_SAMPLES} stories with INT8...")
int8_vecs, int8_times = embed_batch(int8_session, test_texts)

print(f"\n=== Speed ===")
print(f"FP32 mean latency: {np.mean(fp32_times)*1000:.1f}ms")
print(f"INT8 mean latency: {np.mean(int8_times)*1000:.1f}ms")
print(f"Speedup: {np.mean(fp32_times)/np.mean(int8_times):.2f}x")

cos_sims = [
    np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    for a, b in zip(fp32_vecs, int8_vecs)
]
print(f"\n=== Quality (vector similarity, FP32 vs INT8) ===")
print(f"Mean cosine similarity: {np.mean(cos_sims):.4f}")
print("(1.0 = identical vectors, lower = more quantization-induced drift)")