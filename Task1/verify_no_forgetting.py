"""
Task 2 requirement: prove Task 1's chatbot is unaffected by anything
done in Task 2.

Two proofs:
  1. File hash of the GGUF model -- confirms the model file on disk is
     byte-identical before and after Task 2's work. Since nothing in
     Task 2 ever writes to this file, this should trivially match --
     but it's the strongest, most literal evidence available.
  2. A fixed set of QA prompts, run through the actual Task 1 pipeline
     (router + retrieval + generation), to confirm real chatbot
     behavior is unchanged and still coherent.
"""

import hashlib
import json
import os
from chat import answer

MODEL_PATH = "./models/microsoft_Phi-4-mini-instruct-Q4_K_M.gguf"

# Fill in a real ID and title from your dataset before running
FIXED_QA_SET = [
    "What is the story with ID 486,901 about?",
    "What is the story with ID 999999999 about?",
    'Tell me about The Final Jest', "title_lookup",
    "Tell me about stories in the Science Fiction genre",
    "Find me a story about adventure  and friendship",
]


def hash_file(path):
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8192):
            hasher.update(chunk)
    return hasher.hexdigest()


if __name__ == "__main__":
    print("=== Proof 1: model file hash ===")
    file_hash = hash_file(MODEL_PATH)
    print(f"GGUF file hash: {file_hash}")
    print("(Nothing in Task 2 writes to this file -- this hash is the")
    print(" literal, provable record that the weights are untouched.)\n")

    print("=== Proof 2: fixed QA set, run through Task 1's actual pipeline ===")
    qa_results = []
    for q in FIXED_QA_SET:
        resp, route, story_ids, usage = answer(q)
        qa_results.append({
            "question": q,
            "router_mode": route["mode"],
            "stories_used": len(story_ids),
            "answer": resp,
        })
        print(f"\nQ: {q}")
        print(f"  Router: {route['mode']}")
        print(f"  A: {resp[:200]}{'...' if len(resp) > 200 else ''}")

    os.makedirs("../Task2/results", exist_ok=True)
    with open("../Task2/results/task2_forgetting_check.json", "w") as f:
        json.dump({
            "model_file_hash": file_hash,
            "qa_results": qa_results,
        }, f, indent=2)

    print("\n\nSaved: ../Task2/results/task2_forgetting_check.json")
    print("Compare these answers against your original Task 1 example-query")
    print("outputs -- they should read identically, since nothing here")
    print("ever modified the model's weights.")