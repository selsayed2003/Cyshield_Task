"""
Produces a clean, presentation-ready results table:
question | mode | answer | latency | memory used

Run this AFTER clearing the stale FP16 cache, so the memory number
reflects your actual current footprint, not leftover files.
"""

import time
import os
import csv
import psutil
from chat import answer

process = psutil.Process(os.getpid())

# One test case per path -- covers every query type the brief lists
TEST_CASES = [
    ("What is the story with ID 486,901 about?", "id_lookup"),
    ("What is the story with ID 999999999 about?", "id_lookup (not found)"),
    ('Tell me about The Final Jest', "title_lookup"),
    ("Tell me about stories in the Science Fiction genre", "genre_filter"),
    ("Find me a story about adventure and friendship", "semantic"),
]

results = []

for query, label in TEST_CASES:
    t0 = time.perf_counter()
    resp, route, story_ids, usage = answer(query)   # now 4 values
    latency_s = time.perf_counter() - t0

    mem_after_mb = process.memory_info().rss / 1e6

    results.append({
        "question": query,
        "path": label,
        "router_mode": route["mode"],
        "stories_used": len(story_ids),
        "latency_s": round(latency_s, 2),
        "memory_mb": round(mem_after_mb, 1),
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "answer": resp,
    })

# --- Console: short, readable summary table ---
print(f"\n{'Question':<50} {'Path':<25} {'Latency(s)':<12} {'Mem(MB)':<10}")
print("-" * 100)
for r in results:
    q_short = (r["question"][:47] + "...") if len(r["question"]) > 50 else r["question"]
    print(f"{q_short:<50} {r['path']:<25} {r['latency_s']:<12} {r['memory_mb']:<10}")

# --- Full detail, saved for reference ---
os.makedirs("results", exist_ok=True)
with open("results/qa_results.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

# --- Markdown report: paste this straight into a slide or doc ---
with open("results/qa_results.md", "w", encoding="utf-8") as f:
    f.write("# Task 1 — Example Queries and Responses\n\n")
    for r in results:
        f.write(f"### {r['path']}\n")
        f.write(f"**Question:** {r['question']}\n\n")
        f.write(f"**Answer:** {r['answer']}\n\n")
        f.write(f"**Latency:** {r['latency_s']}s &nbsp;&nbsp; "
                f"**Memory:** {r['memory_mb']} MB &nbsp;&nbsp; "
                f"**Stories used:** {r['stories_used']}\n\n---\n\n")

print("\nSaved: results/qa_results.csv (data) and results/qa_results.md (readable report)")