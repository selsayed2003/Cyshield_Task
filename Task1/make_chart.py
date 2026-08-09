"""
Bar chart of latency + line of prompt tokens by query type.
"""
import csv
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open("results/qa_results.csv", encoding="utf-8")))

labels = [r["path"] for r in rows]
latencies = [float(r["latency_s"]) for r in rows]
tokens = [int(r["prompt_tokens"]) for r in rows]

fig, ax1 = plt.subplots(figsize=(10, 5.5))

bars = ax1.bar(labels, latencies, color="#4C72B0", label="Latency (s)")
ax1.set_ylabel("Latency (seconds)", color="#4C72B0")
ax1.tick_params(axis="y", labelcolor="#4C72B0")
for bar, val in zip(bars, latencies):
    ax1.text(bar.get_x() + bar.get_width()/2, val, f"{val}s", ha="center", va="bottom")

ax2 = ax1.twinx()
ax2.plot(labels, tokens, color="#C44E52", marker="o", linewidth=2, label="Prompt tokens")
ax2.set_ylabel("Prompt tokens", color="#C44E52")
ax2.tick_params(axis="y", labelcolor="#C44E52")
for x, val in zip(labels, tokens):
    ax2.annotate(f"{val}", (x, val), textcoords="offset points", xytext=(0, 10), ha="center", color="#C44E52")

plt.title("Response latency and prompt size by query type")
plt.xticks(rotation=20, ha="right")
fig.tight_layout()
plt.savefig("results/latency_tokens_chart.png", dpi=150)
print("Saved: results/latency_tokens_chart.png")