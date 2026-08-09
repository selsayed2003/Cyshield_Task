"""
Task 3: quantize BGE-small (the embedder) for CPU deployment.
Same goal as Q4_K_M did for the LLM in Task 1 -- smaller, faster,
measured trade-off, applied to the smaller model used for retrieval
and classification.
"""

import os
import torch
from sentence_transformers import SentenceTransformer
from onnxruntime.quantization import quantize_dynamic, QuantType

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
OUTPUT_DIR = "models"
ONNX_FP32_PATH = f"{OUTPUT_DIR}/bge_small_fp32.onnx"
ONNX_INT8_PATH = f"{OUTPUT_DIR}/bge_small_int8.onnx"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading BGE-small...")
model = SentenceTransformer(EMBED_MODEL)

print("Exporting to ONNX format...")
dummy_input = model.tokenize(["a sample sentence for export"])
torch.onnx.export(
    model[0].auto_model,
    (dummy_input["input_ids"], dummy_input["attention_mask"]),
    ONNX_FP32_PATH,
    input_names=["input_ids", "attention_mask"],
    output_names=["last_hidden_state"],
    dynamic_axes={
        "input_ids": {0: "batch", 1: "sequence"},
        "attention_mask": {0: "batch", 1: "sequence"},
    },
    opset_version=17,
)
print(f"Saved: {ONNX_FP32_PATH}")

print("Quantizing to dynamic INT8...")
quantize_dynamic(
    model_input=ONNX_FP32_PATH,
    model_output=ONNX_INT8_PATH,
    weight_type=QuantType.QInt8,
)
print(f"Saved: {ONNX_INT8_PATH}")

fp32_size = os.path.getsize(ONNX_FP32_PATH) / 1e6
int8_size = os.path.getsize(ONNX_INT8_PATH) / 1e6
print(f"\nFP32 size: {fp32_size:.1f} MB")
print(f"INT8 size: {int8_size:.1f} MB")
print(f"Reduction: {fp32_size / int8_size:.2f}x")