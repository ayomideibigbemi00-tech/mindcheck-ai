"""
Export trained_distilbert/ (PyTorch) -> onnx_model/ (Lightweight INT8 ONNX)
Run this ONCE on your Windows PC before pushing to GitHub/Render:

    python -m pip install onnx onnxruntime
    python export_onnx.py
"""
import json
import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = Path("trained_distilbert")
OUT_DIR = Path("onnx_model")
FP32_PATH = OUT_DIR / "model_fp32.onnx"
INT8_PATH = OUT_DIR / "model_int8.onnx"


def main():
    if not MODEL_DIR.exists():
        raise FileNotFoundError(f"'{MODEL_DIR}' not found. Run this script from your project root.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("1/4 Loading PyTorch DistilBERT model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.to("cpu")
    model.eval()

    # Save tokenizer.json so runtime only needs the tiny `tokenizers` package
    tokenizer.save_pretrained(OUT_DIR)
    meta_src = MODEL_DIR / "metadata.json"
    if meta_src.exists():
        shutil.copy2(meta_src, OUT_DIR / "metadata.json")

    print("2/4 Exporting to FP32 ONNX...")
    dummy = tokenizer(
        "This is a sample sentence for ONNX export.",
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=32,
    )
    export_kwargs = dict(
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "attention_mask": {0: "batch_size", 1: "seq_len"},
            "logits": {0: "batch_size"},
        },
        opset_version=14,
        do_constant_folding=True,
    )
    # Use legacy TorchScript exporter on PyTorch 2.5+ so onnxscript is not required
    try:
        torch.onnx.export(
            model,
            (dummy["input_ids"], dummy["attention_mask"]),
            str(FP32_PATH),
            dynamo=False,
            **export_kwargs,
        )
    except TypeError:
        torch.onnx.export(
            model,
            (dummy["input_ids"], dummy["attention_mask"]),
            str(FP32_PATH),
            **export_kwargs,
        )

    print("3/4 Applying INT8 dynamic quantization (shrinks ~268 MB -> ~65 MB)...")
    quantize_dynamic(
        model_input=str(FP32_PATH),
        model_output=str(INT8_PATH),
        weight_type=QuantType.QUInt8,
    )

    fp32_mb = FP32_PATH.stat().st_size / (1024 * 1024)
    int8_mb = INT8_PATH.stat().st_size / (1024 * 1024)
    print(f"    FP32 size: {fp32_mb:.1f} MB | INT8 size: {int8_mb:.1f} MB")

    # Remove the large FP32 intermediate file so GitHub stays under 100 MB per file
    FP32_PATH.unlink(missing_ok=True)
    # Remove any external data file if created
    for ext_file in OUT_DIR.glob("model_fp32.onnx*"):
        ext_file.unlink(missing_ok=True)

    print("\n4/4 Verifying PyTorch vs INT8 ONNX accuracy on sample messages...")
    session = ort.InferenceSession(str(INT8_PATH), providers=["CPUExecutionProvider"])
    samples = [
        "I had a really fun week and I feel great today!",
        "My heart won't stop racing and I keep worrying something bad is about to happen.",
        "I feel completely empty and exhausted, nothing brings me joy anymore.",
    ]

    for s in samples:
        enc = tokenizer(s, return_tensors="pt", truncation=True, max_length=512)
        with torch.inference_mode():
            pt_scores = torch.sigmoid(model(**enc).logits)[0].numpy()

        ort_logits = session.run(
            None,
            {
                "input_ids": enc["input_ids"].numpy().astype(np.int64),
                "attention_mask": enc["attention_mask"].numpy().astype(np.int64),
            },
        )[0]
        ort_scores = 1.0 / (1.0 + np.exp(-ort_logits[0]))

        print(f'  Text: "{s[:55]}..."')
        print(
            f"    PyTorch -> Dep: {pt_scores[0]*100:5.1f}% | Anx: {pt_scores[1]*100:5.1f}%"
        )
        print(
            f"    ONNX    -> Dep: {ort_scores[0]*100:5.1f}% | Anx: {ort_scores[1]*100:5.1f}%"
        )

    print(f"\nDone! Ready to deploy with '{OUT_DIR}/' (only ~{int8_mb:.0f} MB).")


if __name__ == "__main__":
    main()
