import time
from pathlib import Path
import numpy as np
import openvino as ov
import requests
import torch
import torchvision.transforms as transforms
from PIL import Image
from transformers import EfficientNetForImageClassification


urls = [
    "http://images.cocodataset.org/val2017/000000039769.jpg",
    "http://images.cocodataset.org/test-stuff2017/000000001750.jpg",
    "http://images.cocodataset.org/test-stuff2017/000000000001.jpg",
]

image_processor = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.47853944, 0.4732864, 0.47434163],
        ),
    ]
)

images = []
for url in urls:
    image = Image.open(requests.get(url, stream=True).raw).convert("RGB")
    image = image_processor(image)
    images.append(image)

model_id = "docling-project/DocumentFigureClassifier-v2.5"
model = EfficientNetForImageClassification.from_pretrained(model_id)
model.eval()

labels = model.config.id2label
torch_images = torch.stack(images)

# 1. PyTorch Reference Inference
with torch.no_grad():
    torch_logits = model(torch_images).logits
    torch_probs = torch_logits.softmax(dim=1).cpu().numpy()

print("=== PyTorch Reference Top-3 Predictions ===")
for idx, probs_image in enumerate(torch_probs):
    preds = [(labels[i], float(prob)) for i, prob in enumerate(probs_image)]
    preds.sort(key=lambda t: t[1], reverse=True)
    print(f"Image {idx}: {preds[:3]}")

# 2. Convert PyTorch model to OpenVINO IR
ov_model_dir = Path("ov_dfc_v2.5")
ov_model_dir.mkdir(exist_ok=True)
ov_model_xml = ov_model_dir / "model.xml"

print(f"\nConverting {model_id} to OpenVINO IR...")
# Replace HuggingFace's AvgPool2d(1280, ceil_mode=True) with AdaptiveAvgPool2d((1, 1))
# so OpenVINO static shape validation succeeds for 7x7 feature maps across CPU/GPU/NPU.
model.efficientnet.pooler = torch.nn.AdaptiveAvgPool2d((1, 1))
example_input = torch.randn(1, 3, 224, 224)
ov_model = ov.convert_model(model, example_input=example_input)
ov.save_model(ov_model, ov_model_xml)
print(f"Saved OpenVINO model to {ov_model_xml}")

# 3. Accuracy & Performance Measurement across CPU, GPU, NPU
core = ov.Core()
available_devices = core.available_devices
print(f"Available OpenVINO devices: {available_devices}")

target_devices = ["CPU", "GPU", "NPU"]
np_images = torch_images.numpy()
num_warmup = 5
num_iters = 50


def softmax(x: np.ndarray) -> np.ndarray:
    e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e_x / e_x.sum(axis=-1, keepdims=True)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a_flat = a.flatten()
    b_flat = b.flatten()
    return float(np.dot(a_flat, b_flat) / (np.linalg.norm(a_flat) * np.linalg.norm(b_flat)))


results_summary = []

for device in target_devices:
    print(f"\n{'=' * 60}")
    print(f"Evaluating on Device: {device}")
    print(f"{'=' * 60}")
    if device not in available_devices:
        print(f"Device {device} is not available. Skipping.")
        continue

    # Load fresh model instance for reshaping
    model_ir = core.read_model(ov_model_xml)

    # NPU requires static shapes; set static shape [1, 3, 224, 224] for single-image inference
    # and also test batch [3, 3, 224, 224] or run per-image for consistent comparison across CPU/GPU/NPU.
    model_ir.reshape([1, 3, 224, 224])

    t0 = time.perf_counter()
    compiled_model = core.compile_model(model_ir, device)
    compile_time_ms = (time.perf_counter() - t0) * 1000.0
    infer_request = compiled_model.create_infer_request()

    # Accuracy Measurement (across all test images)
    ov_logits_list = []
    for i in range(len(np_images)):
        inp = np_images[i : i + 1]
        res = infer_request.infer([inp])
        logits = res[compiled_model.output(0)]
        ov_logits_list.append(logits)

    ov_logits = np.concatenate(ov_logits_list, axis=0)
    ov_probs = softmax(ov_logits)

    torch_logits_np = torch_logits.numpy()
    logits_max_diff = float(np.max(np.abs(torch_logits_np - ov_logits)))
    logits_mae = float(np.mean(np.abs(torch_logits_np - ov_logits)))
    probs_max_diff = float(np.max(np.abs(torch_probs - ov_probs)))
    probs_mae = float(np.mean(np.abs(torch_probs - ov_probs)))
    cos_sim = cosine_similarity(torch_logits_np, ov_logits)

    torch_top1 = np.argmax(torch_probs, axis=1)
    ov_top1 = np.argmax(ov_probs, axis=1)
    top1_match = float(np.mean(torch_top1 == ov_top1)) * 100.0

    print("Accuracy vs PyTorch:")
    print(f"  Top-1 Agreement : {top1_match:.2f}% ({np.sum(torch_top1 == ov_top1)}/{len(torch_top1)})")
    print(f"  Cosine Sim      : {cos_sim:.8f}")
    print(f"  Logits Max Diff : {logits_max_diff:.6e} | MAE: {logits_mae:.6e}")
    print(f"  Probs  Max Diff : {probs_max_diff:.6e} | MAE: {probs_mae:.6e}")

    for idx, probs_image in enumerate(ov_probs):
        preds = [(labels[i], float(prob)) for i, prob in enumerate(probs_image)]
        preds.sort(key=lambda t: t[1], reverse=True)
        print(f"  Image {idx} Top-3   : {preds[:3]}")

    # Performance Measurement (Single image [1, 3, 224, 224])
    single_input = np_images[0:1]
    for _ in range(num_warmup):
        infer_request.infer([single_input])

    latencies_ms = []
    for _ in range(num_iters):
        start = time.perf_counter()
        infer_request.infer([single_input])
        latencies_ms.append((time.perf_counter() - start) * 1000.0)

    latencies_np = np.array(latencies_ms)
    mean_ms = float(np.mean(latencies_np))
    median_ms = float(np.median(latencies_np))
    min_ms = float(np.min(latencies_np))
    p95_ms = float(np.percentile(latencies_np, 95))
    fps = 1000.0 / mean_ms

    print(f"\nPerformance (Batch=1, {num_iters} iterations, {num_warmup} warmup):")
    print(f"  Compile Time    : {compile_time_ms:.2f} ms")
    print(f"  Mean Latency    : {mean_ms:.2f} ms")
    print(f"  Median Latency  : {median_ms:.2f} ms")
    print(f"  Min Latency     : {min_ms:.2f} ms")
    print(f"  P95 Latency     : {p95_ms:.2f} ms")
    print(f"  Throughput      : {fps:.2f} FPS")

    results_summary.append(
        {
            "device": device,
            "top1_match": top1_match,
            "cos_sim": cos_sim,
            "logits_max_diff": logits_max_diff,
            "probs_max_diff": probs_max_diff,
            "compile_ms": compile_time_ms,
            "mean_ms": mean_ms,
            "median_ms": median_ms,
            "p95_ms": p95_ms,
            "fps": fps,
        }
    )

print(f"\n{'=' * 95}")
print("Summary Table (PyTorch vs OpenVINO across CPU / GPU / NPU)")
print(f"{'=' * 95}")
header = (
    f"{'Device':<8} | {'Top-1 (%)':<10} | {'Cosine Sim':<12} | "
    f"{'Max Prob Diff':<14} | {'Mean (ms)':<10} | {'Median (ms)':<12} | {'FPS':<10}"
)
print(header)
print("-" * len(header))
for r in results_summary:
    print(
        f"{r['device']:<8} | {r['top1_match']:<10.2f} | {r['cos_sim']:<12.8f} | "
        f"{r['probs_max_diff']:<14.6e} | {r['mean_ms']:<10.2f} | {r['median_ms']:<12.2f} | {r['fps']:<10.2f}"
    )
