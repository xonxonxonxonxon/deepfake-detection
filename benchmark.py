"""
Benchmark the deepfake detector against labelled validation sets.

Usage:
    python benchmark.py [--dir data/val] [--csv report.csv]

The script logs per-image results to stderr and prints a final summary.
The 5-tuple return value from ``detect_faces_and_analyze`` is unpacked
as (annotated_img, face_count, face_results, quality_warnings, metadata).
"""

from __future__ import annotations

import csv
import os
import sys
import time

import numpy as np

# Suppress noisy TF / oneDNN logs
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

# Limit worker threads
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detector import detect_faces_and_analyze

TEST_DIR = "data/val"
CSV_OUT = None

# Parse CLI
for i, arg in enumerate(sys.argv):
    if arg == "--dir" and i + 1 < len(sys.argv):
        TEST_DIR = sys.argv[i + 1]
    if arg == "--csv" and i + 1 < len(sys.argv):
        CSV_OUT = sys.argv[i + 1]

results = {
    "real": {"correct": 0, "total": 0, "confidences": [], "details": []},
    "fake": {"correct": 0, "total": 0, "confidences": [], "details": []},
}
errors = []

for label_name in ["real", "fake"]:
    class_dir = os.path.join(TEST_DIR, label_name)
    if not os.path.isdir(class_dir):
        print(f"  SKIP: {class_dir} not found")
        continue
    files = sorted(
        f for f in os.listdir(class_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".avif"))
    )
    print(f"\n{'='*60}")
    print(f"Testing {len(files)} {label_name.upper()} images…")
    print(f"{'='*60}")

    for i, fname in enumerate(files):
        path = os.path.join(class_dir, fname)
        try:
            t0 = time.time()
            # ── Unpack 5 values ─────────────────────────────────────
            annotated_img, face_count, face_results, quality_warnings, metadata = \
                detect_faces_and_analyze(path)
            elapsed = time.time() - t0

            if face_count == 0 or not face_results:
                results[label_name]["total"] += 1
                results[label_name]["details"].append({
                    "file": fname, "verdict": "No Face", "confidence": 0.0,
                    "faces": 0, "correct": False, "time": elapsed,
                    "tier": "", "tta": False,
                })
                print(f"  [{i+1:3d}/{len(files)}] ! {fname[:30]:30s} -> NO FACE DETECTED [{elapsed:.1f}s]")
                continue

            r = face_results[0]
            verdict = r.get("label", "Unknown")
            confidence = r.get("confidence", 0.0)
            tier = r.get("tier", "")
            tta = r.get("tta_used", False)

            expected = "Fake" if label_name == "fake" else "Real"
            correct = verdict.lower() == expected.lower()

            results[label_name]["total"] += 1
            results[label_name]["confidences"].append(confidence)
            results[label_name]["details"].append({
                "file": fname, "verdict": verdict, "confidence": confidence,
                "faces": face_count, "correct": correct, "time": elapsed,
                "tier": tier, "tta": tta,
            })
            if correct:
                results[label_name]["correct"] += 1

            marker = "+" if correct else "x"
            conf_str = f"{confidence:5.1f}%"
            extra = f" [{tier}]" if tier else ""
            extra += " [TTA]" if tta else ""
            extra += f" [cached]" if metadata.get("cached") else ""

            if (i + 1) % 10 == 0 or i == 0 or not correct:
                print(f"  [{i+1:3d}/{len(files)}] {marker} {fname[:30]:30s} "
                      f"-> {verdict:6s} ({conf_str}){extra} [{face_count} face(s)] [{elapsed:.1f}s]")
            else:
                print(f"  [{i+1:3d}/{len(files)}] {marker} {fname[:30]:30s} -> {verdict:6s} ({conf_str}){extra}", end="\r")

        except Exception as e:
            errors.append((fname, str(e)))
            print(f"  [{i+1:3d}/{len(files)}] ERROR {fname}: {e}")

# ── Print summary ──────────────────────────────────────────────────────
print(f"\n\n{'='*60}")
print(f"            BENCHMARK RESULTS")
print(f"{'='*60}")

for label_name in ["real", "fake"]:
    r = results[label_name]
    acc = r["correct"] / r["total"] * 100 if r["total"] else 0
    avg_conf = np.mean(r["confidences"]) if r["confidences"] else 0
    print(f"\n  {label_name.upper():6s}: {r['correct']:3d}/{r['total']:3d} correct = {acc:5.1f}%")
    print(f"           Avg confidence: {avg_conf:.1f}%")

    wrong = [d for d in r["details"] if not d["correct"]]
    if wrong:
        print(f"  Misclassifications ({len(wrong)}):")
        for d in wrong[:15]:
            extra = f" [{d['tier']}]" if d["tier"] else ""
            print(f"    x {d['file']:30s} -> {d['verdict']:10s} ({d['confidence']:5.1f}%){extra}")
        if len(wrong) > 15:
            print(f"    ... and {len(wrong)-15} more")

overall_correct = results["real"]["correct"] + results["fake"]["correct"]
overall_total = results["real"]["total"] + results["fake"]["total"]
overall_acc = overall_correct / overall_total * 100 if overall_total else 0

print(f"\n  {'-'*40}")
print(f"  OVERALL : {overall_correct:3d}/{overall_total:3d} = {overall_acc:5.1f}%")

if errors:
    print(f"\n  Errors: {len(errors)}")
    for fname, err in errors[:5]:
        print(f"    {fname}: {err}")

total_time = sum(d["time"] for r in results.values() for d in r["details"])
avg_time = total_time / max(1, sum(r["total"] for r in results.values()))
print(f"\n  Avg time per image: {avg_time:.1f}s")
print(f"  Total time: {total_time:.0f}s")
print(f"{'='*60}")

# ── Export CSV if requested ────────────────────────────────────────────
if CSV_OUT:
    with open(CSV_OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "expected", "verdict", "confidence", "faces", "correct", "time_s", "tier", "tta"])
        for label_name in ["real", "fake"]:
            expected = "Fake" if label_name == "fake" else "Real"
            for d in results[label_name]["details"]:
                w.writerow([
                    d["file"], expected, d["verdict"], f"{d['confidence']:.1f}",
                    d["faces"], d["correct"], f"{d['time']:.1f}",
                    d["tier"], d["tta"],
                ])
    print(f"\nCSV report written to {CSV_OUT}")
