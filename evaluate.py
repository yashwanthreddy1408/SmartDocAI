"""Reproducible small synthetic evaluation of retrieval and cited answers."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import pymupdf

from smartdocai.ollama_api import chat, installed_models
from smartdocai.retrieval import DocumentStore


ROOT = Path(__file__).parent
PAGES = {
    "actuator_manual.pdf": [
        "Actuator inspection procedure. Check the housing for cracks and the mounting bolts for torque marks. The inspection interval is every 200 flight hours.",
        "Actuator lubrication procedure. Apply approved grease to the hinge bearing after cleaning the surface. The approved grease is type AG-7.",
        "Actuator electrical test. Isolate the 28-volt supply and verify zero voltage with a calibrated meter before testing. Do not energize during inspection.",
    ],
    "sensor_manual.pdf": [
        "Pressure sensor specifications. The operating range is 0 to 300 psi. Warm the sensor for 15 minutes before calibration.",
        "Pressure sensor calibration. Apply 0 psi and 300 psi reference points. Record zero and span errors in the maintenance log.",
        "Pressure sensor troubleshooting. For out-of-range readings, inspect connector pins and replace damaged seals. Record the unit serial number.",
    ],
}


def synthetic_pdf(pages: list[str]) -> bytes:
    pdf = pymupdf.open()
    for text in pages:
        page = pdf.new_page()
        page.insert_textbox(pymupdf.Rect(72, 72, 520, 700), text, fontsize=12)
    data = pdf.tobytes()
    pdf.close()
    return data


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int((len(ordered) - 1) * fraction + 0.5)))
    return round(ordered[index], 1)


def run(retrieval_only: bool, model: str | None) -> dict[str, object]:
    cases = json.loads((ROOT / "evaluation/cases.json").read_text())
    store = DocumentStore(ROOT / "data/evaluation")
    doc_ids = {
        filename: str(store.ingest_pdf(synthetic_pdf(pages), filename)["id"])
        for filename, pages in PAGES.items()
    }
    if not retrieval_only:
        available = installed_models()
        model = model or next((name for name in available if name.startswith("llama3.2:")), available[0] if available else None)
        if model not in available:
            raise RuntimeError("Install a local generation model or pass --retrieval-only")

    recall5 = recall10 = reciprocal_sum = cited = correct = abstained = errors = 0
    answerable = sum(case["document"] is not None for case in cases)
    unanswerable = len(cases) - answerable
    latencies: list[float] = []
    details: list[dict[str, object]] = []
    for case in cases:
        started = perf_counter()
        try:
            results = store.search(case["question"], list(doc_ids.values()), limit=10)
            gold = lambda item: case["document"] is not None and item["doc_id"] == doc_ids[case["document"]] and item["page"] == case["page"]
            ranks = [rank for rank, item in enumerate(results, 1) if gold(item)]
            if ranks:
                reciprocal_sum += 1 / ranks[0]
                recall5 += ranks[0] <= 5
                recall10 += ranks[0] <= 10
            detail: dict[str, object] = {
                "question": case["question"],
                "gold_rank": ranks[0] if ranks else None,
                "top_pages": [f"{item['filename']}:{item['page']}" for item in results[:4]],
            }
            if not retrieval_only and model:
                sources = results[:4]
                answer = chat(model, case["question"], sources, [])
                citation_ok = any(f"[{index}]" in answer and gold(item) for index, item in enumerate(sources, 1))
                answer_ok = case["reference_answer"].lower() in answer.lower() if case["reference_answer"] else None
                if case["document"] is not None:
                    cited += citation_ok
                    correct += bool(answer_ok)
                else:
                    abstained += answer == "I cannot find enough evidence in the selected documents."
                detail.update({"answer": answer, "cited_gold_page": citation_ok, "exact_phrase_match": answer_ok})
            details.append(detail)
        except Exception as exc:
            errors += 1
            print(f"ERROR {case['question']}: {exc}")
        latencies.append((perf_counter() - started) * 1000)

    size = len(cases)
    return {
        "dataset": "Ten synthetic questions (eight answerable, two unanswerable) over two generated three-page PDF manuals",
        "dataset_size": size,
        "model": model if not retrieval_only else None,
        "recall_at_5": round(recall5 / answerable, 3),
        "recall_at_10": round(recall10 / answerable, 3),
        "mrr": round(reciprocal_sum / answerable, 3),
        "citation_support": None if retrieval_only else round(cited / answerable, 3),
        "answer_correctness_exact_phrase": None if retrieval_only else round(correct / answerable, 3),
        "abstention_accuracy": None if retrieval_only else round(abstained / unanswerable, 3),
        "p50_latency_ms": round(median(latencies), 1),
        "p95_latency_ms": percentile(latencies, 0.95),
        "error_rate": round(errors / size, 3),
        "cases": details,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--model", help="An already installed Ollama generation model")
    options = parser.parse_args()
    print(json.dumps(run(options.retrieval_only, options.model), indent=2))
