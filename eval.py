from __future__ import annotations

import argparse
import json
import os
from typing import List, Dict, Any

import numpy as np

try:
    from openai import OpenAI
except Exception:
    raise SystemExit("openai package is required. Install with: pip install openai")
try:
    import cohere  # Cohere client
except Exception:
    cohere = None


RESULTS_DIR = "results"
CHUNKS_PATH = "chunks.json"
GROUND_TRUTH_PATH = "ground_truth.json"
K = 3


def _load_env_from_dotenv(dotenv_path: str = ".env") -> None:
    if "OPENAI_API_KEY" in os.environ:
        return
    if not os.path.exists(dotenv_path):
        return
    try:
        with open(dotenv_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" in line:
                    k, v = line.split("=", 1)
                    k = k.strip()
                    v = v.strip().strip('"').strip("'")
                    if k and v and k not in os.environ:
                        os.environ[k] = v
    except Exception:
        pass


def l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
    return mat / norms


def cosine_topk(qvecs: np.ndarray, dvecs: np.ndarray, k: int) -> np.ndarray:
    sims = qvecs @ dvecs.T  # [M, N]
    if k >= sims.shape[1]:
        return np.argsort(-sims, axis=1)
    part = np.argpartition(-sims, kth=k-1, axis=1)[:, :k]
    rows = np.arange(sims.shape[0])[:, None]
    ordered = part[np.arange(part.shape[0])[:, None], np.argsort(-sims[rows, part], axis=1)]
    return ordered


def embed_texts_openai(client: OpenAI, texts: List[str], model: str) -> np.ndarray:
    resp = client.embeddings.create(model=model, input=texts)
    vecs = [d.embedding for d in resp.data]
    return np.asarray(vecs, dtype=np.float32)


def embed_texts_cohere(client: "cohere.Client", texts: List[str], model: str) -> np.ndarray:
    # Use Cohere sample pattern provided: input_type='classification', truncate='NONE'
    resp = client.embed(model=model, texts=texts, input_type='classification', truncate='NONE')
    return np.asarray(resp.embeddings, dtype=np.float32)


def compute_metrics(top_ids: List[str], gt_ids: List[str], scores: Dict[str, float]) -> Dict[str, Any]:
    gt_set = list(dict.fromkeys(gt_ids))  # unique, keep order
    # Recall@K
    if gt_set:
        hits = len([cid for cid in top_ids if cid in gt_set])
        recall = hits / len(gt_set)
    else:
        recall = None
    # MRR@K
    mrr = 0.0
    for rank, cid in enumerate(top_ids, start=1):
        if cid in gt_set:
            mrr = 1.0 / rank
            break
    return {
        "recall@3": recall,
        "mrr@3": mrr,
    }


def _read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def aggregate_leaderboard(model_keys: List[str], k: int) -> None:
    """Aggregate per-model outputs into a single leaderboard JSON.

    Reads results/<model_key>_metrics_top{k}.json and
    results/<model_key>_top{k}.json for each model key that ran, and
    writes results/leaderboard_top{k}.json containing macro metrics and
    per-question metric judgments with top-k lists annotated with
    matched flags against ground truth.
    """
    # Load ground truth
    if not os.path.exists(GROUND_TRUTH_PATH):
        print("Ground truth not found; skipping leaderboard aggregation.")
        return
    gt = _read_json(GROUND_TRUTH_PATH)
    gt_map = {q["id"]: {"question": q.get("question", ""), "chunks": q.get("chunks", [])} for q in gt}
    # Preserve ground-truth question order
    gt_order = [q["id"] for q in gt]

    models_info: List[Dict[str, Any]] = []  # [{"key": str, "id": str, "macro": {...}, "per_q": {qid: metrics}, "topk": {qid: list}}]

    for key in model_keys:
        metrics_path = os.path.join(RESULTS_DIR, f"{key}_metrics_top{k}.json")
        topk_path = os.path.join(RESULTS_DIR, f"{key}_top{k}.json")
        if not (os.path.exists(metrics_path) and os.path.exists(topk_path)):
            # Skip silently if files do not exist for the model
            continue

        data = _read_json(metrics_path)
        summary = data.get("summary", {})
        # If a file was produced for a different k, skip
        if summary.get("k") not in (None, k):
            continue
        model_id = summary.get("model") or key

        macro = {"model": model_id}
        # Copy expected macro fields without overengineering
        for mkey in ("macro_recall@3", "macro_mrr@3"):
            if mkey in summary:
                macro[mkey] = summary[mkey]

        per_q_metrics = {}
        for pq in data.get("per_question", []):
            qid = pq.get("id")
            if not qid:
                continue
            per_q_metrics[qid] = {
                "recall@3": pq.get("recall@3"),
                "mrr@3": pq.get("mrr@3"),
            }

        topk = {}
        for row in _read_json(topk_path):
            qid = row.get("id")
            if not qid:
                continue
            topk[qid] = [{"chunk_id": d.get("chunk_id"), "score": d.get("score")} for d in row.get("top_k", [])]

        models_info.append({
            "key": key,
            "id": model_id,
            "macro": macro,
            "per_q": per_q_metrics,
            "topk": topk,
        })

    if not models_info:
        print("No model results found to aggregate; skipping leaderboard.")
        return

    # Assemble leaderboard JSON
    leaderboard = {
        "k": k,
        "models": [m["id"] for m in models_info],
        "macro": [m["macro"] for m in models_info],
        "per_question": [],
    }

    for qid in gt_order:
        q = gt_map.get(qid, {})
        gt_ids = q.get("chunks", [])
        q_entry = {
            "id": qid,
            "question": q.get("question", ""),
            "ground_truth_chunk_ids": gt_ids,
            "models": [],
        }
        gt_set = set(gt_ids)
        for m in models_info:
            pqm = m["per_q"].get(qid)
            tk = m["topk"].get(qid, [])
            # Annotate matches
            annotated_topk = [
                {"chunk_id": d.get("chunk_id"), "score": d.get("score"), "matched": (d.get("chunk_id") in gt_set)}
                for d in tk
            ]
            q_entry["models"].append({
                "model": m["id"],
                "metrics": pqm if pqm is not None else {},
                "top_k": annotated_topk,
            })

        leaderboard["per_question"].append(q_entry)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, f"leaderboard_top{k}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(leaderboard, f, ensure_ascii=False, indent=2)
    print(f"Wrote {out_path}")


def run_openai_model(model_key: str, model_id: str, chunks: list[dict], questions: list[tuple[str, str, list[str]]]) -> None:
    print(f"Evaluating {model_key} ...")
    client = OpenAI()
    chunk_ids = [c["id"] for c in chunks]
    chunk_texts = [(c.get("text") or "").strip() for c in chunks]
    q_texts = [q for _, q, _ in questions]

    dvecs = embed_texts_openai(client, chunk_texts, model_id)
    qvecs = embed_texts_openai(client, q_texts, model_id)
    dvecs_n, qvecs_n = l2_normalize(dvecs), l2_normalize(qvecs)

    sims = qvecs_n @ dvecs_n.T  # [M, N]
    top_idx = cosine_topk(qvecs_n, dvecs_n, K)

    # Build outputs
    topk_results = []
    per_question_metrics = []

    for i, (qid, qtext, gt_ids) in enumerate(questions):
        row_idx = top_idx[i]
        row_idx = row_idx[np.argsort(-sims[i, row_idx])]
        picks = row_idx[:K]
        top_ids = [chunk_ids[j] for j in picks]
        top_scores = [float(sims[i, j]) for j in picks]
        score_map = {cid: sc for cid, sc in zip(top_ids, top_scores)}

        topk_results.append({
            "id": qid,
            "question": qtext,
            "top_k": [{"chunk_id": cid, "score": score} for cid, score in zip(top_ids, top_scores)],
            "model": model_id,
            "k": K,
        })

        m = compute_metrics(top_ids, gt_ids, score_map)
        per_question_metrics.append({
            "id": qid,
            "question": qtext,
            **m,
        })

    def _mean(xs: List[float]) -> float:
        xs = [x for x in xs if x is not None]
        return float(sum(xs) / len(xs)) if xs else None

    summary = {
        "model": model_id,
        "k": K,
        "macro_recall@3": _mean([m["recall@3"] for m in per_question_metrics]),
        "macro_mrr@3": _mean([m["mrr@3"] for m in per_question_metrics]),
        "count_questions": len(per_question_metrics),
    }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, f"{model_key}_top3.json"), "w", encoding="utf-8") as f:
        json.dump(topk_results, f, ensure_ascii=False, indent=2)
    with open(os.path.join(RESULTS_DIR, f"{model_key}_metrics_top3.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "per_question": per_question_metrics}, f, ensure_ascii=False, indent=2)

    print(f"Wrote results/{model_key}_top3.json and results/{model_key}_metrics_top3.json")


def run_cohere_model(model_key: str, model_id: str, chunks: list[dict], questions: list[tuple[str, str, list[str]]]) -> None:
    if cohere is None:
        print("Skipping Cohere model: 'cohere' package not installed")
        return
    api_key = os.environ.get("COHERE_KEY")
    if not api_key:
        print("Skipping Cohere model: COHERE_KEY not found in environment/.env")
        return
    print(f"Evaluating {model_key} ...")
    client = cohere.Client(api_key)
    chunk_ids = [c["id"] for c in chunks]
    chunk_texts = [(c.get("text") or "").strip() for c in chunks]
    q_texts = [q for _, q, _ in questions]

    dvecs = embed_texts_cohere(client, chunk_texts, model_id)
    qvecs = embed_texts_cohere(client, q_texts, model_id)
    dvecs_n, qvecs_n = l2_normalize(dvecs), l2_normalize(qvecs)

    sims = qvecs_n @ dvecs_n.T
    top_idx = cosine_topk(qvecs_n, dvecs_n, K)

    topk_results = []
    per_question_metrics = []

    for i, (qid, qtext, gt_ids) in enumerate(questions):
        row_idx = top_idx[i]
        row_idx = row_idx[np.argsort(-sims[i, row_idx])]
        picks = row_idx[:K]
        top_ids = [chunk_ids[j] for j in picks]
        top_scores = [float(sims[i, j]) for j in picks]
        score_map = {cid: sc for cid, sc in zip(top_ids, top_scores)}

        topk_results.append({
            "id": qid,
            "question": qtext,
            "top_k": [{"chunk_id": cid, "score": score} for cid, score in zip(top_ids, top_scores)],
            "model": model_id,
            "k": K,
        })

        m = compute_metrics(top_ids, gt_ids, score_map)
        per_question_metrics.append({
            "id": qid,
            "question": qtext,
            **m,
        })

    def _mean(xs: List[float]) -> float:
        xs = [x for x in xs if x is not None]
        return float(sum(xs) / len(xs)) if xs else None

    summary = {
        "model": model_id,
        "k": K,
        "macro_recall@3": _mean([m["recall@3"] for m in per_question_metrics]),
        "macro_mrr@3": _mean([m["mrr@3"] for m in per_question_metrics]),
        "count_questions": len(per_question_metrics),
    }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, f"{model_key}_top3.json"), "w", encoding="utf-8") as f:
        json.dump(topk_results, f, ensure_ascii=False, indent=2)
    with open(os.path.join(RESULTS_DIR, f"{model_key}_metrics_top3.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "per_question": per_question_metrics}, f, ensure_ascii=False, indent=2)

    print(f"Wrote results/{model_key}_top3.json and results/{model_key}_metrics_top3.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate multiple embedding models (top-3 retrieval)")
    parser.add_argument("--models", default="openai_te3_large,openai_te3_small,cohere_en_v3",
                        help="Comma-separated model keys to run")
    args = parser.parse_args()

    _load_env_from_dotenv()

    # Load data
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    with open(GROUND_TRUTH_PATH, "r", encoding="utf-8") as f:
        gt = json.load(f)
    questions = [(q["id"], (q.get("question") or "").strip(), q.get("chunks", [])) for q in gt]

    # Model registry
    registry = {
        "openai_te3_large": (run_openai_model, "text-embedding-3-large"),
        "openai_te3_small": (run_openai_model, "text-embedding-3-small"),
        "cohere_en_v3": (run_cohere_model, "embed-v4.0"),
    }

    to_run = [m.strip() for m in args.models.split(",") if m.strip()]
    for key in to_run:
        impl = registry.get(key)
        if not impl:
            print(f"Skipping unknown model key: {key}")
            continue
        fn, model_id = impl
        if fn is None or model_id is None:
            print(f"Skipping placeholder model: {key}")
            continue
        fn(key, model_id, chunks, questions)

    # Aggregate leaderboard across the models that were run
    aggregate_leaderboard(to_run, K)


if __name__ == "__main__":
    main()
