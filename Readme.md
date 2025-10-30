# Embedding Model Evaluation (ACME)

- Purpose: compare 3 embedding models for retrieval on the ACME doc using Recall@3 and MRR@3.
- Setup: create `.env` with `OPENAI_API_KEY` and (optional) `COHERE_KEY`.
- Generate chunks: `python chunk.py --input "ACME Enterprise Platform.docx" --output chunks.json`
- Run eval: `python eval.py` (writes per-model files + `results/leaderboard_top3.json`).
- See `report.md` for a concise summary and conclusions.
# Sifthub-Assignment
