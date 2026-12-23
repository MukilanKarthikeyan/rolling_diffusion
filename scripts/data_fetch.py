"""Stage 0.5: fetch metadata + parquet (no videos) for the open public bimanual datasets.

Gated sets (WorldEngine WEB-Dataset, RoboCOIN) need a Hugging Face login that has accepted their
terms; they are skipped unless a token is available.
"""
import os, sys, json
from huggingface_hub import HfApi, snapshot_download

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "hf")
api = HfApi()
repos = ["allenai/MolmoAct2-BimanualYAM-Dataset",
         "Posttraining-RFM-RSS2026/Challenge-phase1-dataset",
         "Posttraining-RFM-RSS2026/Challenge-phase2-rollouts-dataset"]
for q in ("aloha_sim", "aloha_static", "aloha_mobile"):
    repos += sorted(d.id for d in api.list_datasets(author="lerobot", search=q, limit=200) if not d.id.endswith("_image"))
if len(sys.argv) > 1:
    repos = sys.argv[1:]
for rid in repos:
    try:
        p = snapshot_download(rid, repo_type="dataset", local_dir=os.path.join(ROOT, rid),
                              allow_patterns=["*.parquet", "*.json", "*.jsonl", "README.md"], max_workers=8)
        n = sum(len(f) for _, _, f in os.walk(p))
        print("ok", rid, n, "files", flush=True)
    except Exception as e:
        print("FAIL", rid, type(e).__name__, str(e)[:200], flush=True)
