"""Downloads a data/ directory from a Hugging Face dataset repo 
   if the requested test_jsonl file doesn't already exist locally.
"""

from pathlib import Path


def ensure_data_downloaded(repo_id: str, test_jsonl: Path, data_dir: Path) -> None:
    """No-op if test_jsonl already exists locally (checked out directly, or
    downloaded by a previous run); otherwise pulls the whole repo_id dataset
    repo down into data_dir.

    Auth for a private dataset repo works exactly like huggingface_hub
    normally does -- set HF_TOKEN in your shell, or run `hf auth login`
    once. Nothing extra is needed here.
    """
    if test_jsonl.exists():
        return

    from huggingface_hub import snapshot_download

    print(f"{test_jsonl} not found -- downloading {repo_id!r} from Hugging Face Hub...")
    snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=data_dir)
    print(f"Downloaded to {data_dir}")
