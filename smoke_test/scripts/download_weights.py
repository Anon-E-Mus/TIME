"""Download Hugging Face model repos into the local HF cache (HF_HOME), with sizes shown first.

For every repo: look up its file list and total size on the Hub, then (unless --dry-run) download it with
huggingface_hub.snapshot_download. A repo that does not exist, is gated, or fails to download is reported and the
loop continues; the exit status is 1 if any repo failed.

Usage: python download_weights.py [--dry-run] repo_id [repo_id ...]
"""
import argparse
import sys

from huggingface_hub import HfApi, snapshot_download


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("repos", nargs="+")
    ap.add_argument("--dry-run", action="store_true", help="only list the sizes, download nothing")
    a = ap.parse_args()

    api = HfApi()
    rows, failed = [], 0
    for repo in a.repos:
        try:
            info = api.model_info(repo, files_metadata=True)
            size = sum((s.size or 0) for s in (info.siblings or []))
            nfiles = len(info.siblings or [])
        except Exception as e:  # repo missing, gated, network
            print(f"[{repo}] NOT AVAILABLE: {type(e).__name__}: {str(e).splitlines()[0][:120]}", flush=True)
            rows.append((repo, "-", "NOT AVAILABLE"))
            failed += 1
            continue
        if a.dry_run:
            print(f"[{repo}] {nfiles} files, {human(size)}", flush=True)
            rows.append((repo, human(size), "dry-run"))
            continue
        print(f"[{repo}] downloading {nfiles} files, {human(size)} ...", flush=True)
        try:
            path = snapshot_download(repo)
            print(f"[{repo}] ok -> {path}", flush=True)
            rows.append((repo, human(size), "downloaded"))
        except Exception as e:
            print(f"[{repo}] DOWNLOAD FAILED: {type(e).__name__}: {str(e).splitlines()[0][:120]}", flush=True)
            rows.append((repo, human(size), "FAILED"))
            failed += 1

    print("\nsummary:")
    for repo, size, status in rows:
        print(f"  {repo:55} {size:>10}  {status}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
