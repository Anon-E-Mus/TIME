"""Download Hugging Face model repos into the local HF cache (HF_HOME), skipping what is already there.

For every repo: look up its files and sizes on the Hub, check each file against the local cache, then
  * every file cached  -> reported as "already present", nothing is downloaded;
  * some files missing -> only the missing files are fetched (snapshot_download never re-transfers cached files).
A repo that does not exist, is gated, or fails to download is reported and the loop continues; the exit status is 1 if any
repo failed.  --dry-run only reports what is present and what would be downloaded.

Usage: python download_weights.py [--dry-run] repo_id [repo_id ...]
"""
import argparse
import sys

from huggingface_hub import HfApi, snapshot_download, try_to_load_from_cache


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{int(n)} B" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("repos", nargs="+")
    ap.add_argument("--dry-run", action="store_true", help="only report what is present / would be downloaded")
    a = ap.parse_args()

    api = HfApi()
    rows, failed = [], 0
    for repo in a.repos:
        try:
            info = api.model_info(repo, files_metadata=True)
        except Exception as e:  # repo missing, gated, network
            print(f"[{repo}] NOT AVAILABLE: {type(e).__name__}: {str(e).splitlines()[0][:120]}", flush=True)
            rows.append((repo, "-", "NOT AVAILABLE"))
            failed += 1
            continue
        files = info.siblings or []
        total = sum(s.size or 0 for s in files)
        # a file counts as present when the cache holds it for the repo's current revision
        missing = [s for s in files if not isinstance(try_to_load_from_cache(repo, s.rfilename, revision=info.sha), str)]
        miss_size = sum(s.size or 0 for s in missing)

        if not missing:
            print(f"[{repo}] already present ({len(files)} files, {human(total)}) - skipped", flush=True)
            rows.append((repo, human(total), "already present"))
            continue
        part = f"{len(missing)} of {len(files)} files missing, {human(miss_size)} to fetch"
        if a.dry_run:
            print(f"[{repo}] would download: {part}", flush=True)
            rows.append((repo, human(miss_size), "would download"))
            continue
        print(f"[{repo}] downloading {part} ...", flush=True)
        try:
            path = snapshot_download(repo, revision=info.sha)
            print(f"[{repo}] ok -> {path}", flush=True)
            rows.append((repo, human(miss_size), "downloaded"))
        except Exception as e:
            print(f"[{repo}] DOWNLOAD FAILED: {type(e).__name__}: {str(e).splitlines()[0][:120]}", flush=True)
            rows.append((repo, human(miss_size), "FAILED"))
            failed += 1

    print("\nsummary:")
    for repo, size, status in rows:
        print(f"  {repo:55} {size:>10}  {status}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
