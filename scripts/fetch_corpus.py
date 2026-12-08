#!/usr/bin/env python3
"""FastAPI documentation corpus fetcher.

Discovers ALL English documentation markdown files under
``docs/en/docs/`` in the official ``tiangolo/fastapi`` repository (via the
GitHub Git Trees API) and downloads them into ``data/corpus/``.

No translations are fetched (only ``docs/en/docs/``), and there is no
hardcoded page list, so newly added docs are picked up automatically.
"""

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional

import requests

logger: logging.Logger = logging.getLogger(__name__)

# Base URL for the raw FastAPI English documentation on GitHub.
FASTAPI_DOCS_BASE_URL: str = (
    "https://raw.githubusercontent.com/tiangolo/fastapi/master/docs/en/docs/"
)

# GitHub Git Trees API to discover every file under docs/en/docs/.
GIT_TREE_API: str = (
    "https://api.github.com/repos/tiangolo/fastapi/git/trees/master?recursive=1"
)

# Only this path prefix is considered (English docs, no translations).
DOCS_PREFIX: str = "docs/en/docs/"

DEFAULT_TIMEOUT: int = 30
REQUEST_DELAY: float = 0.15


class CorpusFetchError(RuntimeError):
    """Raised when the upstream file list cannot be discovered."""


def discover_doc_pages(timeout: int = DEFAULT_TIMEOUT) -> List[str]:
    """Return every ``.md`` path under ``docs/en/docs/`` in the repo.

    Uses the GitHub Git Trees API so the full set of docs is fetched
    dynamically. Returned paths are relative to ``DOCS_PREFIX``.
    """
    try:
        resp = requests.get(GIT_TREE_API, timeout=timeout)
        resp.raise_for_status()
    except requests.exceptions.RequestException as exc:
        raise CorpusFetchError(f"Failed to query GitHub tree API: {exc}") from exc

    payload = resp.json()
    tree = payload.get("tree", [])
    if not tree:
        raise CorpusFetchError("GitHub tree API returned no entries")

    pages: List[str] = []
    for item in tree:
        path = item.get("path", "")
        if item.get("type") != "blob":
            continue
        if path.startswith(DOCS_PREFIX) and path.endswith(".md"):
            pages.append(path[len(DOCS_PREFIX):])

    return sorted(set(pages))


def fetch_markdown_file(url: str, timeout: int = DEFAULT_TIMEOUT) -> Optional[str]:
    """Fetch a single markdown file; return None on failure/empty body."""
    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
    except requests.exceptions.Timeout:
        logger.error("Timeout fetching %s", url)
        return None
    except requests.exceptions.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else 0
        logger.warning("HTTP %s fetching %s", status, url)
        return None
    except requests.exceptions.RequestException as exc:
        logger.error("Request failed for %s: %s", url, exc)
        return None

    content = response.text
    if not content.strip():
        logger.warning("Empty response body from %s", url)
        return None
    return content


def save_markdown_file(content: str, file_path: Path) -> bool:
    """Persist content to file_path."""
    try:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content, encoding="utf-8")
        return True
    except OSError as exc:
        logger.error("Could not write %s: %s", file_path, exc)
        return False


def fetch_corpus(
    base_url: str,
    pages: List[str],
    output_dir: Path,
    skip_existing: bool = False,
) -> Dict[str, bool]:
    """Fetch every page into output_dir; return path -> success map."""
    output_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, bool] = {}

    for i, page in enumerate(pages, start=1):
        url = f"{base_url}{page}"
        file_path = output_dir / page

        if skip_existing and file_path.exists():
            results[page] = True
            continue

        content = fetch_markdown_file(url)
        if content is None:
            results[page] = False
            continue

        results[page] = save_markdown_file(content, file_path)
        logger.info("[%d/%d] fetched %s", i, len(pages), page)
        time.sleep(REQUEST_DELAY)

    return results


def generate_summary(results: Dict[str, bool]) -> str:
    total = len(results)
    successful = sum(1 for ok in results.values() if ok)
    failed = total - successful
    rate = (successful / total * 100.0) if total else 0.0
    lines = [
        "=== Corpus Fetch Summary ===",
        f"Total pages attempted: {total}",
        f"Successfully fetched: {successful}",
        f"Failed to fetch: {failed}",
        f"Success rate: {rate:.1f}%",
    ]
    if failed:
        lines.append("")
        lines.append("Failed pages:")
        for page, ok in results.items():
            if not ok:
                lines.append(f"  - {page}")
    return "\n".join(lines) + "\n"


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s - %(levelname)s - %(message)s")

    project_root = Path(__file__).resolve().parent.parent
    output_dir = project_root / "data" / "corpus"

    logger.info("Discovering all docs/en/docs/ markdown files ...")
    pages = discover_doc_pages()
    logger.info("Discovered %d English doc pages", len(pages))

    results = fetch_corpus(FASTAPI_DOCS_BASE_URL, pages, output_dir)

    summary = generate_summary(results)
    print(summary)

    summary_file = output_dir / "fetch_summary.txt"
    summary_file.write_text(summary, encoding="utf-8")

    md_on_disk = len(list(output_dir.rglob("*.md")))
    print(f"Markdown files on disk: {md_on_disk}")


if __name__ == "__main__":
    main()