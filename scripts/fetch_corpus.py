#!/usr/bin/env python3
"""FastAPI documentation corpus fetcher.

Downloads FastAPI documentation markdown files from the official GitHub
repository (``tiangolo/fastapi``) into the local ``data/corpus/`` directory.
This corpus is used as the source of truth for the RAG evaluation lab.
"""

import time
import logging
from pathlib import Path
from typing import Dict, List, Optional

import requests

logger: logging.Logger = logging.getLogger(__name__)

# Base URL for the raw FastAPI English documentation on GitHub.
FASTAPI_DOCS_BASE_URL: str = (
    "https://raw.githubusercontent.com/tiangolo/fastapi/master/docs/en/docs/"
)

# Request timeout (seconds) for a single fetch.
DEFAULT_TIMEOUT: int = 30

# Polite delay between consecutive requests (seconds).
REQUEST_DELAY: float = 0.15

# Key FastAPI documentation pages to fetch.
# These cover the core tutorial, advanced concepts, security and how-to
# material. Every path here corresponds to a real file in the repository.
KEY_DOCS_PAGES: List[str] = [
    # --- Root level / concepts ---
    "index.md",
    "async.md",
    "alternatives.md",
    "features.md",
    "python-types.md",
    "fastapi-cli.md",
    "environment-variables.md",
    "editor-support.md",
    # --- Tutorial: request handling ---
    "tutorial/index.md",
    "tutorial/first-steps.md",
    "tutorial/path-params.md",
    "tutorial/path-params-numeric-validations.md",
    "tutorial/query-params.md",
    "tutorial/query-params-str-validations.md",
    "tutorial/body.md",
    "tutorial/body-fields.md",
    "tutorial/body-multiple-params.md",
    "tutorial/body-nested-models.md",
    "tutorial/body-updates.md",
    "tutorial/request-forms.md",
    "tutorial/request-forms-and-files.md",
    "tutorial/request-files.md",
    "tutorial/cookie-params.md",
    "tutorial/header-params.md",
    "tutorial/response-model.md",
    "tutorial/response-status-code.md",
    "tutorial/extra-models.md",
    "tutorial/extra-data-types.md",
    "tutorial/schema-extra-example.md",
    # --- Tutorial: app lifecycle / behaviour ---
    "tutorial/middleware.md",
    "tutorial/cors.md",
    "tutorial/handling-errors.md",
    "tutorial/debugging.md",
    "tutorial/testing.md",
    "tutorial/sql-databases.md",
    "tutorial/background-tasks.md",
    "tutorial/metadata.md",
    "tutorial/encoder.md",
    "tutorial/static-files.md",
    "tutorial/frontend.md",
    "tutorial/bigger-applications.md",
    "tutorial/path-operation-configuration.md",
    "tutorial/stream-json-lines.md",
    "tutorial/server-sent-events.md",
    # --- Tutorial: security ---
    "tutorial/security/index.md",
    "tutorial/security/first-steps.md",
    "tutorial/security/simple-oauth2.md",
    "tutorial/security/get-current-user.md",
    "tutorial/security/oauth2-jwt.md",
    # --- Tutorial: dependencies ---
    "tutorial/dependencies/index.md",
    "tutorial/dependencies/sub-dependencies.md",
    "tutorial/dependencies/global-dependencies.md",
    "tutorial/dependencies/classes-as-dependencies.md",
    "tutorial/dependencies/dependencies-with-yield.md",
    "tutorial/dependencies/dependencies-in-path-operation-decorators.md",
    # --- Advanced ---
    "advanced/index.md",
    "advanced/advanced-dependencies.md",
    "advanced/advanced-python-types.md",
    "advanced/additional-responses.md",
    "advanced/additional-status-codes.md",
    "advanced/behind-a-proxy.md",
    "advanced/custom-response.md",
    "advanced/dataclasses.md",
    "advanced/events.md",
    "advanced/generate-clients.md",
    "advanced/json-base64-bytes.md",
    "advanced/middleware.md",
    "advanced/openapi-callbacks.md",
    "advanced/openapi-webhooks.md",
    "advanced/opentelemetry.md",
    "advanced/path-operation-advanced-configuration.md",
    "advanced/request-body-limits.md",
    "advanced/response-change-status-code.md",
    "advanced/response-cookies.md",
    "advanced/response-directly.md",
    "advanced/response-headers.md",
    "advanced/settings.md",
    "advanced/stream-data.md",
    "advanced/strict-content-type.md",
    "advanced/sub-applications.md",
    "advanced/templates.md",
    "advanced/testing-dependencies.md",
    "advanced/testing-events.md",
    "advanced/testing-websockets.md",
    "advanced/async-tests.md",
    "advanced/using-request-directly.md",
    "advanced/websockets.md",
    "advanced/wsgi.md",
    # --- Advanced: security ---
    "advanced/security/index.md",
    "advanced/security/http-basic-auth.md",
    "advanced/security/oauth2-scopes.md",
    # --- How-to ---
    "how-to/index.md",
    "how-to/authentication-error-status-code.md",
    "how-to/conditional-openapi.md",
    "how-to/configure-swagger-ui.md",
    "how-to/custom-docs-ui-assets.md",
    "how-to/custom-request-and-route.md",
    "how-to/extending-openapi.md",
    "how-to/general.md",
    "how-to/graphql.md",
    "how-to/migrate-from-pydantic-v1-to-pydantic-v2.md",
    "how-to/separate-openapi-schemas.md",
    "how-to/testing-database.md",
]


def ensure_directory_exists(directory: Path) -> None:
    """Ensure *directory* exists, creating it (and parents) if needed."""
    directory.mkdir(parents=True, exist_ok=True)
    logger.info("Ensured directory: %s", directory)


def fetch_markdown_file(url: str, timeout: int = DEFAULT_TIMEOUT) -> Optional[str]:
    """Fetch a single markdown file and return its text content.

    Returns ``None`` when the request fails or the body is empty, so the
    caller can skip that file without raising.
    """
    try:
        response: requests.Response = requests.get(url, timeout=timeout)
        response.raise_for_status()
    except requests.exceptions.Timeout:
        logger.error("Timeout fetching %s", url)
        return None
    except requests.exceptions.HTTPError as exc:
        # 404s are expected for stale page names; log less aggressively.
        status: int = exc.response.status_code if exc.response is not None else 0
        if status == 404:
            logger.warning("404 Not Found: %s", url)
        else:
            logger.error("HTTP %s fetching %s: %s", status, url, exc)
        return None
    except requests.exceptions.RequestException as exc:
        logger.error("Request failed for %s: %s", url, exc)
        return None

    content: str = response.text
    if not content.strip():
        logger.warning("Empty response body from %s", url)
        return None
    return content


def save_markdown_file(content: str, file_path: Path) -> bool:
    """Persist *content* to *file_path*, creating parent directories.

    Returns ``True`` on success, ``False`` otherwise.
    """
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
    skip_existing: bool = True,
) -> Dict[str, bool]:
    """Fetch every page in *pages* into *output_dir*.

    Args:
        base_url: URL prefix for the raw documentation files.
        pages: Relative markdown paths to download.
        output_dir: Destination directory.
        skip_existing: When True, already-downloaded files are not re-fetched.

    Returns:
        A mapping of page path -> success (bool).
    """
    ensure_directory_exists(output_dir)
    results: Dict[str, bool] = {}
    seen: set = set()

    # De-duplicate while preserving order.
    for page in pages:
        if page in seen:
            continue
        seen.add(page)

        url: str = f"{base_url}{page}"
        file_path: Path = output_dir / page

        if skip_existing and file_path.exists():
            logger.info("Already present, skipping: %s", file_path)
            results[page] = True
            continue

        content: Optional[str] = fetch_markdown_file(url)
        if content is None:
            results[page] = False
            continue

        results[page] = save_markdown_file(content, file_path)
        time.sleep(REQUEST_DELAY)

    return results


def generate_summary(results: Dict[str, bool]) -> str:
    """Build a human-readable summary of the fetch results."""
    total: int = len(results)
    successful: int = sum(1 for ok in results.values() if ok)
    failed: int = total - successful
    rate: float = (successful / total * 100.0) if total else 0.0

    lines: List[str] = [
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
    """Entry point: fetch the FastAPI corpus into ``data/corpus``."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    # Resolve the project root from this file (scripts/ -> project root).
    project_root: Path = Path(__file__).resolve().parent.parent
    output_dir: Path = project_root / "data" / "corpus"

    logger.info("Starting FastAPI corpus fetcher")
    logger.info("Base URL: %s", FASTAPI_DOCS_BASE_URL)
    logger.info("Output directory: %s", output_dir)
    logger.info("Unique pages to fetch: %d", len(set(KEY_DOCS_PAGES)))

    results: Dict[str, bool] = fetch_corpus(
        FASTAPI_DOCS_BASE_URL, KEY_DOCS_PAGES, output_dir
    )

    summary: str = generate_summary(results)
    logger.info("%s", summary)
    print(summary)

    # Persist a summary for later reference.
    summary_file: Path = output_dir / "fetch_summary.txt"
    try:
        summary_file.write_text(summary, encoding="utf-8")
        logger.info("Summary written to %s", summary_file)
    except OSError as exc:
        logger.error("Could not write summary file: %s", exc)

    all_ok: bool = all(results.values())
    if all_ok:
        logger.info("All requested pages fetched successfully.")
    else:
        logger.warning("Some pages could not be fetched; see summary above.")


if __name__ == "__main__":
    main()
