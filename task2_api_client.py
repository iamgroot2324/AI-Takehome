"""Part 2 - Fetch posts from a public REST API and turn them into documents.

The script downloads posts from JSONPlaceholder, keeps the first five and
converts each one into a small "document" dictionary - the kind of record a
RAG pipeline would later embed and store:

    {"doc_id": 1, "title": "...", "content": "...", "word_count": 23}

If anything goes wrong (timeout, no network, HTTP error, invalid JSON or an
unexpected response structure), the error is logged and two mock documents
with the same structure are returned instead, so the program never crashes.

Usage:
    python task2_api_client.py
    python task2_api_client.py --url https://jsonplaceholder.typicode.com/invalid-endpoint
    python task2_api_client.py --timeout 0.001
"""

import argparse
import logging
import textwrap
from typing import Any

import requests

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DEFAULT_API_URL = "https://jsonplaceholder.typicode.com/posts"
REQUEST_TIMEOUT_SECONDS = 10
MAX_POSTS = 5
REQUIRED_POST_FIELDS = ("id", "title", "body")

# Raw mock posts used when the API cannot be reached. They go through the
# same transform_post() function as real posts, so the structure always
# matches. Negative IDs can never clash with real post IDs (1, 2, 3, ...).
FALLBACK_POSTS: list[dict[str, Any]] = [
    {
        "id": -1,
        "title": "Fallback document 1",
        "body": (
            "The live API could not be reached.\n"
            "This placeholder document keeps the pipeline running."
        ),
    },
    {
        "id": -2,
        "title": "Fallback document 2",
        "body": (
            "Mock data is returned so that later steps still receive\n"
            "documents with the expected structure."
        ),
    },
]


# ---------------------------------------------------------------------------
# Transformation
# ---------------------------------------------------------------------------
def transform_post(post: dict[str, Any]) -> dict[str, Any]:
    """Convert one raw API post into the document structure.

    Args:
        post: A post as returned by the API, for example
            {"userId": 1, "id": 1, "title": "...", "body": "..."}.

    Returns:
        {"doc_id": ..., "title": ..., "content": ..., "word_count": ...}

    Raises:
        ValueError: If the post is not a dictionary, is missing a required
            field, or its title/body are not strings.
    """
    if not isinstance(post, dict):
        raise ValueError(f"Expected each post to be a JSON object, got {type(post).__name__}.")

    missing_fields = [field for field in REQUIRED_POST_FIELDS if field not in post]
    if missing_fields:
        raise ValueError(f"Post is missing required field(s): {', '.join(missing_fields)}.")

    if not isinstance(post["title"], str) or not isinstance(post["body"], str):
        raise ValueError(f"Post {post['id']} has a title or body that is not text.")

    return {
        "doc_id": post["id"],
        "title": post["title"].strip(),
        "content": post["body"].replace("\n", " ").strip(),
        "word_count": len(post["body"].split()),
    }


def parse_posts(data: Any, limit: int = MAX_POSTS) -> list[dict[str, Any]]:
    """Check the decoded JSON and transform the first `limit` posts.

    Raises:
        ValueError: If the data is not a non-empty list of valid posts.
    """
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list of posts, got {type(data).__name__}.")
    if not data:
        raise ValueError("The API returned an empty list of posts.")
    return [transform_post(post) for post in data[:limit]]


def get_fallback_documents() -> list[dict[str, Any]]:
    """Return two mock documents with exactly the same structure as real ones."""
    return [transform_post(post) for post in FALLBACK_POSTS]


# ---------------------------------------------------------------------------
# API call
# ---------------------------------------------------------------------------
def fetch_posts(
    url: str = DEFAULT_API_URL,
    timeout: float = REQUEST_TIMEOUT_SECONDS,
) -> list[dict[str, Any]]:
    """Fetch posts from the API and return the first five as documents.

    This function never raises: if the request or the response is bad, the
    problem is logged and get_fallback_documents() is returned instead.

    Args:
        url: The API endpoint. Pass a broken URL to test the error handling.
        timeout: Seconds to wait for the server before giving up (default 10).

    Returns:
        Up to five transformed documents, or the two fallback documents.
    """
    logger.info("Starting GET request to %s (timeout: %ss)", url, timeout)

    # The order of the except blocks matters: specific errors must come before
    # general ones, because Python uses the FIRST block that matches.
    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()  # turns 4xx / 5xx status codes into HTTPError
        documents = parse_posts(response.json())
        logger.info(
            "Request succeeded (HTTP %d). Transformed %d posts into documents.",
            response.status_code,
            len(documents),
        )
        return documents
    except requests.exceptions.Timeout:
        logger.error("Request timed out after %s seconds.", timeout)
    except requests.exceptions.ConnectionError as error:
        logger.error("Connection failed (no internet or unknown host): %s", error)
    except requests.exceptions.HTTPError as error:
        logger.error("HTTP error from server: %s", error)
    except requests.exceptions.JSONDecodeError as error:
        logger.error("Response is not valid JSON: %s", error)
    except requests.exceptions.RequestException as error:
        logger.error("Request failed: %s", error)
    except ValueError as error:
        logger.error("Unexpected response structure: %s", error)

    fallback_documents = get_fallback_documents()
    logger.warning("Using fallback data: returning %d mock documents.", len(fallback_documents))
    return fallback_documents


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the optional --url and --timeout command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Fetch posts from a REST API and convert them into documents."
    )
    parser.add_argument(
        "--url",
        default=DEFAULT_API_URL,
        help=f"API endpoint to call (default: {DEFAULT_API_URL})",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=REQUEST_TIMEOUT_SECONDS,
        help=f"seconds to wait for a response (default: {REQUEST_TIMEOUT_SECONDS})",
    )
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("--timeout must be greater than 0")
    return args


def print_documents(documents: list[dict[str, Any]]) -> None:
    """Print the documents in a readable, labelled format."""
    divider = "=" * 72
    print(divider)
    print(f"RETRIEVED {len(documents)} DOCUMENTS")
    print(divider)
    for document in documents:
        print(f"doc_id     : {document['doc_id']}")
        print(f"title      : {document['title']}")
        print(f"word_count : {document['word_count']}")
        # textwrap.fill() breaks the long content into lines of at most 72 characters.
        print(
            textwrap.fill(
                document["content"],
                width=72,
                initial_indent="content    : ",
                subsequent_indent=" " * 13,
            )
        )
        print("-" * 72)


def main(argv: list[str] | None = None) -> None:
    """Parse arguments, set up logging, fetch the documents and print them."""
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    documents = fetch_posts(url=args.url, timeout=args.timeout)
    print_documents(documents)


if __name__ == "__main__":
    main()
