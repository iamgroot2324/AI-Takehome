"""Part 1 - Support ticket cleaning and basic NLP preprocessing.

This script reads raw IT / HR / Finance support tickets, cleans them, turns
each query into a list of meaningful keywords and prints a short analysis.

Pipeline:
    1. load_tickets()     Read the raw tickets from a JSON file safely.
    2. clean_tickets()    Remove duplicates, empty queries and HTML tags.
    3. preprocess_text()  Lowercase, remove punctuation, tokenize and remove
                          stop words (optional bonus: light stemming).
    4. analyze_tickets()  Count tickets per category, find the top keywords
                          and save the processed tickets to a JSON file.

Usage:
    python task1_nlp_cleaner.py
    python task1_nlp_cleaner.py --input data/support_tickets.json --output data/cleaned_tickets.json
"""

import argparse
import html
import json
import logging
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# Paths are built from this file's location, so the script works no matter
# which folder it is started from.
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_FILE = BASE_DIR / "data" / "support_tickets.json"
DEFAULT_OUTPUT_FILE = BASE_DIR / "data" / "cleaned_tickets.json"

TOP_KEYWORD_COUNT = 5
UNKNOWN_CATEGORY = "Unknown"

# ---------------------------------------------------------------------------
# Regular expressions (compiled once, then reused for every ticket)
# ---------------------------------------------------------------------------
# An HTML tag such as <p>, </b>, <br/> or <a href="...">. The tag name must
# start with a letter, so plain text like "usage < 90% and > 80%" is kept.
HTML_TAG_PATTERN = re.compile(r"</?[a-zA-Z][^>]*>")

# A hyphen or apostrophe that has a letter or digit on BOTH sides, e.g. the
# "-" in "wi-fi" or the "'" in "don't". Both the straight apostrophe and the
# curly one that Word and phones insert are matched.
# (?<=...) means "preceded by" and (?=...) means "followed by".
# Deleting it keeps the word in one piece: "wi-fi" -> "wifi".
WORD_JOINER_PATTERN = re.compile(r"(?<=[a-z0-9])[-'\N{RIGHT SINGLE QUOTATION MARK}](?=[a-z0-9])")

# Any character that is NOT a lowercase letter, a digit or whitespace.
NON_ALPHANUMERIC_PATTERN = re.compile(r"[^a-z0-9\s]")

# ---------------------------------------------------------------------------
# Stop words: very common words that carry little meaning on their own.
# Grouped by type so the list is easy to read, review and extend.
# A frozenset gives fast "is this word in the set?" checks and cannot be
# changed by accident.
# ---------------------------------------------------------------------------
STOP_WORDS: frozenset[str] = frozenset({
    # Articles and determiners
    "a", "an", "the", "this", "that", "these", "those", "some", "any", "all",
    "each", "every", "both", "either", "neither", "other", "others", "another",
    "such", "no",
    # Personal and possessive pronouns
    "i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves",
    "you", "your", "yours", "yourself", "yourselves", "he", "him", "his",
    "himself", "she", "her", "hers", "herself", "it", "its", "itself",
    "they", "them", "their", "theirs", "themselves",
    # Question words
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
    # Auxiliary and modal verbs
    "am", "is", "are", "was", "were", "be", "been", "being", "have", "has",
    "had", "having", "do", "does", "did", "doing", "can", "cannot", "could",
    "will", "would", "shall", "should", "may", "might", "must",
    # Prepositions
    "about", "above", "after", "against", "along", "around", "at", "before",
    "below", "between", "by", "down", "during", "for", "from", "in", "into",
    "of", "off", "on", "onto", "out", "over", "per", "since", "through", "to",
    "toward", "towards", "under", "until", "up", "upon", "via", "with",
    "within", "without",
    # Conjunctions
    "and", "but", "or", "nor", "so", "yet", "if", "because", "as", "than",
    "then", "while", "although", "though", "unless", "whether",
    # Common adverbs, quantifiers and negations
    "again", "also", "always", "just", "only", "really", "still", "very",
    "too", "here", "there", "now", "once", "more", "most", "much", "many",
    "few", "own", "same", "further", "not",
    # Contractions written without the apostrophe (see WORD_JOINER_PATTERN)
    "im", "ive", "youre", "youve", "dont", "doesnt", "didnt", "cant",
    "couldnt", "wont", "wouldnt", "shouldnt", "isnt", "arent", "wasnt",
    "werent", "hasnt", "havent", "hadnt", "lets", "thats", "theres", "whats",
    # Greetings and filler words that are common in support tickets
    "please", "hi", "hello", "hey", "thanks", "thank", "regards", "get", "got",
})

# Words that end in "s" but are NOT plurals (mostly product names), so the
# stemmer must leave them alone: "windows" should not become "window".
STEMMING_EXCEPTIONS: frozenset[str] = frozenset({
    "windows", "macos", "kubernetes", "news", "series",
})


class TicketDataError(Exception):
    """Raised when the ticket file is missing, unreadable or malformed."""


# ---------------------------------------------------------------------------
# Loading and saving
# ---------------------------------------------------------------------------
def load_tickets(file_path: Path) -> list[Any]:
    """Read the raw tickets from a JSON file.

    Args:
        file_path: Path to a JSON file that contains a list of tickets.

    Returns:
        The list of raw ticket records, exactly as stored in the file.

    Raises:
        TicketDataError: If the file is missing, cannot be read, is not
            valid JSON, or does not contain a JSON list.
    """
    try:
        with file_path.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except FileNotFoundError as error:
        raise TicketDataError(f"Input file not found: {file_path}") from error
    except json.JSONDecodeError as error:
        raise TicketDataError(
            f"Invalid JSON in {file_path} "
            f"(line {error.lineno}, column {error.colno}): {error.msg}"
        ) from error
    except (OSError, UnicodeDecodeError) as error:
        raise TicketDataError(f"Could not read {file_path}: {error}") from error

    if not isinstance(data, list):
        raise TicketDataError(
            f"Expected a JSON list of tickets in {file_path}, "
            f"but found a {type(data).__name__}."
        )
    return data


def save_json(records: list[dict[str, Any]], output_path: Path) -> None:
    """Write records to a UTF-8 JSON file, creating the folder if needed.

    Raises:
        OSError: If the file cannot be written (for example, no permission).
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(records, file, indent=2, ensure_ascii=False)
        file.write("\n")


# ---------------------------------------------------------------------------
# A. Cleaning
# ---------------------------------------------------------------------------
def clean_query(query: str) -> str:
    """Remove HTML from a query and normalize its whitespace.

    Tags are replaced with a space (so words on both sides stay separate),
    HTML entities are decoded ("&amp;" -> "&"), runs of whitespace are
    collapsed into one space and both ends are stripped.

    Example:
        >>> clean_query("  <p>Reset my <b>VPN</b> &amp; email</p>  ")
        'Reset my VPN & email'
    """
    without_tags = HTML_TAG_PATTERN.sub(" ", query)
    decoded_text = html.unescape(without_tags)
    return " ".join(decoded_text.split())


def clean_category(category: Any) -> str:
    """Return the category without surrounding spaces, or "Unknown" if missing."""
    if isinstance(category, str) and category.strip():
        return category.strip()
    return UNKNOWN_CATEGORY


def clean_tickets(tickets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return a cleaned copy of the support tickets.

    Each record goes through these checks, in order:
        1. Malformed records (not a dictionary, or without a usable
           ticket_id) are skipped with a warning.
        2. Records whose query is None or not text are skipped.
        3. The query is cleaned with clean_query() (HTML removed, whitespace
           stripped). Records whose query is now empty are skipped.
        4. Duplicate ticket_ids are skipped, so the FIRST VALID occurrence is
           kept. (If the first copy of a ticket is broken but a later copy is
           valid, the valid copy is kept instead of losing the ticket.)

    The input is never modified: every kept ticket is a new dictionary that
    keeps all of its original fields (such as "status").

    Args:
        tickets: Raw ticket records, usually from load_tickets().

    Returns:
        A new list of cleaned ticket dictionaries.
    """
    cleaned_tickets: list[dict[str, Any]] = []
    seen_ticket_ids: set[str] = set()

    for record_number, ticket in enumerate(tickets, start=1):
        if not isinstance(ticket, dict):
            logger.warning(
                "Skipping record #%d: expected a JSON object, got %s.",
                record_number,
                type(ticket).__name__,
            )
            continue

        ticket_id = ticket.get("ticket_id")
        if not isinstance(ticket_id, str) or not ticket_id.strip():
            logger.warning("Skipping record #%d: missing or invalid ticket_id.", record_number)
            continue
        ticket_id = ticket_id.strip()

        raw_query = ticket.get("query")
        if not isinstance(raw_query, str):
            logger.info("Skipping ticket %s: query is missing or not text.", ticket_id)
            continue

        query = clean_query(raw_query)
        if not query:
            logger.info("Skipping ticket %s: query is empty after cleaning.", ticket_id)
            continue

        if ticket_id in seen_ticket_ids:
            logger.info("Skipping ticket %s: duplicate ticket_id (first one kept).", ticket_id)
            continue
        seen_ticket_ids.add(ticket_id)

        cleaned_ticket = dict(ticket)  # a copy, so the caller's data is not changed
        cleaned_ticket["ticket_id"] = ticket_id
        cleaned_ticket["category"] = clean_category(ticket.get("category"))
        cleaned_ticket["query"] = query
        cleaned_tickets.append(cleaned_ticket)

    return cleaned_tickets


# ---------------------------------------------------------------------------
# B. Text preprocessing
# ---------------------------------------------------------------------------
def stem_word(word: str) -> str:
    """Reduce an English plural to its singular form using simple suffix rules.

    This is a small rule-based stemmer that only handles plural endings. It is
    less powerful than the Porter stemmer, but it needs no extra library and
    its behaviour is easy to predict:

        Rule                            Example
        ------------------------------  -----------------------
        "-sses" -> "-ss"                addresses -> address
        "-ies"  -> "-y"                 policies  -> policy
        "-ches/-shes/-xes" -> drop "es" patches   -> patch
        "-ss/-us/-is" -> unchanged      access, status, analysis
        "-s"    -> drop "s"             receipts  -> receipt

    Words of three letters or fewer ("bus", "dns") and the words in
    STEMMING_EXCEPTIONS ("windows") are returned unchanged.

    Example:
        >>> [stem_word(word) for word in ["policies", "receipts", "status"]]
        ['policy', 'receipt', 'status']
    """
    if len(word) <= 3 or word in STEMMING_EXCEPTIONS:
        return word
    if word.endswith("sses"):
        return word[:-2]
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "xes")):
        return word[:-2]
    if word.endswith(("ss", "us", "is")):
        return word
    if word.endswith("s"):
        return word[:-1]
    return word


def preprocess_text(text: str, apply_stemming: bool = False) -> list[str]:
    """Turn raw text into a list of meaningful, normalized keywords.

    Steps:
        1. Convert to lowercase.
        2. Join hyphenated words and contractions ("wi-fi" -> "wifi").
        3. Replace punctuation and special characters with spaces.
        4. Tokenize: split the text into individual words.
        5. Remove stop words such as "the", "how" and "my".
        6. Optional bonus (apply_stemming=True): stem plural words
           ("receipts" -> "receipt").

    Examples:
        >>> preprocess_text(" How do I reset my VPN password?? Urgent!! ")
        ['reset', 'vpn', 'password', 'urgent']
        >>> preprocess_text("Submit my expense receipts", apply_stemming=True)
        ['submit', 'expense', 'receipt']

    Args:
        text: The text to process. Non-text input (e.g. None) gives [].
        apply_stemming: Also run stem_word() on every keyword. Off by
            default, because stemming is the optional bonus step.

    Returns:
        A list of lowercase, alphanumeric keywords.
    """
    if not isinstance(text, str):
        return []

    lowercase_text = text.lower()
    joined_text = WORD_JOINER_PATTERN.sub("", lowercase_text)
    alphanumeric_text = NON_ALPHANUMERIC_PATTERN.sub(" ", joined_text)
    tokens = alphanumeric_text.split()
    keywords = [token for token in tokens if token not in STOP_WORDS]

    if apply_stemming:
        keywords = [stem_word(keyword) for keyword in keywords]
    return keywords


# ---------------------------------------------------------------------------
# C. Analysis
# ---------------------------------------------------------------------------
def analyze_tickets(
    cleaned_tickets: list[dict[str, Any]],
    output_path: Path = DEFAULT_OUTPUT_FILE,
) -> dict[str, Any]:
    """Tokenize the tickets, compute statistics, save them and print a summary.

    The required Top 5 keywords are counted on the tokens after stop-word
    removal, exactly as the assignment asks. The Top 5 after stemming is
    counted separately to show the optional bonus.

    Args:
        cleaned_tickets: Tickets returned by clean_tickets().
        output_path: Where to save the processed tickets as JSON.

    Returns:
        A dictionary with four keys:
            "processed_tickets":    tickets with extra "tokens" and
                                    "stemmed_tokens" lists
            "category_counts":      {category: number of valid tickets}
            "top_keywords":         [(keyword, count), ...] - the 5 most common
            "top_stemmed_keywords": the same, counted after stemming (bonus)

    Raises:
        OSError: If the output file cannot be written.
    """
    processed_tickets = []
    for ticket in cleaned_tickets:
        query = ticket.get("query", "")
        processed_ticket = dict(ticket)  # a copy, so the caller's data is not changed
        processed_ticket["tokens"] = preprocess_text(query)
        processed_ticket["stemmed_tokens"] = preprocess_text(query, apply_stemming=True)
        processed_tickets.append(processed_ticket)

    category_counts = Counter(
        ticket.get("category", UNKNOWN_CATEGORY) for ticket in processed_tickets
    )

    keyword_counts: Counter[str] = Counter()
    stemmed_keyword_counts: Counter[str] = Counter()
    for ticket in processed_tickets:
        keyword_counts.update(ticket["tokens"])
        stemmed_keyword_counts.update(ticket["stemmed_tokens"])

    # most_common() sorts by count; ties keep the order in which words first appeared.
    top_keywords = keyword_counts.most_common(TOP_KEYWORD_COUNT)
    top_stemmed_keywords = stemmed_keyword_counts.most_common(TOP_KEYWORD_COUNT)

    save_json(processed_tickets, output_path)
    print_summary(
        processed_tickets, category_counts, top_keywords, top_stemmed_keywords, output_path
    )

    return {
        "processed_tickets": processed_tickets,
        "category_counts": dict(category_counts),
        "top_keywords": top_keywords,
        "top_stemmed_keywords": top_stemmed_keywords,
    }


def print_keyword_ranking(keywords: list[tuple[str, int]]) -> None:
    """Print (keyword, count) pairs as a numbered list."""
    for rank, (keyword, count) in enumerate(keywords, start=1):
        print(f"  {rank}. {keyword:<12} count: {count}")


def print_summary(
    processed_tickets: list[dict[str, Any]],
    category_counts: Counter[str],
    top_keywords: list[tuple[str, int]],
    top_stemmed_keywords: list[tuple[str, int]],
    output_path: Path,
) -> None:
    """Print a clear, human-readable report of the analysis."""
    divider = "=" * 64
    print(divider)
    print("SUPPORT TICKET ANALYSIS")
    print(divider)
    print(f"Valid tickets analyzed: {len(processed_tickets)}")
    # json.dumps() prints the counts in the same format as the assignment's example.
    print(f"Tickets per category:   {json.dumps(dict(category_counts))}")

    print(f"\nTop {TOP_KEYWORD_COUNT} keywords (after stop-word removal):")
    print_keyword_ranking(top_keywords)

    print(f"\nBonus - top {TOP_KEYWORD_COUNT} keywords after stemming:")
    print_keyword_ranking(top_stemmed_keywords)

    print("\nKeywords per ticket:")
    for ticket in processed_tickets:
        print(f"  {ticket['ticket_id']:<7} {', '.join(ticket['tokens'])}")

    print(f"\nProcessed tickets saved to: {output_path}")
    print(divider)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the optional --input and --output command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Clean support tickets and analyze their keywords."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_FILE,
        help="raw tickets JSON file (default: data/support_tickets.json)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_FILE,
        help="where to save the cleaned tickets (default: data/cleaned_tickets.json)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the full pipeline: load -> clean -> analyze.

    Returns:
        0 on success, 1 if the input could not be loaded or the output could
        not be saved. The exit code lets other scripts or CI detect failures.
    """
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    try:
        raw_tickets = load_tickets(args.input)
    except TicketDataError as error:
        logger.error("Could not load tickets. %s", error)
        return 1

    cleaned_tickets = clean_tickets(raw_tickets)
    removed_count = len(raw_tickets) - len(cleaned_tickets)
    print(
        f"\nLoaded {len(raw_tickets)} raw tickets -> "
        f"{len(cleaned_tickets)} valid tickets ({removed_count} removed).\n"
    )

    try:
        analyze_tickets(cleaned_tickets, output_path=args.output)
    except OSError as error:
        logger.error("Could not save the cleaned tickets: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
