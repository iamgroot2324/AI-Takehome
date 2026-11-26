"""Unit tests for task1_nlp_cleaner.py.

Run from the project root:
    python -m unittest discover -v
"""

import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import task1_nlp_cleaner as cleaner


class CleanTicketsTests(unittest.TestCase):
    def test_removes_duplicate_ids_and_keeps_first_occurrence(self):
        tickets = [
            {"ticket_id": "T-1", "category": "IT", "query": "First copy", "status": "open"},
            {"ticket_id": "T-1", "category": "IT", "query": "Second copy", "status": "closed"},
        ]
        cleaned = cleaner.clean_tickets(tickets)
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned[0]["query"], "First copy")
        self.assertEqual(cleaned[0]["status"], "open")

    def test_keeps_first_valid_copy_when_first_copy_has_no_query(self):
        tickets = [
            {"ticket_id": "T-1", "category": "IT", "query": None},
            {"ticket_id": "T-1", "category": "IT", "query": "Valid copy"},
        ]
        cleaned = cleaner.clean_tickets(tickets)
        self.assertEqual([ticket["query"] for ticket in cleaned], ["Valid copy"])

    def test_removes_null_empty_and_whitespace_only_queries(self):
        tickets = [
            {"ticket_id": "T-1", "category": "IT", "query": None},
            {"ticket_id": "T-2", "category": "IT", "query": ""},
            {"ticket_id": "T-3", "category": "IT", "query": "   "},
            {"ticket_id": "T-4", "category": "IT", "query": "\n\t "},
            {"ticket_id": "T-5", "category": "IT"},  # no "query" key at all
            {"ticket_id": "T-6", "category": "IT", "query": "A real question"},
        ]
        cleaned = cleaner.clean_tickets(tickets)
        self.assertEqual([ticket["ticket_id"] for ticket in cleaned], ["T-6"])

    def test_removes_html_tags_and_decodes_entities(self):
        query = "<p>Reset my <b>VPN</b> &amp; email</p>"
        tickets = [{"ticket_id": "T-1", "category": "IT", "query": query}]
        cleaned = cleaner.clean_tickets(tickets)
        self.assertEqual(cleaned[0]["query"], "Reset my VPN & email")

    def test_query_with_only_html_is_removed(self):
        tickets = [{"ticket_id": "T-1", "category": "IT", "query": "<br><p> </p>"}]
        self.assertEqual(cleaner.clean_tickets(tickets), [])

    def test_comparison_signs_are_not_treated_as_html(self):
        query = "CPU usage < 90% but disk > 80%"
        tickets = [{"ticket_id": "T-1", "category": "IT", "query": query}]
        self.assertEqual(cleaner.clean_tickets(tickets)[0]["query"], query)

    def test_strips_and_collapses_whitespace(self):
        query = "  Laptop \n  not   starting  "
        tickets = [{"ticket_id": " T-1 ", "category": " IT ", "query": query}]
        cleaned = cleaner.clean_tickets(tickets)[0]
        self.assertEqual(cleaned["query"], "Laptop not starting")
        self.assertEqual(cleaned["ticket_id"], "T-1")
        self.assertEqual(cleaned["category"], "IT")

    def test_skips_malformed_records_safely(self):
        tickets = [
            None,
            "not a ticket",
            42,
            ["a", "list"],
            {"category": "IT", "query": "No ticket id"},
            {"ticket_id": "", "category": "IT", "query": "Empty ticket id"},
            {"ticket_id": 7, "category": "IT", "query": "Numeric ticket id"},
            {"ticket_id": "T-8", "category": "IT", "query": 12345},
            {"ticket_id": "T-9", "category": "IT", "query": "The only valid ticket"},
        ]
        with self.assertLogs(cleaner.logger, level="INFO") as logs:
            cleaned = cleaner.clean_tickets(tickets)
        self.assertEqual([ticket["ticket_id"] for ticket in cleaned], ["T-9"])
        self.assertEqual(len(logs.output), 8)  # one log message per skipped record

    def test_preserves_other_fields_and_fills_missing_category(self):
        tickets = [
            {"ticket_id": "T-1", "query": "Printer jammed", "status": "open", "priority": "high"}
        ]
        cleaned = cleaner.clean_tickets(tickets)[0]
        self.assertEqual(cleaned["status"], "open")
        self.assertEqual(cleaned["priority"], "high")
        self.assertEqual(cleaned["category"], cleaner.UNKNOWN_CATEGORY)

    def test_does_not_modify_the_input(self):
        tickets = [
            {"ticket_id": " T-1 ", "category": "IT", "query": " <b>Hi</b> there "},
            {"ticket_id": "T-1", "category": "IT", "query": "duplicate"},
        ]
        original = copy.deepcopy(tickets)
        cleaner.clean_tickets(tickets)
        self.assertEqual(tickets, original)

    def test_sample_dataset(self):
        raw_tickets = cleaner.load_tickets(cleaner.DEFAULT_INPUT_FILE)
        cleaned = cleaner.clean_tickets(raw_tickets)
        self.assertEqual(len(raw_tickets), 9)
        self.assertEqual(
            [ticket["ticket_id"] for ticket in cleaned],
            ["T-101", "T-102", "T-103", "T-105", "T-107", "T-108"],
        )
        # T-101 contains a <br> tag in the raw data; it must be gone after cleaning.
        self.assertIn("<br>", raw_tickets[0]["query"])
        self.assertEqual(cleaned[0]["query"], "How do I reset my VPN password?? Urgent!!")
        self.assertFalse(any("<" in ticket["query"] for ticket in cleaned))


class PreprocessTextTests(unittest.TestCase):
    def test_converts_to_lowercase(self):
        self.assertEqual(cleaner.preprocess_text("VPN PASSWORD"), ["vpn", "password"])

    def test_removes_punctuation_and_special_characters(self):
        self.assertEqual(
            cleaner.preprocess_text("Reset!!! VPN, password??? #urgent @team"),
            ["reset", "vpn", "password", "urgent", "team"],
        )

    def test_tokenizes_on_any_whitespace(self):
        self.assertEqual(
            cleaner.preprocess_text("laptop   screen\nflicker\tissue"),
            ["laptop", "screen", "flicker", "issue"],
        )

    def test_keeps_only_alphanumeric_tokens(self):
        tokens = cleaner.preprocess_text("Error #404: can't log-in (Windows 11) & VPN!!!")
        self.assertEqual(tokens, ["error", "404", "login", "windows", "11", "vpn"])
        self.assertTrue(all(token.isalnum() for token in tokens))

    def test_removes_required_stop_words(self):
        text = "the is on and do i my to from or can how what after"
        self.assertEqual(cleaner.preprocess_text(text), [])

    def test_stop_word_set_contains_required_words(self):
        required = {"the", "is", "on", "and", "do", "i", "my", "to",
                    "from", "or", "can", "how", "what", "after"}
        self.assertTrue(required.issubset(cleaner.STOP_WORDS))

    def test_joins_hyphenated_words_and_contractions(self):
        self.assertEqual(
            cleaner.preprocess_text("Wi-Fi for full-time staff"),
            ["wifi", "fulltime", "staff"],
        )
        self.assertEqual(cleaner.preprocess_text("I don't have access"), ["access"])

    def test_stemming_is_off_by_default(self):
        self.assertEqual(
            cleaner.preprocess_text("expense receipts and policies"),
            ["expense", "receipts", "policies"],
        )

    def test_stemming_bonus_can_be_turned_on(self):
        self.assertEqual(
            cleaner.preprocess_text("expense receipts and policies", apply_stemming=True),
            ["expense", "receipt", "policy"],
        )

    def test_sample_query(self):
        self.assertEqual(
            cleaner.preprocess_text(" How do I reset my VPN password?? Urgent!! "),
            ["reset", "vpn", "password", "urgent"],
        )

    def test_empty_or_non_text_input_returns_empty_list(self):
        self.assertEqual(cleaner.preprocess_text(None), [])
        self.assertEqual(cleaner.preprocess_text(""), [])
        self.assertEqual(cleaner.preprocess_text("?!... ###"), [])


class StemWordTests(unittest.TestCase):
    def test_plural_rules(self):
        examples = {
            "receipts": "receipt",
            "days": "day",
            "employees": "employee",
            "policies": "policy",
            "addresses": "address",
            "patches": "patch",
            "boxes": "box",
            "leaves": "leave",
        }
        for word, expected in examples.items():
            with self.subTest(word=word):
                self.assertEqual(cleaner.stem_word(word), expected)

    def test_words_that_must_not_change(self):
        unchanged_words = ["access", "status", "analysis", "bus", "dns",
                           "vpn", "windows", "linux", "password"]
        for word in unchanged_words:
            with self.subTest(word=word):
                self.assertEqual(cleaner.stem_word(word), word)


class AnalyzeTicketsTests(unittest.TestCase):
    def setUp(self):
        # Each test writes to its own temporary folder, never to data/.
        self.temp_dir = tempfile.TemporaryDirectory()
        self.output_path = Path(self.temp_dir.name) / "cleaned.json"

    def tearDown(self):
        self.temp_dir.cleanup()

    def analyze(self, tickets):
        """Run analyze_tickets() without printing the summary to the console."""
        with redirect_stdout(io.StringIO()):
            return cleaner.analyze_tickets(tickets, output_path=self.output_path)

    def test_counts_valid_tickets_per_category(self):
        tickets = [
            {"ticket_id": "T-1", "category": "IT", "query": "VPN down"},
            {"ticket_id": "T-2", "category": "HR", "query": "Leave policy"},
            {"ticket_id": "T-3", "category": "IT", "query": "Laptop broken"},
        ]
        self.assertEqual(self.analyze(tickets)["category_counts"], {"IT": 2, "HR": 1})

    def test_finds_the_top_five_keywords(self):
        tickets = [
            {"ticket_id": "T-1", "category": "IT", "query": "monitor " + "vpn " * 6},
            {"ticket_id": "T-2", "category": "IT", "query": "password " * 5 + "printer " * 2},
            {"ticket_id": "T-3", "category": "IT", "query": "email " * 4 + "laptop " * 3},
        ]
        self.assertEqual(
            self.analyze(tickets)["top_keywords"],
            [("vpn", 6), ("password", 5), ("email", 4), ("laptop", 3), ("printer", 2)],
        )

    def test_stemmed_ranking_merges_singular_and_plural(self):
        tickets = [
            {"ticket_id": "T-1", "category": "Finance", "query": "Lost receipt"},
            {"ticket_id": "T-2", "category": "Finance", "query": "Missing receipts"},
        ]
        result = self.analyze(tickets)
        self.assertIn(("receipt", 1), result["top_keywords"])
        self.assertIn(("receipts", 1), result["top_keywords"])
        self.assertEqual(result["top_stemmed_keywords"][0], ("receipt", 2))

    def test_saves_valid_json_with_original_fields_and_tokens(self):
        ticket = {"ticket_id": "T-1", "category": "IT", "query": "Reset my VPN passwords"}
        ticket["status"] = "open"
        self.analyze([ticket])
        with self.output_path.open(encoding="utf-8") as file:
            saved = json.load(file)
        self.assertEqual(
            saved,
            [{
                "ticket_id": "T-1",
                "category": "IT",
                "query": "Reset my VPN passwords",
                "status": "open",
                "tokens": ["reset", "vpn", "passwords"],
                "stemmed_tokens": ["reset", "vpn", "password"],
            }],
        )

    def test_does_not_modify_the_input(self):
        tickets = [{"ticket_id": "T-1", "category": "IT", "query": "VPN down"}]
        original = copy.deepcopy(tickets)
        self.analyze(tickets)
        self.assertEqual(tickets, original)

    def test_prints_a_readable_summary(self):
        tickets = [{"ticket_id": "T-1", "category": "IT", "query": "VPN down"}]
        printed = io.StringIO()
        with redirect_stdout(printed):
            cleaner.analyze_tickets(tickets, output_path=self.output_path)
        self.assertIn('Tickets per category:   {"IT": 1}', printed.getvalue())
        self.assertIn("Top 5 keywords (after stop-word removal)", printed.getvalue())
        self.assertIn("Bonus - top 5 keywords after stemming", printed.getvalue())
        self.assertIn("vpn", printed.getvalue())

    def test_full_pipeline_on_sample_dataset(self):
        raw_tickets = cleaner.load_tickets(cleaner.DEFAULT_INPUT_FILE)
        printed = io.StringIO()
        with redirect_stdout(printed):
            result = cleaner.analyze_tickets(
                cleaner.clean_tickets(raw_tickets), output_path=self.output_path
            )
        # The exact example given in the assignment:
        self.assertEqual(result["category_counts"], {"IT": 3, "HR": 2, "Finance": 1})
        self.assertIn('{"IT": 3, "HR": 2, "Finance": 1}', printed.getvalue())
        self.assertEqual(
            result["top_keywords"],
            [("vpn", 2), ("days", 2), ("reset", 1), ("password", 1), ("urgent", 1)],
        )
        self.assertEqual(
            result["top_stemmed_keywords"],
            [("vpn", 2), ("day", 2), ("reset", 1), ("password", 1), ("urgent", 1)],
        )
        with self.output_path.open(encoding="utf-8") as file:
            saved = json.load(file)
        self.assertEqual(len(saved), 6)
        self.assertTrue(all("tokens" in ticket and "stemmed_tokens" in ticket for ticket in saved))


class LoadTicketsTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def write_file(self, name, content):
        path = self.folder / name
        path.write_text(content, encoding="utf-8")
        return path

    def test_loads_a_valid_file(self):
        path = self.write_file("ok.json", '[{"ticket_id": "T-1"}]')
        self.assertEqual(cleaner.load_tickets(path), [{"ticket_id": "T-1"}])

    def test_missing_file_raises_ticket_data_error(self):
        with self.assertRaises(cleaner.TicketDataError) as context:
            cleaner.load_tickets(self.folder / "missing.json")
        self.assertIn("not found", str(context.exception))

    def test_invalid_json_raises_ticket_data_error(self):
        path = self.write_file("broken.json", '[{"ticket_id": "T-1",]')
        with self.assertRaises(cleaner.TicketDataError) as context:
            cleaner.load_tickets(path)
        self.assertIn("Invalid JSON", str(context.exception))

    def test_json_that_is_not_a_list_raises_ticket_data_error(self):
        path = self.write_file("object.json", '{"ticket_id": "T-1"}')
        with self.assertRaises(cleaner.TicketDataError) as context:
            cleaner.load_tickets(path)
        self.assertIn("Expected a JSON list", str(context.exception))


# basicConfig() is replaced with a mock so main() does not change the logging
# setup for the other tests.
@patch("task1_nlp_cleaner.logging.basicConfig")
class MainTests(unittest.TestCase):
    def test_returns_0_and_writes_output_on_success(self, _mock_basic_config):
        with tempfile.TemporaryDirectory() as folder:
            output_path = Path(folder) / "out.json"
            with redirect_stdout(io.StringIO()):
                exit_code = cleaner.main(["--output", str(output_path)])
            self.assertEqual(exit_code, 0)
            self.assertTrue(output_path.exists())

    def test_returns_1_when_input_file_is_missing(self, _mock_basic_config):
        with (
            tempfile.TemporaryDirectory() as folder,
            self.assertLogs(cleaner.logger, level="ERROR"),
        ):
            exit_code = cleaner.main(["--input", str(Path(folder) / "missing.json")])
        self.assertEqual(exit_code, 1)


if __name__ == "__main__":
    unittest.main()
