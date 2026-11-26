"""Unit tests for task2_api_client.py.

These tests never use the internet: requests.get is replaced with a mock
(a fake function), so every success and failure case can be simulated
quickly and reliably. One optional live test calls the real API when the
RUN_LIVE_TESTS environment variable is set to 1.

Run from the project root:
    python -m unittest discover -v
"""

import io
import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

import requests

import task2_api_client as api_client

EXPECTED_KEYS = {"doc_id", "title", "content", "word_count"}

# Ten fake posts shaped like the real API response.
SAMPLE_POSTS = [
    {
        "userId": 1,
        "id": number,
        "title": f"  Post title {number}  ",
        "body": f"First line of post {number}\nsecond line of the body",
    }
    for number in range(1, 11)
]


def make_response(status_code=200, json_data=None, text=None):
    """Build a real requests.Response object without touching the network."""
    response = requests.Response()
    response.status_code = status_code
    response.reason = "OK" if status_code < 400 else "Error"
    response.url = api_client.DEFAULT_API_URL
    body = text if text is not None else json.dumps(json_data)
    response._content = body.encode("utf-8")  # the raw body that .json() will read
    response.encoding = "utf-8"
    return response


class FetchPostsSuccessTests(unittest.TestCase):
    @patch("task2_api_client.requests.get")
    def test_returns_exactly_five_documents(self, mock_get):
        mock_get.return_value = make_response(json_data=SAMPLE_POSTS)
        with self.assertLogs(api_client.logger, level="INFO"):
            documents = api_client.fetch_posts()
        self.assertEqual(len(documents), 5)
        self.assertEqual([document["doc_id"] for document in documents], [1, 2, 3, 4, 5])

    @patch("task2_api_client.requests.get")
    def test_transforms_posts_into_the_required_structure(self, mock_get):
        mock_get.return_value = make_response(json_data=SAMPLE_POSTS)
        with self.assertLogs(api_client.logger, level="INFO"):
            first_document = api_client.fetch_posts()[0]
        self.assertEqual(
            first_document,
            {
                "doc_id": 1,
                "title": "Post title 1",
                "content": "First line of post 1 second line of the body",
                "word_count": 10,
            },
        )

    @patch("task2_api_client.requests.get")
    def test_calls_the_api_with_a_10_second_timeout(self, mock_get):
        mock_get.return_value = make_response(json_data=SAMPLE_POSTS)
        with self.assertLogs(api_client.logger, level="INFO"):
            api_client.fetch_posts()
        mock_get.assert_called_once_with("https://jsonplaceholder.typicode.com/posts", timeout=10)

    @patch("task2_api_client.requests.get")
    def test_url_is_configurable(self, mock_get):
        mock_get.return_value = make_response(json_data=SAMPLE_POSTS)
        with self.assertLogs(api_client.logger, level="INFO"):
            api_client.fetch_posts(url="https://example.com/api/posts")
        mock_get.assert_called_once_with("https://example.com/api/posts", timeout=10)

    @patch("task2_api_client.requests.get")
    def test_logs_when_request_starts_and_succeeds(self, mock_get):
        mock_get.return_value = make_response(json_data=SAMPLE_POSTS)
        with self.assertLogs(api_client.logger, level="INFO") as logs:
            api_client.fetch_posts()
        log_text = "\n".join(logs.output)
        self.assertIn("Starting GET request", log_text)
        self.assertIn("Request succeeded", log_text)

    @patch("task2_api_client.requests.get")
    def test_returns_all_posts_when_api_has_fewer_than_five(self, mock_get):
        mock_get.return_value = make_response(json_data=SAMPLE_POSTS[:3])
        with self.assertLogs(api_client.logger, level="INFO"):
            documents = api_client.fetch_posts()
        self.assertEqual(len(documents), 3)


class TransformPostTests(unittest.TestCase):
    def test_word_count_counts_words_across_lines(self):
        post = {"id": 1, "title": "t", "body": "one two\nthree   four\n\nfive"}
        self.assertEqual(api_client.transform_post(post)["word_count"], 5)

    def test_content_has_no_newlines_and_text_is_stripped(self):
        post = {"id": 1, "title": "  Title  ", "body": "\nline one\nline two\n"}
        document = api_client.transform_post(post)
        self.assertEqual(document["content"], "line one line two")
        self.assertEqual(document["title"], "Title")

    def test_rejects_invalid_posts(self):
        invalid_posts = [
            "not a dict",
            {"title": "no id", "body": "text"},
            {"id": 1, "body": "no title"},
            {"id": 1, "title": "no body"},
            {"id": 1, "title": None, "body": "text"},
            {"id": 1, "title": "Title", "body": 123},
        ]
        for post in invalid_posts:
            with self.subTest(post=post), self.assertRaises(ValueError):
                api_client.transform_post(post)


class FetchPostsErrorTests(unittest.TestCase):
    def assert_fallback_used(self, expected_log_text, url=api_client.DEFAULT_API_URL):
        """Call fetch_posts() and check that it logged the error and used the fallback."""
        with self.assertLogs(api_client.logger, level="INFO") as logs:
            documents = api_client.fetch_posts(url=url)
        log_text = "\n".join(logs.output)
        self.assertIn(expected_log_text, log_text)
        self.assertIn("Using fallback data", log_text)
        self.assertEqual(documents, api_client.get_fallback_documents())

    @patch("task2_api_client.requests.get")
    def test_timeout(self, mock_get):
        mock_get.side_effect = requests.exceptions.Timeout("timed out")
        self.assert_fallback_used("Request timed out")

    @patch("task2_api_client.requests.get")
    def test_connect_timeout_is_reported_as_a_timeout(self, mock_get):
        # ConnectTimeout is BOTH a ConnectionError and a Timeout.
        mock_get.side_effect = requests.exceptions.ConnectTimeout("connect timed out")
        self.assert_fallback_used("Request timed out")

    @patch("task2_api_client.requests.get")
    def test_connection_error(self, mock_get):
        mock_get.side_effect = requests.exceptions.ConnectionError("network is down")
        self.assert_fallback_used("Connection failed")

    @patch("task2_api_client.requests.get")
    def test_http_404_error(self, mock_get):
        mock_get.return_value = make_response(status_code=404, json_data={})
        self.assert_fallback_used("HTTP error from server: 404")

    @patch("task2_api_client.requests.get")
    def test_http_500_error(self, mock_get):
        mock_get.return_value = make_response(status_code=500, text="Internal Server Error")
        self.assert_fallback_used("HTTP error from server: 500")

    @patch("task2_api_client.requests.get")
    def test_other_request_exception(self, mock_get):
        mock_get.side_effect = requests.exceptions.TooManyRedirects("redirect loop")
        self.assert_fallback_used("Request failed")

    @patch("task2_api_client.requests.get")
    def test_invalid_json(self, mock_get):
        mock_get.return_value = make_response(text="<html>This is not JSON</html>")
        self.assert_fallback_used("Response is not valid JSON")

    @patch("task2_api_client.requests.get")
    def test_object_instead_of_list(self, mock_get):
        mock_get.return_value = make_response(json_data={"id": 1, "title": "t", "body": "b"})
        self.assert_fallback_used("Unexpected response structure")

    @patch("task2_api_client.requests.get")
    def test_empty_list(self, mock_get):
        mock_get.return_value = make_response(json_data=[])
        self.assert_fallback_used("Unexpected response structure")

    @patch("task2_api_client.requests.get")
    def test_post_with_missing_fields(self, mock_get):
        mock_get.return_value = make_response(json_data=[{"id": 1, "title": "No body"}])
        self.assert_fallback_used("Unexpected response structure")

    def test_malformed_url_is_handled_without_network(self):
        # "not-a-url" has no http:// part, so requests rejects it before any
        # network call is made - no mock is needed.
        self.assert_fallback_used("Request failed", url="not-a-url")


class FallbackDocumentsTests(unittest.TestCase):
    def test_returns_exactly_two_documents(self):
        self.assertEqual(len(api_client.get_fallback_documents()), 2)

    def test_documents_have_the_same_structure_as_real_documents(self):
        for document in api_client.get_fallback_documents():
            with self.subTest(doc_id=document["doc_id"]):
                self.assertEqual(set(document), EXPECTED_KEYS)
                self.assertIsInstance(document["doc_id"], int)
                self.assertIsInstance(document["title"], str)
                self.assertNotIn("\n", document["content"])
                self.assertEqual(document["word_count"], len(document["content"].split()))

    def test_each_call_returns_new_dictionaries(self):
        first_call = api_client.get_fallback_documents()
        first_call[0]["title"] = "changed by the caller"
        second_call = api_client.get_fallback_documents()
        self.assertNotEqual(second_call[0]["title"], "changed by the caller")


class CommandLineTests(unittest.TestCase):
    @patch("task2_api_client.logging.basicConfig")
    @patch("task2_api_client.fetch_posts")
    def test_main_passes_url_and_timeout_and_prints_documents(self, mock_fetch, _mock_basic_config):
        mock_fetch.return_value = api_client.get_fallback_documents()
        printed = io.StringIO()
        with redirect_stdout(printed):
            api_client.main(["--url", "https://example.com/broken", "--timeout", "3"])
        mock_fetch.assert_called_once_with(url="https://example.com/broken", timeout=3.0)
        self.assertIn("RETRIEVED 2 DOCUMENTS", printed.getvalue())

    def test_rejects_a_timeout_that_is_not_positive(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            api_client.parse_args(["--timeout", "0"])


RUN_LIVE_TESTS = os.environ.get("RUN_LIVE_TESTS") == "1"


@unittest.skipUnless(RUN_LIVE_TESTS, "set RUN_LIVE_TESTS=1 to call the real API")
class LiveApiTests(unittest.TestCase):
    def test_real_api_returns_five_valid_documents(self):
        with self.assertLogs(api_client.logger, level="INFO") as logs:
            documents = api_client.fetch_posts()
        self.assertIn("Request succeeded", "\n".join(logs.output))
        self.assertEqual([document["doc_id"] for document in documents], [1, 2, 3, 4, 5])
        for document in documents:
            self.assertEqual(set(document), EXPECTED_KEYS)
            self.assertEqual(document["word_count"], len(document["content"].split()))


if __name__ == "__main__":
    unittest.main()
