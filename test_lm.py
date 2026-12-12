"""Offline regression tests for LM.generate. Run with python -m unittest test_lm."""

import os
import unittest
from unittest.mock import patch

# lm builds the default registry at import time. No test contacts a provider.
TEST_ENV = {"OPENROUTER_API_KEY": "unused-test-placeholder"}
with patch.dict(os.environ, TEST_ENV, clear=True):
    from lm import LM


@patch.dict(os.environ, TEST_ENV, clear=True)
@patch("lm.time.sleep")
class GenerateTest(unittest.TestCase):
    def test_usage_without_cache(self, sleep):
        model = LM("gpt-4.1", cache=False)
        response = ("answer", {"total_tokens": 7})
        with patch.object(model, "_generate", return_value=response) as generate:
            for prompt in ("first", "second", "first"):
                self.assertEqual(
                    model.generate(prompt, output_mode="with_usage"), response
                )
        self.assertEqual(generate.call_count, 3)
        self.assertEqual(model.usage_new, {"total_tokens": 14})
        self.assertEqual(model.usage_repeat, {"total_tokens": 7})
        sleep.assert_not_called()

    def test_cache_write_failure_does_not_repeat_a_successful_request(self, sleep):
        model = LM("gpt-4.1")
        with (
            patch.object(model, "cached_get", return_value=None),
            patch.object(model, "_generate", return_value="answer") as generate,
            patch.object(model, "cached_set", side_effect=OSError("disk full")),
        ):
            with self.assertRaisesRegex(OSError, "disk full"):
                model.generate("question")
        generate.assert_called_once()
        sleep.assert_not_called()

    def test_usage_failure_does_not_repeat_a_successful_request(self, sleep):
        model = LM("gpt-4.1")
        with (
            patch.object(model, "cached_get", return_value=None),
            patch.object(model, "_generate", return_value=("answer", {})) as generate,
            patch.object(model, "cached_set"),
            patch.object(model, "add_usage", side_effect=ValueError("invalid usage")),
        ):
            with self.assertRaisesRegex(ValueError, "invalid usage"):
                model.generate("question", output_mode="with_usage")
        generate.assert_called_once()
        sleep.assert_not_called()

    def test_provider_failure_still_retries(self, sleep):
        model = LM("gpt-4.1", cache=False)
        with patch.object(
            model, "_generate", side_effect=[TimeoutError(), "answer"]
        ) as generate:
            self.assertEqual(model.generate("question"), "answer")
        self.assertEqual(generate.call_count, 2)
        sleep.assert_called_once_with(1)

    def test_cache_hit_reuses_response_and_tracks_usage(self, sleep):
        model = LM("gpt-4.1")
        response = ("answer", {"total_tokens": 7})
        with (
            patch.object(model, "cached_get", return_value=response),
            patch.object(model, "_generate") as generate,
        ):
            self.assertEqual(
                model.generate("question", output_mode="with_usage"), response
            )
        self.assertEqual(model.usage_new, {"total_tokens": 7})
        generate.assert_not_called()
        sleep.assert_not_called()
