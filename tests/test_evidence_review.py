import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from atrs_audit import evidence_review as er


def record(number, text):
    body = f'<h3 id="model-performance">4.2.7 - Model performance</h3><p>{text}</p>'
    return {
        "catalog": {"link": f"/algorithmic-transparency-records/r{number}"},
        "detail": {"content_id": f"id{number:03}", "title": f"Tool {number}",
                   "details": {"body": body}},
    }


def row(number, text, label=""):
    return {"record_id": f"id{number}", "split": "dev", "title": f"Tool {number}",
            "source_url": "", "performance_text": text, "human_label": label,
            "human_note": ""}


class FakeClient:
    """Stands in for the AI service, so tests cost nothing and need no internet."""

    def __init__(self, answers, stop_reason="end_turn"):
        self.answers, self.stop_reason, self.calls = list(answers), stop_reason, []
        self.beta = SimpleNamespace(messages=self)

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            stop_reason=self.stop_reason, model=kwargs["model"],
            content=[SimpleNamespace(type="thinking", thinking=""),
                     SimpleNamespace(type="text", text=json.dumps(self.answers.pop(0)))],
            usage=SimpleNamespace(input_tokens=1000, output_tokens=100),
        )


class SampleTests(unittest.TestCase):
    def test_sample_is_repeatable_unique_and_unlabelled(self):
        records = [record(i, f"Accuracy was tested in trial {i}.") for i in range(30)]
        records += [record(99, "Accuracy was tested in trial 1."), record(98, "N/A")]
        first = er.build_sheet(records, 20, 5, seed=1)
        self.assertEqual(first, er.build_sheet(list(reversed(records)), 20, 5, seed=1))
        self.assertEqual(len({r["performance_text"] for r in first}), 20)
        self.assertEqual([r["split"] for r in first].count("dev"), 5)
        self.assertFalse(any(r["human_label"] for r in first))

    def test_asking_for_too_many_records_fails(self):
        with self.assertRaises(ValueError):
            er.build_sheet([record(1, "Accuracy was 90% overall.")], 5, 2, seed=1)

    def test_sheet_round_trip_and_bad_label(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "labels.csv"
            er.write_sheet(path, [row(1, "It\u2019s 90%, \u00a35 saved", " method_only ")])
            self.assertEqual(er.read_sheet(path)[0]["human_label"], "method_only")
            er.write_sheet(path, [row(1, "x", "good")])
            with self.assertRaises(ValueError):
                er.read_sheet(path)


class AnswerTests(unittest.TestCase):
    def test_quote_must_be_in_the_text(self):
        text = "The tool\u2019s accuracy  was 92% in testing."
        self.assertTrue(er.quote_is_in_text("tool's accuracy was 92%", text))
        self.assertFalse(er.quote_is_in_text("accuracy was 95%", text))
        self.assertFalse(er.quote_is_in_text("", text))

    def test_invented_quote_goes_to_a_person(self):
        answer = {"label": "measured_result", "quote": "95% accurate", "reason": ""}
        self.assertTrue(er.check_answer(answer, "It was 92% accurate.")["needs_person"])
        empty = {"label": "no_evidence", "quote": "", "reason": ""}
        self.assertFalse(er.check_answer(empty, "It works well.")["needs_person"])

    def test_run_saves_and_skips_finished_records(self):
        good = {"label": "measured_result", "quote": "92%", "reason": "States a result."}
        rows = [row(1, "It was 92% accurate."), row(2, "It was 92% correct.")]
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "ai.jsonl"
            self.assertEqual(er.run_ai(FakeClient([good]), rows[:1], "m", out), (1, 0))
            client = FakeClient([good])
            self.assertEqual(er.run_ai(client, rows, "m", out), (1, 0))
            self.assertEqual(len(client.calls), 1)
            self.assertEqual(len(er.read_answers(out)), 2)

    def test_refused_answer_is_not_counted(self):
        good = {"label": "method_only", "quote": "x", "reason": ""}
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "ai.jsonl"
            client = FakeClient([good], stop_reason="refusal")
            self.assertEqual(er.run_ai(client, [row(1, "x")], "m", out), (0, 1))
            self.assertEqual(er.read_answers(out), [])


class EvaluateTests(unittest.TestCase):
    def answer(self, number, label, found=True):
        return {"record_id": f"id{number}", "label": label, "quote": "q", "reason": "",
                "quote_found": found, "needs_person": not found,
                "input_tokens": 1000, "output_tokens": 100}

    def test_scores_are_counted_by_hand(self):
        rows = [row(1, "92% accurate", "measured_result"),
                row(2, "Target is 99%", "method_only"),
                row(3, "It works well", "no_evidence"),
                row(4, "We run tests", "method_only")]
        answers = [self.answer(1, "measured_result"), self.answer(2, "method_only"),
                   self.answer(3, "method_only", found=False), self.answer(4, "method_only")]
        result = er.evaluate(rows, answers, "claude-opus-5-6")
        self.assertEqual(result["ai"]["accuracy"], 0.75)
        self.assertEqual(result["simple_rule"]["accuracy"], 0.5)
        self.assertEqual(result["ai"]["per_label"]["method_only"]["precision"], 0.667)
        self.assertEqual(result["ai"]["mistakes"], {"no_evidence -> method_only": 1})
        self.assertEqual(result["quotes_found_word_for_word"], 3)
        self.assertEqual(result["sent_to_a_person"], 1)
        self.assertEqual(result["estimated_cost_usd"], 0.024)

    def test_missing_human_labels_stop_the_score(self):
        with self.assertRaises(ValueError):
            er.evaluate([row(1, "x")], [self.answer(1, "method_only")], "m")

    def test_small_samples_give_a_wide_range(self):
        self.assertEqual(er.likely_range(32, 40), [0.652, 0.895])


if __name__ == "__main__":
    unittest.main()
