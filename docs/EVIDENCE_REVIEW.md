# AI evidence review

**Status: in progress.** The code, tests and 60-record sample are ready. No human labels or AI results exist yet, so there is no accuracy figure to report.

## The question

The main audit checks whether a record has text about performance. On 25 December 2026, 143 of 162 records did. Having text is not the same as giving a result. This part asks: **does the text state an actual result, or only talk about performance?**

| Label | Meaning |
|---|---|
| `measured_result` | States an actual result for the tool |
| `method_only` | Says how performance is checked, or gives a target, but no result |
| `no_evidence` | Gives neither |

## How it works

1. **Sample.** 60 different texts are picked at random with a fixed seed: 20 for development and 40 for the final test.
2. **Human labels.** A person labels all 60 before seeing any AI answer. This is the answer key.
3. **AI labels.** An AI model labels the same texts. It must also copy the passage that supports its answer.
4. **Quote check.** Code checks that each passage really appears in the source text. If it does not, the record is sent to a person.
5. **Score.** The AI model is compared with the human labels, and with a simple rule that treats any number as a result. If the AI model does not clearly beat the rule, it is not worth its cost.

The prompt may only be changed using the 20 development records. The 40 test records are scored once, at the end.

## Run it

```bash
python -m pip install -e ".[ai]"
python -m atrs_audit.evidence_review sample                  # already done
# fill in human_label in data/evidence_review/labels.csv
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
python -m atrs_audit.evidence_review ai --split dev
python -m atrs_audit.evidence_review evaluate --split dev
```

Repeat the last two commands with `--split test` once the prompt is final. Use `--model` to compare models. If you change the prompt, raise `PROMPT_VERSION` so old answers are not reused.

The AI step sends public GOV.UK text to a paid service. The tests use a stand-in and cost nothing.

## Limits

- 40 test records is a small sample, so results are reported with a 95% range.
- One person writes the labels. A second person labelling some of them would show how clear the definitions are.
- The labels describe the published text. They do not show whether a tool works well.
- The first 20 records are used to improve the prompt, so their score will look better than it should.
