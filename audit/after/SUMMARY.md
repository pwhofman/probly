# Audit after cleanup (Day 3)

Commit: f7046f9f (2026-11-30, "Merge pull request #73") - main after all cleanup PRs
Measured: 2026-11-30 by Elçin (T5), same MacBook Pro as Day 1 (macOS, zsh)
Before: audit/before/SUMMARY.md (commit 33cc81ac)

| Metric | Before (Day 1) | After | Raw file |
|---|---|---|---|
| Pre-commit (Ruff, ty, backend naming) | Pass | Pass | prek.txt |
| Excluded from Ruff and ty | 2 files + 2 folders | 0 files + 1 folder (notebooks) | lint_exclusions.txt |
| Experiment tests | 304 passed, 1 skipped, 50.7 s | 488 passed, 2 skipped, 43.6 s | tests.txt |
| Experiment tests run in CI | no | yes (.github/workflows/ci-llm-probly.yml, #71) | - |
| Coverage of imported code | 86% (5,273 stmts, 716 missed) | 90% (7,986 stmts, 759 missed) | tests.txt |
| Scripts without any test | 12 | 1 (bench_self_eval.py, new) | untested_scripts.txt |
| Public functions without docstring (D103, common/ + scripts/) | 10 | 1 | docstrings.txt |
| noqa / type: ignore comments | 49 | 53 (code 35 -> 33, tests 11 -> 20, archive 3 -> 0) | noqa.txt |
| Role codes in .py and .md files (plan scope) | 277 | 62 (see notes) | role_codes.txt |
| Role codes incl. archive/ and results/ | 378 | 175 | role_codes.txt |
| Role codes in configs/*.yaml | 11 | 0 | - |
| Open / stale merged branches | 12 / 33 | 8 / 51 (deletion pending) | branches_open.txt, branches_merged.txt |
| p_true_empirical s/question (1.5B, TriviaQA 200) | 2.25 | 1.59 (10 model calls) | results/qwen1.5b/triviaqa_200/p_true_empirical.json |
| README lines | 311 | 221 | readme_lines.txt |
| Regression run (cache/NLI methods) | - | 28/28 identical | regression.txt |

## Notes
- Same commands and scopes as Day 1, checked on the Day 1 commit: the role-code regex gives 378
  there, the noqa count 49, D103 in common/ + scripts/ 10.
- Role codes: of the 125 matches outside archive/ and results/, 63 are not role codes: the
  glossary docs/names.md (51, kept on purpose), "ROUGE-L F1" (2) and the test strings "A0/A1/A2"
  (10). The 62 real ones are in check_nli_equivalence.py + test_nli_equivalence.py (57, NLI path
  names used as keys) and the API from #39 (5). Asked the owner to rename them.
- D103: Day 1 counted common/ and scripts/ only. With tests/ and notebooks/ the count is 431
  (304 at Day 1); test functions do not get docstrings.
- noqa: the increase is in tests/ (184 new tests); in the code itself it went down.
- Untested scripts: 9 of the 12 now have tests (85-100%), 3 were deleted (baseline_likelihood,
  compare_nli, make_readme_demo). generate.py, manual_check.py, c4_verbalized_prompt.py and
  hybrid_from_results.py are only partly covered (33-46%); full tests need a model (later).
- Branches: squash-merged branches show as "not merged" in git. Merged branches are deleted with
  the merger at the end.
- CI: "LLM-probly Experiment Tests" and "Docs CI" are green on main. "Pull Request Checks" failed
  on 7b53db92 and f97b0357 because of GitHub infrastructure (macOS runner not acquired, internal
  server error), not because of a test failure; re-run requested.
- Not measured: non-English files (manual check, T3). Fresh-README test: done on Day 3 (~27 min
  from clone to first result), findings in #130.
