# Sealed set: label review (11 Dec 2026)

- Labels: the teacher (Gemini 3.8 Flash) read the agent's rules, the help-center index and each
  order as it was on the day the review was written, and wrote the expected outcome.
- Review: a second model (Claude) checked a random sample of 50 against the same rules.
  Agreement: 47 of 50 (94 %).
- The 3 disputes were decided by Itai (business calls, in plain English):
  - real-728dfb1d28 (defective item returned, refund overdue): hand off (escalate = true)
  - real-cb6b5f55da (counterfeit product): either answer is right (escalate = null)
  - real-cc455f5061 (complaint with no request, "but that's fine"): dropped
- Duplicates: Olist attaches one review to every order of a purchase; 4 repeated messages
  removed. Result: 295 cases.
- Sealed: run with `make eval-sealed` (summary only); never tune on its failures.
