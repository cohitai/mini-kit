# Sealed real-customer test set

295 real customer messages from 1-2 star reviews in the public Olist dataset, each order replayed
as it was on the day the review was written. The expected outcome of each case was labelled by a
teacher model and checked by a second model (94% agreement on 50); see REVIEW.md for the method.

The cases and the answer key are **not published here**, so the set stays a clean test for this
project's models. Build your own with `scripts/make_sealed.py` from the Olist data (`make data`);
the results in `evals/results/sealed-*.json` show the summaries only.
