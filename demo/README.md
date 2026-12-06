# Project demo page

A two-screen static overview for recruiters and reviewers: what the project
did, and the three main findings. Plain HTML and CSS, no JavaScript; it shows
saved results only and never calls a model.

Live: https://aavideora.github.io/Short-Answer-Scoring-Pipeline/

To preview locally from the repository root:

```bash
python3 -m http.server 8000
```

Then open `http://localhost:8000/demo/`.

QWK values come from
`outputs/prompt_evaluation/dspy_gepa_suite_luna_none_20260918T005324Z/significance.csv`.
Per-question error rates are derived from the saved `dspy_author_zero_shot`
prediction files in the same folder.

**To add the paper link:** in `index.html`, set the `href` of the
"Read the paper" button and remove its `hidden` attribute (marked
`TODO: PAPER_URL`), and add a link in the footer.
