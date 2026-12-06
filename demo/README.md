# Project demo page

A static, single-page overview of the paper results for recruiters and reviewers:
the headline finding, real saved predictions across typed and speech-to-text
transcripts, how DSPy-GEPA optimization works, and the full result table. It
shows saved results only and never calls a model.

Live: https://aavideora.github.io/Short-Answer-Scoring-Pipeline/

To preview locally from the repository root:

```bash
python3 -m http.server 8000
```

Then open `http://localhost:8000/demo/`.

Every number and example in `app.js` is copied from files under `outputs/` and
`data/`; the source paths are listed at the top of that file.

**To add the paper link:** in `index.html`, set the `href` of the
`data-paper-link` button (marked `TODO: PAPER_URL`). The button appears once
the link is set. Add the citation in the footer as well.
