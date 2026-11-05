"""Build the human-readable results and reconcile usage after all stages finish."""

import csv
import json
from contextlib import closing
import sqlite3
from collections import Counter
from statistics import mean
import numpy as np
from run import EVAL, HOLD, OUT, TRAIN, base, data, save, summary
from history import DIRS, SUITE, previous_luna_runs
from meter import LIMIT, RATES


def read(name):
    return json.loads((OUT / name).read_text())


def paired_interval(records, baseline, primary, seed=27):
    """Student-cluster paired percentile interval for the difference of two QWKs."""
    students = sorted({r["student"] for r in records})
    index = {s: i for i, s in enumerate(students)}
    cells = np.zeros((len(students), 2, 3, 3), dtype=int)
    for r, a, b in zip(records, baseline, primary, strict=True):
        cells[index[r["student"]], 0, r["target"], a] += 1
        cells[index[r["student"]], 1, r["target"], b] += 1
    draw_counts = np.random.default_rng(seed).multinomial(
        len(students), np.full(len(students), 1 / len(students)), size=5000
    )
    tables = np.einsum("bs,smij->bmij", draw_counts, cells)
    distances = (np.arange(3)[:, None] - np.arange(3)[None, :]) ** 2
    observed = np.einsum("bmij,ij->bm", tables, distances)
    expected = np.einsum(
        "bmi,bmj,ij->bm", tables.sum(axis=3), tables.sum(axis=2), distances
    ) / tables.sum(axis=(2, 3))
    valid = (expected > 0).all(axis=1)
    kappas = 1 - observed[valid] / expected[valid]
    lower, upper = np.quantile(kappas[:, 1] - kappas[:, 0], [0.025, 0.975])
    return {
        "students": len(students),
        "valid_draws": int(valid.sum()),
        "lower": float(lower),
        "upper": float(upper),
    }


def main():
    first_results = read("results.json")["results"]
    results = first_results.copy()
    results.update(read("qwk_pass/results.json")["results"])
    history = read("historical.json")
    lock = read("lock.json")
    second_lock = read("qwk_pass/lock.json")
    primary = second_lock["selected"]
    gate = read("adjudication_dev.json")
    previous = previous_luna_runs(history)
    save(OUT / "previous_luna_runs.json", previous)
    with closing(sqlite3.connect(OUT / "usage.sqlite")) as db:
        stage_costs = db.execute(
            "SELECT stage,state,COUNT(*),SUM(input),SUM(cached),SUM(output),SUM(usd) FROM calls GROUP BY stage,state ORDER BY stage,state"
        ).fetchall()
    assert stage_costs and all(s[1] != "pending" for s in stage_costs), (
        "Wait for active requests"
    )
    cost = sum(s[-1] for s in stage_costs if s[1] in ("ok", "incomplete"))
    unknown = sum(s[-1] for s in stage_costs if s[1] == "unknown")
    save(
        OUT / "cost.json",
        {
            "usage_usd": cost,
            "unknown_request_reservation_usd": unknown,
            "total_upper_bound_usd": cost + unknown,
            "dispatch_ceiling_usd": LIMIT,
            "rates_per_million_input_cached_output": RATES,
            "source": "OpenAI Responses usage and cached-token counts at installed LiteLLM standard-tier rates",
            "stages": [
                dict(
                    zip(
                        (
                            "stage",
                            "state",
                            "requests",
                            "input_tokens",
                            "cached_tokens",
                            "output_tokens",
                            "usd",
                        ),
                        s,
                    )
                )
                for s in stage_costs
            ],
        },
    )
    rows = []
    for ds in EVAL:
        historical = max((v, k) for k, v in previous[ds].items())
        current = max((results["prior_" + n][ds]["qwk"], n) for n in TRAIN)
        historical_author = (
            SUITE
            / "author_zero_shot_roars_v2_luna_medium_20260920"
            / ("original" if ds == "manual" else DIRS.get(ds, ds))
            / "summary.json"
        )
        medium = json.loads(historical_author.read_text())["results"][0]
        row = {
            "evaluation": ds,
            "n": results[primary][ds]["n"],
            "author_current": results["author"][ds]["qwk"],
            "author_medium_historical": medium["qwk"],
            "author_medium_n": medium["n_scored_rows"],
            "first_pass_seed": first_results[lock["selected"]][ds]["qwk"],
            "historical_best": historical[0],
            "historical_best_source": historical[1],
            "prior_manual_current": results["prior_manual"][ds]["qwk"],
            "prior_context_current": results["prior_gpt4o_context"][ds]["qwk"],
            "prior_qwen_current": results["prior_qwen3asr"][ds]["qwk"],
            "prior_best_current": current[0],
            "prior_best_current_source": current[1],
            **{n: results[n][ds]["qwk"] for n in [*TRAIN, "median"]},
            "locked_primary": results[primary][ds]["qwk"],
            "delta_vs_historical_best": results[primary][ds]["qwk"] - historical[0],
            "delta_vs_prior_best_current": results[primary][ds]["qwk"] - current[0],
        }
        rows.append(row)
    with (OUT / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    wins = sum(r["delta_vs_historical_best"] > 0 for r in rows)
    prior_wins = sum(r["delta_vs_prior_best_current"] > 0 for r in rows)
    lines = [
        "# Cross-modality GEPA experiment",
        "",
        f"The training-only validation procedure selected **{primary}**. It exceeded the strongest historical individual GEPA prompt on **{wins}/6** datasets and the strongest of the three rerun previous prompts on **{prior_wins}/6**.",
        "",
        f"| Eval | N | Author, current | Best historical | Best previous, current | Manual | GPT-4o context | Qwen3ASR | Locked {primary} | Primary minus historical |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        vals = [
            r[k]
            for k in (
                "author_current",
                "historical_best",
                "prior_best_current",
                "manual",
                "gpt4o_context",
                "qwen3asr",
                "locked_primary",
            )
        ]
        lines.append(
            "| "
            + r["evaluation"]
            + " | "
            + str(r["n"])
            + " | "
            + " | ".join(f"{v:.4f}" for v in vals)
            + f" | {r['delta_vs_historical_best']:+.4f} |"
        )
    single = max(TRAIN, key=lambda n: mean(results[n][ds]["qwk"] for ds in EVAL))
    lines += [
        "",
        f"Among individual new prompts, {single} had the highest observed six-dataset mean QWK ({mean(results[single][ds]['qwk'] for ds in EVAL):.4f}). That is a retrospective comparison. For prospective use the experiment selected {primary} on the training panel. Its external mean was {mean(r['locked_primary'] for r in rows):.4f}, versus {mean(r['first_pass_seed'] for r in rows):.4f} for the common first-pass rubric.",
        "",
        "Historical best is the largest full-coverage score among the original six GEPA/Luna prompts, their v2 runs, the previous generalizability variants and the longer Parakeet GEPA run where available. Each dataset can have a different historical winner. The previous-current column takes the strongest of the original three source prompts rerun with the current API. The median vote is computed row by row. The CSV also includes the earlier author prompt at medium reasoning.",
        "",
        "## Training and selection",
        "",
        "Each requested source had a separate 800-metric-call DSPy GEPA search with Pareto selection, merge disabled, reflection minibatches of 12, seed 27 and 12 workers. Luna scored at reasoning none during search. Sol reflected at medium effort. The reflection pool was downsampled to equal counts of each label. Group holdouts were identical across all three transcript sources: "
        + ", ".join(HOLD)
        + ".",
        "",
        "GEPA used ordinal utility on 48 source validation rows. The top four candidates plus the seed were reranked by average QWK across 96 held-out training rows per source (32 per held-out question). For each source the winning prompt was also tested at low reasoning. The same panel selected between the three winners and their median vote.",
        "",
        f"All three first-pass searches retained the seed rubric, with macro QWK {lock['dev_macro_qwk']['manual']:.4f}. They disagreed on {sum(gate['disagreements'].values())} of 288 validation transcripts.",
        "",
        "In the second pass each modality started from its best first-pass revision. Luna scored at low effort. GEPA ran with a 400-call budget, seed 53, Pareto selection, natural class frequencies and minibatches of eight. Sol reflected at medium effort. For a target kappa of 0.84 the search rewarded a candidate's expected chance squared error times 0.16 minus its observed squared error. Averaged over the calibration distribution, the sign of that objective indicates whether QWK exceeds 0.84. The top three candidates plus the warm start were ranked by actual macro QWK on the original training validation panel.",
        "",
        f"The continuation compared these three source winners, their median and the original seed on {second_lock['fresh_rows_per_source']} additional training answers per modality. Each answer was matched across the three transcripts and excluded if its student–question pair appeared in the first validation panel. Students can recur on other questions. Sol at low effort also graded {sum(second_lock['disagreements'].values())} disagreement transcripts with the seed rubric. It qualified only with a macro gain of at least 0.003 and no modality loss above 0.02 versus the best simpler option. The strongest simpler option scored {second_lock['ranks'][second_lock['selected_before_disagreements']]['macro']:.4f}, Sol scored {second_lock['ranks']['adjudicated']['macro']:.4f}, and the selected procedure was {primary}. Candidate decisions used training files only.",
        "",
        "| Training source | Candidate | Reasoning | Dev macro QWK | Prompt | Config and all candidates |",
        "|---|---:|---|---:|---|---|",
    ]
    for name in TRAIN:
        folder = "qwk_pass/" + name
        w = read(folder + "/selected.json")
        lines.append(
            f"| {name} | {w['index']} | {w['effort']} | {w['macro']:.4f} | [Instruction]({folder}/optimized_instruction.txt) | [Config]({folder}/config.json) · [Pool]({folder}/pool.json) · [Ranking]({folder}/ranking.json) |"
        )
    lines += [
        "",
        "The deployment recipe includes a deterministic zero for an empty student answer, the saved compiled DSPy program, and its selected Luna reasoning effort. The historical programs used their original scoring path with reasoning none. Repeated identical model requests were reused from the experiment cache.",
        "",
        "## Cost",
        "",
        f"**${cost:.4f}** in recorded token usage across {sum(s[2] for s in stage_costs):,} dispatches, including preflight and cache discounts. Unresolved charges were bounded by an additional ${unknown:.4f}. The runner used the default service tier, disabled SDK retries and reserved an upper bound for every in-flight request. The dispatch ceiling was ${LIMIT:.2f}.",
        "",
        "[Cost by stage](cost.json) · [Final training selection](qwk_pass/lock.json) · [Second-pass results](qwk_pass/results.json) · [First-pass results and baseline reruns](results.json) · [Comparison CSV](comparison.csv) · [Historical replay](historical.json) · [Previous GEPA/Luna scores by run](previous_luna_runs.json)",
        "",
        "The evaluation covers four questions absent from the eight training questions, on the same two stories. All 131 manual evaluation students recur in the training set. For the two ASR training sources, 125 of 126 evaluation students recur. These data measure transfer to new questions and transcripts within the same stories. Generalization to new passages needs a separate benchmark. Prior analyses in this workspace had already inspected some evaluation examples. This experiment selected candidates using training files and ran the two-stage procedure once.",
    ]
    lines.extend(
        [
            "",
            "## Paired scoring changes",
            "",
            "These counts compare the locked primary with the strongest contemporaneous prior prompt on each dataset. A severe miss changes a human 0 to a 2 or a human 2 to a 0.",
            "",
            "| Eval | Prior source | Exact scores gained | Exact scores lost | Severe misses, prior | Severe misses, primary |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    pairs = {}
    fixed = max(
        TRAIN, key=lambda n: mean(results["prior_" + n][ds]["qwk"] for ds in EVAL)
    )
    intervals = {}
    new = read("qwk_pass/eval_" + primary + ".json")
    for r in rows:
        ds = r["evaluation"]
        old = read("eval_prior_" + r["prior_best_current_source"] + ".json")[ds]
        records = data(EVAL[ds])
        assert summary(records, new[ds]) == results[primary][ds]
        fixed_predictions = read("eval_prior_" + fixed + ".json")[ds]
        intervals[ds] = paired_interval(records, fixed_predictions, new[ds])
        counts = Counter(
            (row["target"], a, b)
            for row, a, b in zip(records, old, new[ds], strict=True)
        )
        assert all(y in (0, 1, 2) for triple in counts for y in triple)
        gained = sum(n for (y, a, b), n in counts.items() if a != y and b == y)
        lost = sum(n for (y, a, b), n in counts.items() if a == y and b != y)
        severe_old = sum(n for (y, a, b), n in counts.items() if abs(a - y) == 2)
        severe_new = sum(n for (y, a, b), n in counts.items() if abs(b - y) == 2)
        lines.append(
            f"| {ds} | {r['prior_best_current_source']} | {gained} | {lost} | {severe_old} | {severe_new} |"
        )
        pairs[ds] = {
            "prior": r["prior_best_current_source"],
            "transitions": [
                {"gold": y, "prior": a, "primary": b, "n": n}
                for (y, a, b), n in sorted(counts.items())
            ],
        }
    save(OUT / "score_changes.json", pairs)

    def aligned(ds):
        rs = data(EVAL[ds])
        lookup = {
            (base.canonical_group_key(r["group_key"]), r["student"]): (r["target"], p)
            for r, p in zip(rs, new[ds], strict=True)
        }
        if len(lookup) != len(rs):
            raise ValueError(f"Repeated student and question in {ds}")
        return lookup

    manual_scores = aligned("manual")
    transfer = {}
    for ds in EVAL:
        if ds == "manual":
            continue
        other = aligned(ds)
        matched = sorted(manual_scores.keys() & other.keys())
        # Preserve only comparisons with the same human reference.
        triples = [
            (manual_scores[k][0], manual_scores[k][1], other[k][1])
            for k in matched
            if manual_scores[k][0] == other[k][0]
        ]
        transfer[ds] = {
            "matched_rows": len(matched),
            "matched_same_label": len(triples),
            "manual_exact_asr_under": sum(a == y and b < y for y, a, b in triples),
            "manual_exact_asr_over": sum(a == y and b > y for y, a, b in triples),
            "asr_exact_manual_wrong": sum(b == y and a != y for y, a, b in triples),
            "same_prediction": sum(a == b for y, a, b in triples),
        }
    save(OUT / "matched_transcripts.json", transfer)
    lines.extend(
        [
            "",
            "## Same answers across transcripts",
            "",
            "For each ASR dataset, the comparison pairs the same student, question, and human score with the manual transcript. Counts reflect the frozen scorer on both inputs.",
            "",
            "| ASR source | Matched | Manual correct, ASR underscored | Manual correct, ASR overscored | ASR correct, manual missed |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for ds, t in transfer.items():
        lines.append(
            f"| {ds} | {t['matched_same_label']} | {t['manual_exact_asr_under']} | {t['manual_exact_asr_over']} | {t['asr_exact_manual_wrong']} |"
        )
    diagnostics = {}
    for phase, prefix in (("ordinal", ""), ("qwk_target", "qwk_pass/")):
        diagnostics[phase] = {}
        for source in TRAIN:
            path = OUT / prefix / source / "search/run_log.json"
            if path.exists():
                log = json.loads(path.read_text())
                diagnostics[phase][source] = {
                    "logged_iterations": len(log),
                    "proposals_with_batch_scores": sum(
                        "new_subsample_scores" in step for step in log
                    ),
                    "accepted_revisions": sum(
                        "new_program_idx" in step for step in log
                    ),
                    "candidates_including_initial": len(
                        read(prefix + source + "/pool.json")
                    ),
                }
    if any(diagnostics.values()):
        save(OUT / "search_diagnostics.json", diagnostics)
    save(
        OUT / "paired_intervals.json",
        {
            "fixed_prior_source": fixed,
            "seed": 27,
            "draws": 5000,
            "intervals": intervals,
        },
    )
    lines.extend(
        [
            "",
            f"Mean QWK across the six evaluation sets was {mean(r['locked_primary'] for r in rows):.4f} for the locked primary and {mean(r['historical_best'] for r in rows):.4f} for the best-per-dataset historical comparison. [Score transitions by human label](score_changes.json).",
            "",
            f"The strongest single prior prompt on the current rerun, by mean QWK, was {fixed} at {mean(results['prior_' + fixed][ds]['qwk'] for ds in EVAL):.4f}. [Paired 95% intervals](paired_intervals.json) compare the primary to this fixed prompt using 5,000 student-level resamples within each dataset. The intervals are descriptive and unadjusted for selection or multiple comparisons.",
        ]
    )
    lines.extend(
        [
            "",
            f"The paired intervals included zero on {sum(v['lower'] <= 0 <= v['upper'] for v in intervals.values())} of six datasets. The archived author zero-shot run with Luna at medium reasoning averaged {mean(r['author_medium_historical'] for r in rows):.4f}. Improvements over the none-effort baselines combine reasoning and prompt changes.",
        ]
    )
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:13]), f"\nAccounted USD {cost:.4f}")


if __name__ == "__main__":
    main()
