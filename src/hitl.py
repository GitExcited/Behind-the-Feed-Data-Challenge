"""
Milestone 4, Part 2.4: human-in-the-loop (HITL) / active-learning simulation.

Builds on src/robustness.py (same Pipeline, abstention band and metrics as Milestone 3's
Section 2/3) so "querying a human" plugs into infrastructure that is already fit and
reported, rather than a second, possibly-inconsistent uncertainty signal.

  "Synthetic" human labels are the real labels already in data/pairs/test.csv: a pair's
  label is withheld from the model until it is "queried", then revealed to it -- an
  honest simulation of a human annotator, not fabricated data.

  pool / eval split   split_pool_eval()           -- pairs available to query vs. a fixed
                                                       held-out set that is never queried
  the update itself    run_cycles()                -- recalibration only (threshold +
                                                       Platt refit), no encoder retraining,
                                                       so every cycle costs a
                                                       LogisticRegression fit, not a
                                                       CPU/GPU training run
  plotting             plot_hitl_curves()
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.robustness import Pipeline, BiEncoder, V2_PATH, SEED, evaluate, ece, selective, abstain_band
from src.adaptation import resample_prior

# A real front page has ~24% same-story pairs vs. ~47% in the labeled train/val/test split
# (Milestone 3, Section 4.3b) -- the deployed threshold/Platt fit is calibrated for the
# labeled split's prior, not this. We reuse that already-measured shift as the reason a
# human-in-the-loop update is needed at all, instead of inventing a separate one.
FRONT_PAGE_SAME_STORY_SHARE = 0.24


def split_pool_eval(test_df: pd.DataFrame, eval_frac: float = 0.3, seed: int = SEED):
    """Split the test-period stream into a `pool` (pairs available to query) and a fixed
    `eval` set (never queried, used to check whether updates actually generalize rather
    than just memorizing the queried pairs). Stratified by label so both sets keep a
    realistic same/different-story mix regardless of eval_frac."""
    pool_parts, eval_parts = [], []
    for label, group in test_df.groupby("label"):
        rng = np.random.default_rng(seed + int(label))
        idx = rng.permutation(len(group))
        n_eval = int(round(eval_frac * len(group)))
        eval_parts.append(group.iloc[idx[:n_eval]])
        pool_parts.append(group.iloc[idx[n_eval:]])
    pool_df = pd.concat(pool_parts).sample(frac=1, random_state=seed).reset_index(drop=True)
    eval_df = pd.concat(eval_parts).sample(frac=1, random_state=seed).reset_index(drop=True)
    return pool_df, eval_df


def shift_to_front_page_prior(pool_df: pd.DataFrame, eval_df: pd.DataFrame,
                               pi: float = FRONT_PAGE_SAME_STORY_SHARE, seed: int = SEED):
    """Resample pool and eval to the real front-page same-story share (Milestone 3,
    Section 4.3b's own `resample_prior`, reused rather than re-derived) -- the reason the
    deployed val-calibrated pipeline is measurably stale on this data, and a HITL update
    has something real to fix."""
    pool_shifted = resample_prior(pool_df, pi, len(pool_df), seed)
    eval_shifted = resample_prior(eval_df, pi, len(eval_df), seed + 1)
    return pool_shifted, eval_shifted


def fit_deployed_pipeline(calib_df: pd.DataFrame, model_path=V2_PATH, sanitize: bool = True) -> Pipeline:
    """The actually-deployed pipeline -- v2 (noise-augmented) + the Milestone 3 input sanitizer,
    on by default, matching src/continual.py's new default (`reg.init(..., sanitize=True)`) --
    threshold + Platt calibration fit on whatever `calib_df` is given: the full validation set
    for a one-off deployed-pipeline check, or a small seed + human-provided labels for the HITL
    cycles below. Threshold is computed on the unsanitized scores first (the sanitizer is an
    input filter and should not move the decision rule, same convention as continual.py's own
    fit_pipeline()); sanitized scores are then calibrated against that fixed threshold."""
    raw_pipe = Pipeline(BiEncoder(model_path, "v2"), sanitize_inputs=False, name="v2").fit(calib_df)
    if not sanitize:
        return raw_pipe
    return Pipeline(raw_pipe.scorer, sanitize_inputs=True, name="v2").fit(calib_df, threshold=raw_pipe.threshold)


def load_card_lookup() -> dict:
    """(timestamp, edition, headline) -> card id, rebuilt the same way src/build_pairs.py
    derives cards from the raw front-page scrape (main snapshots, Top Stories sections,
    cards with 2+ articles). data/pairs/*.csv itself drops the card id once pairs are
    built, so this is the only way to get it back -- needed for Section 2.3's "limit the
    number of pairs per card" diversity cap, which can't be done on the pairs file alone."""
    fp = Path(__file__).resolve().parents[1] / "data" / "google_news_front_page"
    snaps = pd.read_csv(fp / "snapshots.csv", dtype={"timestamp": str})
    arts = pd.read_csv(fp / "front_page_articles.csv", dtype={"timestamp": str})
    main = snaps[(snaps.purpose != "repeat") & (snaps.exclude.astype(str).str.lower() != "true")][["timestamp", "edition"]]
    arts = arts.merge(main, on=["timestamp", "edition"], how="inner")
    arts = arts[arts.section.isin({"À la une", "Top stories"})].dropna(subset=["headline"])
    arts["n_in_card"] = arts.groupby(["timestamp", "edition", "card"])["headline"].transform("size")
    arts = arts[arts.n_in_card >= 2].drop_duplicates(["timestamp", "edition", "headline"])
    return {(r.timestamp, r.edition, r.headline): f"{r.timestamp}_{r.edition}_{r.card}"
            for r in arts.itertuples()}


def select_batch(pool_df: pd.DataFrame, pool_probs: np.ndarray, queried: np.ndarray, k: int,
                  card_lookup: dict = None, max_per_card: int = 3, max_per_outlet: int = 8,
                  min_french_share: float = 0.2) -> np.ndarray:
    """Milestone 4, Section 2.3's query strategy: rank the remaining pool by (a) disagreement
    with Google's own card grouping -- the model's current same/different call vs. `label`,
    which is Google's card assignment, visible page metadata rather than the thing a human
    review confirms -- then (b) closeness of P(same) to 0.5, and greedily fill a batch of k
    subject to diversity caps (at most `max_per_card` pairs sharing a card, at most
    `max_per_outlet` pairs touching the same outlet) and a minimum French share, same as the
    design describes. Caps are relaxed (not left unfilled) if there aren't enough distinct
    cards/outlets left in the pool to fill k pairs otherwise."""
    remaining = np.where(~queried)[0]
    uncertainty = np.abs(pool_probs[remaining] - 0.5)
    disagree = (pool_probs[remaining] >= 0.5).astype(int) != pool_df.label.values[remaining]
    ranked = remaining[np.lexsort((uncertainty, ~disagree))]  # disagreement pairs first, then most uncertain first

    def card_of(i):
        if card_lookup is None:
            return None
        return card_lookup.get((pool_df.timestamp.iat[i], pool_df.edition.iat[i], pool_df.headline_a.iat[i]))

    card_n, outlet_n, picked, french_n = {}, {}, [], 0
    for i in ranked:
        if len(picked) >= k:
            break
        c, oa, ob = card_of(i), pool_df.outlet_a.iat[i], pool_df.outlet_b.iat[i]
        if (c is not None and card_n.get(c, 0) >= max_per_card) or \
                outlet_n.get(oa, 0) >= max_per_outlet or outlet_n.get(ob, 0) >= max_per_outlet:
            continue
        picked.append(i)
        if c is not None:
            card_n[c] = card_n.get(c, 0) + 1
        outlet_n[oa], outlet_n[ob] = outlet_n.get(oa, 0) + 1, outlet_n.get(ob, 0) + 1
        french_n += pool_df.edition.iat[i] == "fr-CA"

    if len(picked) < k:  # not enough distinct cards/outlets to fill k under the caps -- relax them
        picked_set = set(picked)
        picked.extend([i for i in ranked if i not in picked_set][: k - len(picked)])

    target_fr = int(round(min_french_share * k))
    if french_n < target_fr:
        picked_set = set(picked)
        fr_candidates = [i for i in ranked if i not in picked_set and pool_df.edition.iat[i] == "fr-CA"]
        worst_first = sorted((i for i in picked if pool_df.edition.iat[i] == "en-CA"),
                              key=lambda i: list(ranked).index(i), reverse=True)
        for i_out, i_in in zip(worst_first, fr_candidates[:target_fr - french_n]):
            picked[picked.index(i_out)] = i_in

    return np.array(picked[:k])


def run_cycles(pipe: Pipeline, calib_seed_df: pd.DataFrame, pool_df: pd.DataFrame, eval_df: pd.DataFrame,
               strategy: str, n_cycles: int = 10, k_per_cycle: int = 20, seed: int = SEED,
               card_lookup: dict = None) -> pd.DataFrame:
    """
    Simulate `n_cycles` weekly rounds of: score the remaining pool, pick k_per_cycle pairs to
    query a human about (strategy = "uncertainty": Section 2.3's query strategy -- disagreement
    with Google's card plus closeness to a 50/50 call, with diversity caps -- or "random", the
    control baseline), reveal their real labels, recalibrate (threshold + Platt) on
    `calib_seed_df` plus every label collected so far, and measure F1/ECE/selective-coverage on
    the untouched eval set.

    `calib_seed_df` is deliberately small (not the full validation set): recalibrating on
    val-plus-a-few-hundred-pairs barely moves the F1-optimal threshold, since val
    outnumbers the new labels ~10 to 1 -- the queried labels need to be a real share of
    what the threshold is picked on for a HITL update to be able to change anything.

    Returns (curve, queried_df): one row per cycle (cycle 0 = the seed-only baseline,
    before any pair is queried), so the two strategies can be plotted on the same
    "metric vs. labels queried" axis; and the actual pairs queried (real columns, real
    labels -- the same shape as src/continual.py's expected batch), for feeding into a
    real encoder update afterwards instead of only ever recalibrating.
    """
    assert strategy in ("uncertainty", "random")
    rng = np.random.default_rng(seed)

    pool_scores = pipe.raw(pool_df.headline_a, pool_df.headline_b)
    pool_probs = pipe.prob(pool_scores)
    eval_scores = pipe.raw(eval_df.headline_a, eval_df.headline_b)  # the encoder never changes, so this is fixed

    queried = np.zeros(len(pool_df), dtype=bool)
    labeled_rows = []
    rows = []

    def _record(cycle, t0):
        probs_eval = pipe.prob(eval_scores)
        m = evaluate(eval_df.label.values, eval_scores, pipe.threshold)
        e, _ = ece(eval_df.label.values, probs_eval)
        band = abstain_band(pipe, calib_seed_df, coverage=0.9)
        sel = selective(eval_df.label.values, probs_eval, eval_scores, pipe.threshold, band)
        rows.append({
            "strategy": strategy, "cycle": cycle, "labels_queried": int(queried.sum()),
            "threshold": pipe.threshold, "f1": m["f1"], "precision": m["precision"], "recall": m["recall"],
            "pr_auc": m.get("pr_auc", np.nan), "ece": e, "coverage": sel["coverage"],
            "selective_f1": sel["selective_f1"], "seconds": time.perf_counter() - t0,
        })

    _record(0, time.perf_counter())  # baseline: seed-only calibration, nothing queried yet

    for cycle in range(1, n_cycles + 1):
        t0 = time.perf_counter()
        remaining = np.where(~queried)[0]
        if len(remaining) == 0:
            break
        if strategy == "uncertainty":
            pick = select_batch(pool_df, pool_probs, queried, k_per_cycle, card_lookup=card_lookup)
        else:
            pick = rng.choice(remaining, size=min(k_per_cycle, len(remaining)), replace=False)
        queried[pick] = True
        labeled_rows.append(pool_df.iloc[pick])

        calib_df = pd.concat([calib_seed_df] + labeled_rows, ignore_index=True)
        pipe.fit(calib_df)  # recalibrate threshold + Platt on the seed + every human-provided label so far

        _record(cycle, t0)

    queried_df = pd.concat(labeled_rows, ignore_index=True) if labeled_rows else pool_df.iloc[:0]
    return pd.DataFrame(rows), queried_df


def labels_to_reach(curve: pd.DataFrame, target: float, metric: str = "f1", better: str = "ge") -> float:
    """First `labels_queried` at which `curve`'s `metric` reaches `target`, or NaN if it never
    does. `better="ge"` for a higher-is-better metric (F1); `better="le"` for a lower-is-better
    one (ECE). Used to compare labeling burden between strategies: fewer labels to hit the same
    bar is better.

    Recalibration-only updates (threshold + Platt, no encoder retraining) can only move two
    things: the single scalar decision threshold, and the Platt probability mapping. PR-AUC and
    raw ranking quality cannot change at all without retraining the encoder -- so F1-at-a-single-
    threshold is a noisy way to see an active-learning effect here (one scalar, picked by argmax
    over a handful of extra points); ECE is the metric recalibration is actually best suited to
    move, and the one uncertainty-sampled (near-boundary) pairs most directly inform."""
    hit = curve[curve[metric] >= target] if better == "ge" else curve[curve[metric] <= target]
    return float(hit.labels_queried.iloc[0]) if len(hit) else float("nan")


def plot_hitl_curves(curves: pd.DataFrame, out_path, deployed_baseline_f1: float = None):
    """F1, ECE and selective coverage vs. labels queried, uncertainty vs. random sampling,
    saved to out_path (a .png). curves is the concatenation of run_cycles()'s output for
    both strategies. deployed_baseline_f1, if given, is drawn as a reference line: the
    full-val-calibrated pipeline's F1 on this same (shifted) eval set, i.e. what the
    actually-deployed model gets wrong before any human-in-the-loop update."""
    import matplotlib.pyplot as plt

    colors = {"uncertainty": "#2a6f97", "random": "#bb3e03"}
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5))
    for strategy, g in curves.groupby("strategy"):
        g = g.sort_values("labels_queried")
        axes[0].plot(g.labels_queried, g.f1, marker="o", color=colors[strategy], label=strategy)
        axes[1].plot(g.labels_queried, g.ece, marker="o", color=colors[strategy], label=strategy)
        axes[2].plot(g.labels_queried, g.coverage, marker="o", color=colors[strategy], label=strategy)
    if deployed_baseline_f1 is not None:
        axes[0].axhline(deployed_baseline_f1, color="gray", linestyle=":", linewidth=1,
                         label="deployed (full-val) pipeline, no HITL")

    for ax, title, ylabel in zip(
        axes, ["F1 on held-out eval set", "Calibration error (ECE)", "Abstention coverage"],
        ["F1", "ECE", "coverage"],
    ):
        ax.set_title(title, fontsize=14)
        ax.set_xlabel("human-labeled pairs queried", fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.legend(fontsize=10)
        ax.tick_params(labelsize=10)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.show()
    plt.close(fig)
