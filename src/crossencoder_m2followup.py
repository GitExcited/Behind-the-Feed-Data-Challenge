"""
Standalone follow-up to Milestone 2 feedback (NOT part of Milestone 4 -- kept in its own file,
its own output folder, its own background run, deliberately not wired into src/hitl.py,
src/continual.py or any Milestone 4 notebook):

  "It would be interesting to see how transformer cross-encoders perform also for certain
  task specific cases -- you can unfreeze the last two layers, or check what are its contents
  and replace it with something else, to create another good comparison to have a bit more
  experimental depth."

This trains two cross-encoder configurations on the same headline-pair data Milestone 2 used,
and compares them against the already-recorded v1 bi-encoder numbers (src/robustness.load_m2())
instead of retraining or touching the bi-encoder:

  full      -- every transformer layer trainable (the natural cross-encoder baseline)
  last2     -- every transformer layer frozen except the final two, per the feedback's
               suggestion -- cheaper to fine-tune, tests whether most of the useful adaptation
               lives in the top layers for this task

Trained with a hand-rolled loop (plain `transformers`, AdamW + linear warmup, early stopping on
val PR-AUC), matching src/robustness.py's own train_biencoder() style, rather than
sentence-transformers' newer CrossEncoderTrainer wrapper (its tokenizer auto-loading failed on
the first base model tried here -- a plain AutoModelForSequenceClassification + AutoTokenizer is
more robust and keeps this follow-up dependency-free of that wrapper).

"Check what are its contents" is addressed by `describe_model()`, which logs the cross-encoder's
architecture (layer count, hidden size, parameter count, which ones are trainable) before
training -- a full layer-replacement experiment (swapping a transformer layer for something
else) is scoped out given the Milestone 4 deadline and logged honestly as not attempted, rather
than silently skipped.

Fairness: trains on the FULL ~21,900-pair training set, same 3 epochs / early-stopping-on-val-PR-AUC
regime as the bi-encoder's own train_biencoder() (src/robustness.py), so the comparison against the
v1 bi-encoder is a true like-for-like head-to-head on identical data -- not a subsampled cross-encoder
vs. a fully-trained bi-encoder. This is CPU-only and slow (full data, two configs); run in background.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from src.robustness import load_pairs, load_m2, best_threshold, evaluate, ece, SEED
from src.embeddings import clean_headline

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "milestone2_followup" / "crossencoder"
MODELS = ROOT / "models" / "crossencoder_followup"
BASE_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"  # same family as the project's bi-encoder
SUBSAMPLE_N = None       # None = full train set (fair head-to-head vs. the fully-trained bi-encoder)
EPOCHS = 3
PATIENCE = 1
BATCH_SIZE = 16
MAX_LENGTH = 64
LR = 2e-5


def describe_model(model, tag: str) -> dict:
    """"Check what are its contents": log architecture + trainable-parameter counts before training."""
    n_layers = model.config.num_hidden_layers
    hidden = model.config.hidden_size
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    info = {"tag": tag, "base_model": BASE_MODEL, "n_layers": n_layers, "hidden_size": hidden,
            "total_params": total, "trainable_params": trainable,
            "trainable_share": round(trainable / total, 4)}
    print(f"[{tag}] {n_layers} layers, hidden={hidden}, "
          f"{trainable:,}/{total:,} params trainable ({info['trainable_share']:.1%})")
    return info


def freeze_all_but_last_n(model, n: int = 2):
    """Per the feedback: unfreeze only the last n transformer layers (plus the classification
    head, always trainable); everything else -- embeddings and earlier layers -- frozen."""
    for p in model.parameters():
        p.requires_grad_(False)
    layers = model.base_model.encoder.layer
    for layer in layers[-n:]:
        for p in layer.parameters():
            p.requires_grad_(True)
    for name, p in model.named_parameters():
        if "classifier" in name or "pooler" in name:
            p.requires_grad_(True)
    return model


def _batches(n, bs, rng):
    order = rng.permutation(n)
    for s in range(0, n, bs):
        yield order[s:s + bs]


def _predict(model, tok, a, b, batch_size=64):
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(a), batch_size):
            enc = tok(a[s:s + batch_size], b[s:s + batch_size], truncation=True, padding=True,
                      max_length=MAX_LENGTH, return_tensors="pt")
            logits = model(**enc).logits.squeeze(-1)
            out.append(torch.sigmoid(logits).numpy())
    return np.concatenate(out)


def score_test(model, tok, test_df: pd.DataFrame) -> dict:
    a = [clean_headline(h) for h in test_df.headline_a]
    b = [clean_headline(h) for h in test_df.headline_b]
    probs = _predict(model, tok, a, b)
    y = test_df.label.values
    t = best_threshold(y, probs)
    m = evaluate(y, probs, t)
    e, _ = ece(y, probs)
    return {**m, "ece": e, "threshold": t}


def train_one(tag: str, train_df, val_df, freeze_last_n: int = None, seed: int = SEED) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=1)
    if freeze_last_n is not None:
        freeze_all_but_last_n(model, freeze_last_n)
    model_info = describe_model(model, tag)

    n = len(train_df) if SUBSAMPLE_N is None else min(SUBSAMPLE_N, len(train_df))
    sub = train_df.sample(n=n, random_state=seed).reset_index(drop=True)
    A = [clean_headline(h) for h in sub.headline_a]
    B = [clean_headline(h) for h in sub.headline_b]
    y = sub.label.values.astype(np.float32)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
    steps_per_epoch = int(np.ceil(len(sub) / BATCH_SIZE))
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps_per_epoch * EPOCHS), steps_per_epoch * EPOCHS)
    loss_fn = nn.BCEWithLogitsLoss()

    va = [clean_headline(h) for h in val_df.headline_a]
    vb = [clean_headline(h) for h in val_df.headline_b]
    vy = val_df.label.values

    rng = np.random.default_rng(seed)
    best_pr_auc, bad, best_epoch, t0, history = -1.0, 0, 0, time.perf_counter(), []
    best_state = None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for idx in _batches(len(sub), BATCH_SIZE, rng):
            enc = tok([A[i] for i in idx], [B[i] for i in idx], truncation=True, padding=True,
                      max_length=MAX_LENGTH, return_tensors="pt")
            labels = torch.tensor(y[idx])
            logits = model(**enc).logits.squeeze(-1)
            loss = loss_fn(logits, labels)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()

        probs = _predict(model, tok, va, vb)
        m = evaluate(vy, probs, best_threshold(vy, probs))
        history.append({"epoch": epoch, "minutes": (time.perf_counter() - t0) / 60, **m})
        print(f"[{tag}] epoch {epoch}: val F1 {m['f1']:.4f}, PR-AUC {m['pr_auc']:.4f}")
        if m["pr_auc"] > best_pr_auc:
            best_pr_auc, bad, best_epoch = m["pr_auc"], 0, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    minutes = (time.perf_counter() - t0) / 60
    print(f"[{tag}] training done in {minutes:.2f} min, best epoch {best_epoch}")

    save_dir = MODELS / tag
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_dir)
    tok.save_pretrained(save_dir)

    return model, tok, {"tag": tag, "minutes": round(minutes, 2), "best_epoch": best_epoch, **model_info}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = load_pairs()
    train, val, test = pairs["train"], pairs["val"], pairs["test"]
    n_used = len(train) if SUBSAMPLE_N is None else min(SUBSAMPLE_N, len(train))
    print(f"train pool: {len(train)} pairs (using {n_used} per run -- full set, fair vs. bi-encoder v1), "
          f"val: {len(val)}, test: {len(test)}")

    m2 = load_m2()
    biencoder_test = m2["pairs"].get("v1", {}).get("test", {})
    if biencoder_test:
        print(f"bi-encoder v1 (Milestone 2, reused not retrained) test F1={biencoder_test.get('f1'):.4f}, "
              f"PR-AUC={biencoder_test.get('pr_auc'):.4f}")
    else:
        print("bi-encoder v1 Milestone 2 reference metrics not found -- comparison table will show NaN for it.")

    runs = [("full", None), ("last2", 2)]
    rows = []
    for tag, freeze_n in runs:
        model, tok, train_meta = train_one(tag, train, val, freeze_last_n=freeze_n)
        test_metrics = score_test(model, tok, test)
        rows.append({**train_meta, **test_metrics})
        print(f"[{tag}] test F1={test_metrics['f1']:.4f}, PR-AUC={test_metrics.get('pr_auc', float('nan')):.4f}, "
              f"ECE={test_metrics['ece']:.4f}")
        del model

    cmp_df = pd.DataFrame(rows)
    cmp_df.to_csv(OUT / "crossencoder_comparison.csv", index=False)

    summary = {
        "note": "Follow-up to Milestone 2 feedback, kept separate from Milestone 4 deliverables. "
                "Trained on the full train set (fair head-to-head vs. the fully-trained bi-encoder v1), "
                "superseding an earlier 6000-pair-subsample run.",
        "train_n_used": n_used, "epochs": EPOCHS,
        "layer_replacement_experiment": "not attempted -- scoped out given the Milestone 4 deadline, "
                                         "logged honestly rather than silently skipped",
        "biencoder_v1_reference_test": biencoder_test,
        "crossencoder_runs": rows,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nwrote {OUT / 'crossencoder_comparison.csv'} and {OUT / 'summary.json'}")


if __name__ == "__main__":
    main()
