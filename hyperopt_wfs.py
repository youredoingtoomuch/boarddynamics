import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import optuna
from optuna.samplers import TPESampler
from sklearn.model_selection import GroupKFold
from sentence_transformers import SentenceTransformer

from wfstestb import (
    ADDRESSED_MODEL_PATH,
    CONSTRUCTIVENESS_MODEL_PATH,
    CONSTRUCTIVENESS_ENCODER_PATH,
    RAW_TRANSCRIPTS_DIR,
    SENTIMENT_ENCODER_PATH,
    SENTIMENT_MODEL_PATH,
    SUBJECT_ENCODER_PATH,
    SUBJECT_MODEL_PATH,
    NEGATION_MODEL_PATH,
    WFSConfig,
    compute_sentence_weighted_wfs_for_file,
    list_json_files,
    load_payloads_for_path,
    _prepare_file_data,
    _load_or_die,
)

TARGET_VALENCES = {"popular", "neutral", "mixed_response", "unpopular"}
MIN_SENT_LEN_FIXED = 15
NEUTRAL_SENTIMENT_VALUE_FIXED = 0.0


def mann_whitney_prob(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b:
        return 0.0
    a_sorted = sorted(a)
    b_sorted = sorted(b)
    i = j = wins = 0
    while i < len(a_sorted) and j < len(b_sorted):
        if a_sorted[i] > b_sorted[j]:
            wins += len(a_sorted) - i
            j += 1
        else:
            i += 1
    return wins / float(len(a_sorted) * len(b_sorted))


def collect_labeled(entries: List[Dict[str, Any]]) -> List[int]:
    labeled = []
    for idx, e in enumerate(entries):
        if e.get("response_valence_triggered") in TARGET_VALENCES:
            labeled.append(idx)
    return labeled


def _prepare_aggregated_data(
    cfg: WFSConfig,
    aggregated_entries: List[Dict[str, Any]],
    aggregated_entries_hash: str,
    *,
    embedder: SentenceTransformer,
    sentiment_clf: Any,
    sentiment_le: Any,
    negation_clf: Any,
    subject_clf: Any,
    subject_le: Any,
    inference_cache: Dict[Any, Any],
) -> Any:
    cache_key = (
        "__aggregated__",
        int(cfg.min_sent_len),
        len(aggregated_entries),
        aggregated_entries_hash,
        float(cfg.neutral_sentiment_value),
    )
    data = inference_cache.get(cache_key)
    if data is None:
        data = _prepare_file_data(
            {"source_file": "__all__"},
            aggregated_entries,
            embedder=embedder,
            sentiment_clf=sentiment_clf,
            sentiment_le=sentiment_le,
            negation_clf=negation_clf,
            subject_clf=subject_clf,
            subject_le=subject_le,
            min_sent_len=int(cfg.min_sent_len),
            config=cfg,
        )
        inference_cache[cache_key] = data
    return data


def evaluate_config(
    cfg: WFSConfig,
    data: List[Tuple[Dict[str, Any], List[Dict[str, Any]], List[int]]],
    aggregated_entries: List[Dict[str, Any]],
    aggregated_entries_hash: str,
    *,
    embedder: SentenceTransformer,
    sentiment_clf: Any,
    sentiment_le: Any,
    negation_clf: Any,
    subject_clf: Any,
    subject_le: Any,
    addressed_clf: Any,
    constructiveness_clf: Any,
    constructiveness_le: Any,
    window: int,
    inference_cache: Dict[Any, Any],
    aggregated_prepared_data: Any = None,
) -> Tuple[float, float, float, float, int]:
    popular: List[float] = []
    mid: List[float] = []
    unpopular: List[float] = []
    empty = 0
    total = 0

    aggregated_data = aggregated_prepared_data or _prepare_aggregated_data(
        cfg,
        aggregated_entries,
        aggregated_entries_hash,
        embedder=embedder,
        sentiment_clf=sentiment_clf,
        sentiment_le=sentiment_le,
        negation_clf=negation_clf,
        subject_clf=subject_clf,
        subject_le=subject_le,
        inference_cache=inference_cache,
    )

    for payload, entries, entry_indices in data:
        labeled_idxs = set(collect_labeled(entries))
        if not labeled_idxs:
            continue
        rows, stats = compute_sentence_weighted_wfs_for_file(
            payload,
            entries,
            embedder=embedder,
            sentiment_clf=sentiment_clf,
            sentiment_le=sentiment_le,
            negation_clf=negation_clf,
            subject_clf=subject_clf,
            subject_le=subject_le,
            addressed_clf=addressed_clf,
            constructiveness_clf=constructiveness_clf,
            constructiveness_le=constructiveness_le,
            window=window,
            config=cfg,
            prepared_data=aggregated_data,
            entry_indices=entry_indices,
        )
        produced = {r.get("entry_index") for r in rows if r.get("valence") in TARGET_VALENCES}
        total += len(labeled_idxs)
        empty += max(0, len(labeled_idxs - produced))

        for r in rows:
            val = r.get("valence")
            if val not in TARGET_VALENCES:
                continue
            score = r.get("sentence_weighted_wfs")
            if score is None:
                continue
            score_f = float(score)
            if val == "popular":
                popular.append(score_f)
            elif val == "unpopular":
                unpopular.append(score_f)
            else:
                mid.append(score_f)

    empty_rate = float(empty) / float(total) if total else 0.0
    a_pm = mann_whitney_prob(popular, mid)
    a_mu = mann_whitney_prob(mid, unpopular)
    a_pu = mann_whitney_prob(popular, unpopular)
    return a_pm, a_mu, a_pu, empty_rate, total


def trial_objective(
    trial: optuna.Trial,
    data,
    aggregated_entries,
    aggregated_entries_hash: str,
    models,
    embedder,
    window: int,
    cache,
    aggregated_prepared_data,
):
    cfg = WFSConfig(
        decay_p=trial.suggest_float("decay_p", 0.5, 2.0),
        name_retain_k=trial.suggest_int("name_retain_k", 0, 2),
        name_passage_retention_mult=trial.suggest_float("name_passage_retention_mult", 1.0, 3.0),
        group_coeff=trial.suggest_float("group_coeff", 0.25, 0.75),
        addr_gamma=trial.suggest_float("addr_gamma", 0.7, 2.0),
        neg_thresh=trial.suggest_float("neg_thresh", 0.55, 0.80),
        other_member_penalty=trial.suggest_float("other_member_penalty", 0.3, 0.8),
        cons_scale=trial.suggest_float("cons_scale", 0.8, 1.6),
        cons_shift=trial.suggest_float("cons_shift", -0.5, 0.0),
        cons_beta=trial.suggest_float("cons_beta", 0.0, 0.5),
        cons_vague_filler_weight=trial.suggest_float("cons_vague_filler_weight", -0.5, 0.5),
        cons_empty_doubt_weight=trial.suggest_float("cons_empty_doubt_weight", -0.5, 0.5),
        cons_topic_shift_weight=trial.suggest_float("cons_topic_shift_weight", -0.5, 0.5),
        cons_info_only_weight=trial.suggest_float("cons_info_only_weight", -0.5, 0.5),
        cons_deflection_hedge_weight=trial.suggest_float("cons_deflection_hedge_weight", -0.5, 0.5),
        neutral_sentiment_value=NEUTRAL_SENTIMENT_VALUE_FIXED,
        min_sent_len=MIN_SENT_LEN_FIXED,
    )

    groups = [
        payload.get("source_file") or payload.get("generated_at") or str(idx)
        for idx, (payload, _, _) in enumerate(data)
    ]
    unique_groups = len(set(groups))
    n_splits = min(5, unique_groups) if unique_groups > 1 else 1
    if n_splits < 2:
        n_splits = 2 if unique_groups >= 2 else 1

    gkf = GroupKFold(n_splits=n_splits) if n_splits > 1 else None

    fold_scores = []
    fold_pm = []
    fold_mu = []
    fold_pu = []
    fold_empty = []

    if gkf:
        for train_idx, test_idx in gkf.split(data, groups=groups):
            fold_data = [data[i] for i in test_idx]
            a_pm, a_mu, a_pu, empty_rate, total = evaluate_config(
                cfg,
                fold_data,
                aggregated_entries,
                aggregated_entries_hash,
                embedder=embedder,
                window=window,
                inference_cache=cache,
                aggregated_prepared_data=aggregated_prepared_data,
                **models,
            )
            fold_scores.append(2.0 * a_pm + 1.0 * a_mu + 1.0 * a_pu - empty_rate)
            fold_pm.append(a_pm)
            fold_mu.append(a_mu)
            fold_pu.append(a_pu)
            fold_empty.append(empty_rate)
    else:
        a_pm, a_mu, a_pu, empty_rate, total = evaluate_config(
            cfg,
            data,
            aggregated_entries,
            aggregated_entries_hash,
            embedder=embedder,
            window=window,
            inference_cache=cache,
            aggregated_prepared_data=aggregated_prepared_data,
            **models,
        )
        fold_scores.append(2.0 * a_pm + 1.0 * a_mu + 1.0 * a_pu - empty_rate)
        fold_pm.append(a_pm)
        fold_mu.append(a_mu)
        fold_pu.append(a_pu)
        fold_empty.append(empty_rate)

    trial.set_user_attr("pm_mean", float(np.mean(fold_pm)))
    trial.set_user_attr("mu_mean", float(np.mean(fold_mu)))
    trial.set_user_attr("pu_mean", float(np.mean(fold_pu)))
    trial.set_user_attr("empty_mean", float(np.mean(fold_empty)))
    return float(np.mean(fold_scores))


def parse_args():
    p = argparse.ArgumentParser(description="Hyperopt WFS config using labeled valence data.")
    p.add_argument("files", nargs="*", help="Optional explicit raw transcript JSON paths")
    p.add_argument("--raw-dir", type=Path, default=RAW_TRANSCRIPTS_DIR, help="Directory containing raw transcripts")
    p.add_argument("--trials", type=int, default=50, help="Number of optuna trials")
    p.add_argument("--window", type=int, default=5, help="Future window size")
    p.add_argument("--study-name", default="wfs-opt", help="Optuna study name")
    p.add_argument("--out-config", type=Path, default=Path("best_wfs_config.json"), help="Where to save best config")
    p.add_argument(
        "--init",
        type=Path,
        default=Path("best_wfs_config.json"),
        help="Optional existing config JSON to seed the search",
    )
    return p.parse_args()


def main():
    args = parse_args()
    files = list_json_files(args.files, args.raw_dir)
    if not files:
        raise SystemExit("No transcript files found for hyperopt")

    embedder = SentenceTransformer("Alibaba-NLP/gte-multilingual-base", trust_remote_code=True)
    models = {
        "sentiment_clf": _load_or_die(SENTIMENT_MODEL_PATH),
        "sentiment_le": _load_or_die(SENTIMENT_ENCODER_PATH),
        "negation_clf": _load_or_die(NEGATION_MODEL_PATH),
        "subject_clf": _load_or_die(SUBJECT_MODEL_PATH),
        "subject_le": _load_or_die(SUBJECT_ENCODER_PATH),
        "addressed_clf": _load_or_die(ADDRESSED_MODEL_PATH),
        "constructiveness_clf": _load_or_die(CONSTRUCTIVENESS_MODEL_PATH),
        "constructiveness_le": _load_or_die(CONSTRUCTIVENESS_ENCODER_PATH),
    }

    payload_entries: List[Tuple[Dict[str, Any], List[Dict[str, Any]], List[int]]] = []
    aggregated_entries: List[Dict[str, Any]] = []
    for path in files:
        for payload, entries in load_payloads_for_path(path):
            payload = dict(payload)
            payload.setdefault("source_file", path.name)
            start = len(aggregated_entries)
            aggregated_entries.extend(entries)
            entry_indices = list(range(start, start + len(entries)))
            payload_entries.append((payload, entries, entry_indices))

    aggregated_entries_fingerprint = json.dumps(
        aggregated_entries, sort_keys=True, ensure_ascii=False, default=str
    )
    aggregated_entries_hash = hashlib.md5(
        aggregated_entries_fingerprint.encode("utf-8")
    ).hexdigest()

    cache: Dict[Any, Any] = {}

    base_cfg = WFSConfig(
        neutral_sentiment_value=NEUTRAL_SENTIMENT_VALUE_FIXED,
        min_sent_len=MIN_SENT_LEN_FIXED,
    )
    aggregated_prepared_data = _prepare_aggregated_data(
        base_cfg,
        aggregated_entries,
        aggregated_entries_hash,
        embedder=embedder,
        sentiment_clf=models["sentiment_clf"],
        sentiment_le=models["sentiment_le"],
        negation_clf=models["negation_clf"],
        subject_clf=models["subject_clf"],
        subject_le=models["subject_le"],
        inference_cache=cache,
    )

    sampler = TPESampler()
    study = optuna.create_study(direction="maximize", sampler=sampler, study_name=args.study_name)

    init_param_names = {
        "decay_p",
        "name_retain_k",
        "name_passage_retention_mult",
        "group_coeff",
        "addr_gamma",
        "neg_thresh",
        "other_member_penalty",
        "cons_scale",
        "cons_shift",
        "cons_beta",
        "cons_vague_filler_weight",
        "cons_empty_doubt_weight",
        "cons_topic_shift_weight",
        "cons_info_only_weight",
        "cons_deflection_hedge_weight",
    }
    if args.init and args.init.exists():
        try:
            loaded = json.loads(args.init.read_text())
            init_params = {k: loaded[k] for k in init_param_names if k in loaded}
            if init_params:
                study.enqueue_trial(init_params)
                print(f"Seeded initial trial from {args.init}")
        except json.JSONDecodeError:
            print(f"Failed to parse init config at {args.init}, continuing without seeding")

    study.optimize(
        lambda t: trial_objective(
            t,
            payload_entries,
            aggregated_entries,
            aggregated_entries_hash,
            models,
            embedder,
            args.window,
            cache,
            aggregated_prepared_data,
        ),
        n_trials=args.trials,
    )

    best = study.best_trial
    best_cfg = WFSConfig(
        **best.params,
        neutral_sentiment_value=NEUTRAL_SENTIMENT_VALUE_FIXED,
        min_sent_len=MIN_SENT_LEN_FIXED,
    )
    print("Best score:", best.value)
    print("A_PM mean:", best.user_attrs.get("pm_mean"))
    print("A_MU mean:", best.user_attrs.get("mu_mean"))
    print("A_PU mean:", best.user_attrs.get("pu_mean"))
    print("Empty rate mean:", best.user_attrs.get("empty_mean"))
    print("Best config:", best_cfg)
    best_params_with_fixed = {
        **best.params,
        "neutral_sentiment_value": NEUTRAL_SENTIMENT_VALUE_FIXED,
        "min_sent_len": MIN_SENT_LEN_FIXED,
    }
    args.out_config.write_text(json.dumps(best_params_with_fixed, indent=2))
    print(f"Saved best config to {args.out_config}")


if __name__ == "__main__":
    main()
