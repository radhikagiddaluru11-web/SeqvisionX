"""Phase 4.1: Build deterministic stratified session samples, fit train-only vocabularies,
and materialize chronological pre-purchase session sequences without target leakage.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import duckdb
import psutil
import yaml

from src.preprocessing.clean_events import connect_duckdb, load_config


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SEQ_CFG = PROJECT_ROOT / "configs" / "sequence_generation.yaml"
PREPROC_CFG = PROJECT_ROOT / "configs" / "preprocessing.yaml"

EVENT_VOCAB = {"<PAD>": 0, "view": 1, "cart": 2}


def load_seq_config(path: Path | str = DEFAULT_SEQ_CFG) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def sample_eligible_sessions(
    con: duckdb.DuckDBPyConnection,
    pre_cfg: dict[str, Any],
    seq_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Deterministically sample eligible pre_purchase_len >= 5 sessions per split,
    enforcing right-censoring safety on negative sessions (full 24h observation window).
    """
    proc_dir = Path(seq_cfg["processed_dir"])
    sess_glob = (proc_dir / "reconstructed_sessions" / "shard=*" / "sessions.parquet").as_posix()
    out_dir = Path(seq_cfg["sequences_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    min_len = int(seq_cfg["min_pre_purchase_len"])
    horizon_sec = int(seq_cfg["prediction_horizon_seconds"])
    bounds = seq_cfg["split_censor_bounds"]
    caps = seq_cfg["session_sample_caps"]
    seed = int(seq_cfg["random_seed"])

    con.execute(f"SELECT setseed({(seed % 1000) / 1000.0});")

    censor_rules = {
        "train": f"session_end_ts <= TIMESTAMP '{bounds['train_max_end']}'",
        "val": f"session_end_ts <= TIMESTAMP '{bounds['val_max_end']}'",
        "test_clean": f"session_end_ts <= TIMESTAMP '{bounds['test_clean_max_end']}'",
        "test_outage": f"session_end_ts <= TIMESTAMP '{bounds['test_outage_max_end']}'",
    }

    split_stats: dict[str, Any] = {}
    sampled_tables = []

    for split_name, cap in caps.items():
        censor_cond = censor_rules[split_name]
        # Positive sessions: first_purchase_ts exists and pre_purchase_len >= min_len
        # Negative sessions: NOT is_purchase_session AND NOT has_future_user_purch_24h AND censor_cond
        # Deterministic hash ordering by md5(session_id || seed) gives reproducible reservoir sampling
        # across class strata (preserving exact population positive ratio).
        tbl = f"elig_{split_name}"
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE {tbl} AS
            WITH eligible AS (
                SELECT
                    session_id,
                    user_id,
                    session_start_ts,
                    session_end_ts,
                    duration_sec,
                    n_events,
                    first_purchase_pos,
                    first_purchase_ts,
                    pre_purchase_len,
                    is_purchase_session,
                    CASE WHEN is_purchase_session THEN 1 ELSE 0 END AS target,
                    split_name
                FROM read_parquet('{sess_glob}')
                WHERE split_name = '{split_name}'
                  AND pre_purchase_len >= {min_len}
                  AND (
                        (is_purchase_session AND first_purchase_pos > {min_len})
                        OR
                        (NOT is_purchase_session AND NOT has_future_user_purch_24h AND {censor_cond})
                  )
            ),
            counts AS (
                SELECT
                    COUNT(*) AS pop_total,
                    SUM(target) AS pop_pos
                FROM eligible
            )
            SELECT
                e.*,
                c.pop_total,
                c.pop_pos
            FROM eligible e, counts c;
            """
        )

        pop_row = con.execute(f"SELECT MAX(pop_total), MAX(pop_pos) FROM {tbl};").fetchone()
        pop_total = int(pop_row[0] or 0)
        pop_pos = int(pop_row[1] or 0)
        pop_neg = pop_total - pop_pos

        if pop_total <= int(cap):
            pos_take, neg_take = pop_pos, pop_neg
        else:
            pos_take = max(1, round(int(cap) * (pop_pos / pop_total)))
            neg_take = int(cap) - pos_take

        samp_tbl = f"samp_{split_name}"
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE {samp_tbl} AS
            (
                SELECT session_id, user_id, session_start_ts, session_end_ts, duration_sec,
                       n_events, first_purchase_pos, first_purchase_ts, pre_purchase_len,
                       is_purchase_session, target, split_name
                FROM {tbl}
                WHERE target = 1
                ORDER BY md5(session_id || '_{seed}')
                LIMIT {pos_take}
            )
            UNION ALL
            (
                SELECT session_id, user_id, session_start_ts, session_end_ts, duration_sec,
                       n_events, first_purchase_pos, first_purchase_ts, pre_purchase_len,
                       is_purchase_session, target, split_name
                FROM {tbl}
                WHERE target = 0
                ORDER BY md5(session_id || '_{seed}')
                LIMIT {neg_take}
            );
            """
        )
        sampled_tables.append(samp_tbl)

        s_row = con.execute(
            f"SELECT COUNT(*), SUM(target) FROM {samp_tbl};"
        ).fetchone()
        n_s = int(s_row[0] or 0)
        n_sp = int(s_row[1] or 0)
        split_stats[split_name] = {
            "eligible_population": pop_total,
            "eligible_pos": pop_pos,
            "eligible_pos_rate_pct": round(100.0 * pop_pos / pop_total, 4) if pop_total else 0.0,
            "sampled_sessions": n_s,
            "sampled_pos": n_sp,
            "sampled_pos_rate_pct": round(100.0 * n_sp / n_s, 4) if n_s else 0.0,
        }

    union_sql = " UNION ALL ".join(f"SELECT * FROM {t}" for t in sampled_tables)
    sess_out = out_dir / "sampled_sessions.parquet"
    con.execute(f"COPY ({union_sql}) TO '{sess_out.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);")
    return {"sampled_sessions_path": str(sess_out), "split_stats": split_stats}


def fit_train_vocabularies(
    con: duckdb.DuckDBPyConnection,
    seq_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Fit category_l1, category_l2, and brand vocabularies ONLY on pre-purchase train events."""
    proc_dir = Path(seq_cfg["processed_dir"])
    out_dir = Path(seq_cfg["sequences_dir"])
    vocab_dir = Path(seq_cfg["artifacts_dir"])
    vocab_dir.mkdir(parents=True, exist_ok=True)

    ev_glob = (proc_dir / "sessionized_events" / "shard=*" / "events.parquet").as_posix()
    samp_p = (out_dir / "sampled_sessions.parquet").as_posix()

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE train_pre_events AS
        SELECT
            e.category_l1,
            e.category_l2,
            e.brand
        FROM read_parquet('{ev_glob}') e
        JOIN read_parquet('{samp_p}') s
          ON e.session_id = s.session_id
        WHERE s.split_name = 'train'
          AND e.event_pos <= s.pre_purchase_len
          AND e.event_type IN ('view', 'cart');
        """
    )

    vcfg = seq_cfg["vocab"]

    def _top_map(col: str, k: int) -> dict[str, int]:
        rows = con.execute(
            f"""
            SELECT {col}, COUNT(*) AS cnt
            FROM train_pre_events
            WHERE {col} IS NOT NULL AND {col} <> 'unknown'
            GROUP BY {col}
            ORDER BY cnt DESC, {col} ASC
            LIMIT {int(k)};
            """
        ).fetchall()
        # 0=<PAD>, 1=<UNK/unknown>
        mapping = {"<PAD>": 0, "unknown": 1}
        idx = 2
        for val, _ in rows:
            if val not in mapping:
                mapping[str(val)] = idx
                idx += 1
        return mapping

    vocabs = {
        "event_type": EVENT_VOCAB,
        "category_l1": _top_map("category_l1", int(vcfg["top_cat_l1_k"])),
        "category_l2": _top_map("category_l2", int(vcfg["top_cat_l2_k"])),
        "brand": _top_map("brand", int(vcfg["top_brand_k"])),
    }

    vocab_path = vocab_dir / "sequence_vocabs.json"
    vocab_path.write_text(json.dumps(vocabs, indent=2), encoding="utf-8")
    return {"vocab_path": str(vocab_path), "vocab_sizes": {k: len(v) for k, v in vocabs.items()}}


def materialize_sampled_events(
    con: duckdb.DuckDBPyConnection,
    seq_cfg: dict[str, Any],
) -> Path:
    """Extract strictly pre-purchase events (event_pos <= pre_purchase_len, view/cart only)
    for sampled sessions across all splits into one compact Parquet file.
    """
    proc_dir = Path(seq_cfg["processed_dir"])
    out_dir = Path(seq_cfg["sequences_dir"])
    ev_glob = (proc_dir / "sessionized_events" / "shard=*" / "events.parquet").as_posix()
    samp_p = (out_dir / "sampled_sessions.parquet").as_posix()
    ev_out = out_dir / "sampled_pre_purchase_events.parquet"

    con.execute(
        f"""
        COPY (
            SELECT
                s.split_name,
                s.session_id,
                s.user_id,
                s.target,
                s.pre_purchase_len,
                s.first_purchase_ts,
                s.session_end_ts,
                e.event_pos,
                e.ts,
                EPOCH(e.ts) AS ts_epoch,
                e.inter_event_sec,
                e.event_type,
                e.product_id,
                e.category_id,
                e.category_l1,
                e.category_l2,
                e.has_category_code,
                e.brand,
                e.has_brand,
                e.price,
                e.is_zero_price
            FROM read_parquet('{ev_glob}') e
            JOIN read_parquet('{samp_p}') s
              ON e.session_id = s.session_id
            WHERE e.event_pos <= s.pre_purchase_len
              AND e.event_type IN ('view', 'cart')
            ORDER BY s.split_name, s.session_id, e.event_pos
        )
        TO '{ev_out.as_posix()}'
        (FORMAT PARQUET, COMPRESSION ZSTD);
        """
    )
    return ev_out


def run_build_sequences(
    seq_cfg_path: Path | str = DEFAULT_SEQ_CFG,
    pre_cfg_path: Path | str = PREPROC_CFG,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    pre_cfg = load_config(pre_cfg_path)
    seq_cfg = load_seq_config(seq_cfg_path)
    con = connect_duckdb(pre_cfg)

    print("Step 4.1a: Sampling eligible right-censored sessions across splits...", flush=True)
    samp_info = sample_eligible_sessions(con, pre_cfg, seq_cfg)
    for sp, st in samp_info["split_stats"].items():
        print(
            f"  {sp:12s}: eligible={st['eligible_population']:,} ({st['eligible_pos_rate_pct']:.2f}% pos) -> "
            f"sampled={st['sampled_sessions']:,} ({st['sampled_pos_rate_pct']:.2f}% pos)",
            flush=True,
        )

    print("Step 4.1b: Fitting train-only vocabularies...", flush=True)
    vocab_info = fit_train_vocabularies(con, seq_cfg)
    print("  Vocab sizes:", vocab_info["vocab_sizes"], flush=True)

    print("Step 4.1c: Materializing strictly pre-purchase events for sampled sessions...", flush=True)
    ev_out = materialize_sampled_events(con, seq_cfg)
    ev_cnt = con.execute(f"SELECT COUNT(*) FROM read_parquet('{ev_out.as_posix()}');").fetchone()[0]
    con.close()

    rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024**2)
    res = {
        "build_seconds": round(time.perf_counter() - t0, 2),
        "process_rss_mb": round(rss_mb, 2),
        "pre_purchase_events_materialized": int(ev_cnt),
        "sampled_sessions": samp_info,
        "vocabularies": vocab_info,
    }
    out_json = PROJECT_ROOT / "results" / "sequence_build_stats.json"
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    run_build_sequences()
