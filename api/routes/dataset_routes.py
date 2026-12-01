"""Dataset upload, preprocessing, summary, and real sample sequence routes."""

from __future__ import annotations

from typing import Any

import pandas as pd
from fastapi import APIRouter, File, HTTPException, UploadFile

from api.schemas.models import PreprocessRequest
from api.services.dataset_service import (
    get_primary_dataset_summary,
    preprocess_uploaded_dataset,
    process_uploaded_csv,
)
from api.services.model_registry import PROJECT_ROOT


router = APIRouter(tags=["Datasets"])


@router.post("/upload-dataset")
async def upload_dataset(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing uploaded filename.")
    content = await file.read()
    try:
        return process_uploaded_csv(file.filename, content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/preprocess")
def preprocess_dataset(req: PreprocessRequest) -> dict[str, Any]:
    try:
        return preprocess_uploaded_dataset(req.dataset_id, req.inactivity_timeout_seconds)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/dataset-summary")
def dataset_summary() -> dict[str, Any]:
    return get_primary_dataset_summary()


@router.get("/sample-sequences")
def get_sample_sequences(limit: int = 8) -> dict[str, Any]:
    """Return real customer pre-purchase event sequences from REES46 test_clean for UI exploration."""
    ev_path = PROJECT_ROOT / "datasets" / "processed" / "sequences" / "sampled_pre_purchase_events.parquet"
    pref_path = PROJECT_ROOT / "datasets" / "processed" / "sequences" / "prefixes" / "test_clean_prefixes.parquet"
    if not ev_path.exists() or not pref_path.exists():
        return {"data_mode": "unavailable", "sequences": []}

    pref_df = pd.read_parquet(pref_path, columns=["session_id", "target", "completion_ratio", "prefix_len", "time_to_purchase_sec"])
    # Pick balanced mix of real positive and negative test_clean sessions
    pos_sids = pref_df[(pref_df["target"] == 1) & (pref_df["prefix_len"] >= 3)]["session_id"].drop_duplicates().head(max(1, limit // 2)).tolist()
    neg_sids = pref_df[(pref_df["target"] == 0) & (pref_df["prefix_len"] >= 3)]["session_id"].drop_duplicates().head(max(1, limit - len(pos_sids))).tolist()
    chosen_sids = pos_sids + neg_sids

    ev_df = pd.read_parquet(ev_path)
    sub = ev_df[(ev_df["split_name"] == "test_clean") & (ev_df["session_id"].isin(chosen_sids))].sort_values(["session_id", "event_pos"])

    out_list = []
    for sid in chosen_sids:
        grp = sub[sub["session_id"] == sid]
        if len(grp) == 0:
            continue
        events = []
        for r in grp.itertuples(index=False):
            events.append({
                "event_time": str(r.ts),
                "event_type": str(r.event_type),
                "product_id": int(r.product_id),
                "category_id": int(r.category_id),
                "category_code": f"{r.category_l1}.{r.category_l2}" if r.category_l1 != "unknown" else "unknown",
                "brand": str(r.brand),
                "price": round(float(r.price), 2),
                "inter_event_sec": round(float(r.inter_event_sec), 1),
            })
        out_list.append({
            "session_id": str(sid),
            "true_future_outcome": int(grp["target"].iloc[0]),
            "pre_purchase_len": int(grp["pre_purchase_len"].iloc[0]),
            "events": events,
            "data_mode": "rees46_test_clean_ground_truth",
        })
    return {"data_mode": "rees46_test_clean_ground_truth", "sequences": out_list}
