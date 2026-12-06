"""Phase 15 Canonical 83-Feature Domain-Invariant Schema Specification."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[3]
P15_OUT_DIR = PROJECT_ROOT / "results" / "evaluation" / "phase15"

CLOCK_SHORTCUT_COLS: tuple[str, ...] = (
    "hour_sin",
    "hour_cos",
    "day_of_week_sin",
    "day_of_week_cos",
    "is_weekend",
)

# Exact 83 canonical directly mapped domain-invariant features verified across REES46 & Retailrocket
CANONICAL_83_COLS: tuple[str, ...] = (
    "log_prefix_len",
    "cart_to_view_ratio",
    "cart_share",
    "n_unique_products",
    "repeated_events_total",
    "max_product_repeat_count",
    "product_exploration_diversity",
    "prefix_duration_sec",
    "log_prefix_duration",
    "mean_inter_event_sec",
    "std_inter_event_sec",
    "median_inter_event_sec",
    "last_inter_event_sec",
    "first_inter_event_sec",
    "browsing_freq_per_min",
    "dwell_acceleration",
    "time_since_last_cart_sec",
    "hour_sin",
    "hour_cos",
    "trans_c_to_v",
    "trans_c_to_c",
    "trans_v_to_v_rate",
    "trans_v_to_c_rate",
    "trans_c_to_v_rate",
    "same_prod_v_to_c",
    "same_prod_v_to_v",
    "cart_decay_60s",
    "cart_decay_1800s",
    "view_decay_60s",
    "view_decay_300s",
    "longest_cart_streak",
    "late_prod_revisit_ratio",
    "first_event_is_cart",
    "last2_cart_count",
    "last_prod_repeat_count",
    "mean_prod_cum_freq",
    "cart_prod_cum_freq_max",
    "is_last_cart_on_repeat_prod",
    "first_cart_rel_pos",
    "last_cart_rel_pos",
    "cart_span_ratio",
    "tail3_cart_ratio",
    "tail5_cart_count",
    "tail3_max_prod_freq",
    "cart_to_view_decay_60s",
    "cart_to_view_decay_300s",
    "view_decay_1800s",
    "last3_mean_dt",
    "last_to_mean_dt_ratio",
    "dt_cv",
    "zero_dt_ratio",
    "day_of_week_sin",
    "day_of_week_cos",
    "is_weekend",
    "u_prior_24h_sessions",
    "u_prior_72h_sessions",
    "u_prior_7d_sessions",
    "u_hours_since_last_sess",
    "u_prior_7d_views",
    "u_prior_7d_carts",
    "u_prior_7d_purchases",
    "u_prior_24h_carts",
    "u_prior_24h_purchases",
    "u_prior_7d_purch_rate",
    "u_prior_7d_cart_to_view",
    "u_last_sess_had_cart",
    "u_last_sess_had_purch",
    "u_last_sess_n_events",
    "u_last_sess_duration_sec",
    "u_mean_prior_sess_events",
    "views_after_last_cart",
    "views_before_first_cart",
    "last_ev_view_after_cart",
    "cart_rate_per_min",
    "cart_decay_10s",
    "view_decay_10s",
    "dt_iqr",
    "min_inter_event_sec",
    "second_max_prod_freq",
    "prod_revisit_concentration",
    "u_prior_revisited_prod_cnt",
    "u_prior_carted_prod_match_cnt",
    "u_prior_purchased_prod_match_cnt",
)

CANONICAL_BEHAVIOUR_NO_CLOCK_78_COLS: tuple[str, ...] = tuple(
    c for c in CANONICAL_83_COLS if c not in CLOCK_SHORTCUT_COLS
)

EXCLUDED_APPROX_CATEGORY_COLS: tuple[str, ...] = (
    "n_unique_categories",
    "category_diversity",
    "category_entropy",
    "missing_cat_ratio",
    "cat1_switch_count",
    "cat1_switch_rate",
    "cat2_switch_rate",
    "cat1_hhi",
    "last_cat_is_unknown",
    "last_cat_match_dom",
    "u_prior_cat_match_cnt",
)

FORBIDDEN_LEAKAGE_COLS: tuple[str, ...] = (
    "target",
    "completion_ratio",
    "time_to_purchase_sec",
    "prediction_horizon_sec",
    "pre_purchase_len",
    "is_purchase_session",
)


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    definition: str
    dtype: str
    units: str
    source_datasets: tuple[str, ...]
    transformation: str
    missing_value_policy: str
    temporal_availability: str
    compatibility_status: str
    behavioural_group: str
    timezone_sensitive: bool = False


_UNITS_AND_DEFS: dict[str, tuple[str, str, str, str, str, bool]] = {
    # col: (definition, units, transformation, missing_policy, group, tz_sensitive)
    "log_prefix_len": ("Natural log1p of observed prefix event count k", "log_events", "log1p(k)", "reject_if_missing", "basic_counts", False),
    "cart_to_view_ratio": ("Cart events divided by (view events + 1) in prefix", "ratio", "carts / (views + 1)", "0_if_no_events", "basic_counts", False),
    "cart_share": ("Fraction of prefix events that are cart actions", "proportion_[0,1]", "carts / k", "0_if_no_events", "basic_counts", False),
    "n_unique_products": ("Count of distinct product IDs observed in prefix", "count", "nunique(product_id)", "1_min_per_prefix", "product_focus", False),
    "repeated_events_total": ("Total revisit count beyond first unique product views", "count", "k - nunique(product_id)", "0_default", "product_focus", False),
    "max_product_repeat_count": ("Maximum visits to any single product in prefix", "count", "max(prod_counts)", "1_default", "product_focus", False),
    "product_exploration_diversity": ("Unique products divided by prefix length k", "proportion_(0,1]", "nunique(product_id) / k", "1_if_len1", "product_focus", False),
    "prefix_duration_sec": ("Elapsed seconds from first to k-th event in prefix", "seconds", "t_last - t_first", "0_if_len1", "temporal_cadence", False),
    "log_prefix_duration": ("Natural log1p of prefix duration in seconds", "log_seconds", "log1p(prefix_duration_sec)", "0_if_len1", "temporal_cadence", False),
    "mean_inter_event_sec": ("Mean consecutive gap in seconds across prefix [0:k]", "seconds", "mean(diff(t))", "0_if_len1", "temporal_cadence", False),
    "std_inter_event_sec": ("Standard deviation of consecutive inter-event gaps", "seconds", "std(diff(t))", "0_if_len_le2", "temporal_cadence", False),
    "median_inter_event_sec": ("Median of consecutive inter-event gaps", "seconds", "median(diff(t))", "0_if_len1", "temporal_cadence", False),
    "last_inter_event_sec": ("Final observed inter-event gap t_{k-1} - t_{k-2}", "seconds", "dt[-1]", "0_if_len1", "temporal_cadence", False),
    "first_inter_event_sec": ("Initial inter-event gap t_1 - t_0", "seconds", "dt[1]", "0_if_len1", "temporal_cadence", False),
    "browsing_freq_per_min": ("Observed event velocity per minute", "events_per_min", "k / (duration_min + 1)", "1_if_len1", "temporal_cadence", False),
    "dwell_acceleration": ("Late-half mean gap over early-half mean gap (+1 smoothed)", "ratio", "(late_dt + 1) / (early_dt + 1)", "1_if_len_lt3", "temporal_cadence", False),
    "time_since_last_cart_sec": ("Seconds elapsed since most recent cart (duration + 1800 if no cart)", "seconds", "t_last - t_last_cart", "duration+1800_if_no_cart", "cart_progression", False),
    "hour_sin": ("Sine of UTC hour-of-day at prediction timestamp", "unit_circle", "sin(2pi * utc_hour / 24)", "clock_computed", "calendar_clock", True),
    "hour_cos": ("Cosine of UTC hour-of-day at prediction timestamp", "unit_circle", "cos(2pi * utc_hour / 24)", "clock_computed", "calendar_clock", True),
    "trans_c_to_v": ("Count of adjacent cart->view transitions", "count", "sum(c_to_v)", "0_default", "transitions", False),
    "trans_c_to_c": ("Count of adjacent cart->cart transitions", "count", "sum(c_to_c)", "0_default", "transitions", False),
    "trans_v_to_v_rate": ("Proportion of transitions that are view->view", "proportion_[0,1]", "v_to_v / max(1, k-1)", "0_if_len1", "transitions", False),
    "trans_v_to_c_rate": ("Proportion of transitions that are view->cart", "proportion_[0,1]", "v_to_c / max(1, k-1)", "0_if_len1", "transitions", False),
    "trans_c_to_v_rate": ("Proportion of transitions that are cart->view", "proportion_[0,1]", "c_to_v / max(1, k-1)", "0_if_len1", "transitions", False),
    "same_prod_v_to_c": ("Count of consecutive view->cart transitions on identical product", "count", "sum(v->c & same_pid)", "0_default", "transitions", False),
    "same_prod_v_to_v": ("Count of consecutive view->view transitions on identical product", "count", "sum(v->v & same_pid)", "0_default", "transitions", False),
    "cart_decay_60s": ("Exponential recency-weighted cart sum (half-scale 60s)", "decay_weight", "sum(exp(-dt_end / 60))", "0_if_no_cart", "temporal_cadence", False),
    "cart_decay_1800s": ("Exponential recency-weighted cart sum (half-scale 1800s)", "decay_weight", "sum(exp(-dt_end / 1800))", "0_if_no_cart", "temporal_cadence", False),
    "view_decay_60s": ("Exponential recency-weighted view sum (half-scale 60s)", "decay_weight", "sum(exp(-dt_end / 60))", "0_if_no_view", "temporal_cadence", False),
    "view_decay_300s": ("Exponential recency-weighted view sum (half-scale 300s)", "decay_weight", "sum(exp(-dt_end / 300))", "0_if_no_view", "temporal_cadence", False),
    "longest_cart_streak": ("Longest consecutive run of cart events in prefix", "count", "max_run(event==cart)", "0_if_no_cart", "cart_progression", False),
    "late_prod_revisit_ratio": ("Share of second-half events targeting already-seen products", "proportion_[0,1]", "revisits_2nd_half / len_2nd_half", "0_default", "product_focus", False),
    "first_event_is_cart": ("Indicator whether prefix event 0 is cart", "binary_{0,1}", "1[ev[0] == cart]", "0_default", "cart_progression", False),
    "last2_cart_count": ("Cart event count among final 2 prefix events", "count", "sum(ev[-2:] == cart)", "0_default", "cart_progression", False),
    "last_prod_repeat_count": ("Prefix occurrences of final observed product", "count", "count(pid == pid[-1])", "1_default", "product_focus", False),
    "mean_prod_cum_freq": ("Mean running product cumulative frequency across [0:k]", "count", "mean(cum_freq)", "1_default", "product_focus", False),
    "cart_prod_cum_freq_max": ("Maximum cumulative frequency achieved by any carted item", "count", "max(cum_freq[cart])", "0_if_no_cart", "product_focus", False),
    "is_last_cart_on_repeat_prod": ("Indicator that final event is cart on a product seen >=2 times", "binary_{0,1}", "1[ev[-1]==cart & cum_freq[-1]>=2]", "0_default", "cart_progression", False),
    "first_cart_rel_pos": ("Normalized prefix position of first cart (1.5 sentinel if none)", "position", "(idx[0]+1)/k", "1.5_if_no_cart", "cart_progression", False),
    "last_cart_rel_pos": ("Normalized prefix position of last cart (-0.5 sentinel if none)", "position", "(idx[-1]+1)/k", "-0.5_if_no_cart", "cart_progression", False),
    "cart_span_ratio": ("Normalized span between first and last cart in prefix", "proportion_[0,1]", "(last_c - first_c)/max(1,k-1)", "0_if_lt2_carts", "cart_progression", False),
    "tail3_cart_ratio": ("Cart fraction among final 3 events", "proportion_[0,1]", "sum(ev[-3:]==cart)/min(3,k)", "0_default", "cart_progression", False),
    "tail5_cart_count": ("Cart count among final 5 events", "count", "sum(ev[-5:]==cart)", "0_default", "cart_progression", False),
    "tail3_max_prod_freq": ("Maximum cumulative product frequency in final 3 events", "count", "max(cum_freq[-3:])", "1_default", "product_focus", False),
    "cart_to_view_decay_60s": ("Ratio of 60s cart decay to 60s view decay (+0.05)", "ratio", "cart_decay_60 / (view_decay_60 + 0.05)", "0_if_no_cart", "temporal_cadence", False),
    "cart_to_view_decay_300s": ("Ratio of 300s cart decay to 300s view decay (+0.05)", "ratio", "cart_decay_300 / (view_decay_300 + 0.05)", "0_if_no_cart", "temporal_cadence", False),
    "view_decay_1800s": ("Exponential recency-weighted view sum (half-scale 1800s)", "decay_weight", "sum(exp(-dt_end / 1800))", "0_if_no_view", "temporal_cadence", False),
    "last3_mean_dt": ("Mean inter-event gap over up to final 3 intervals", "seconds", "mean(dt[-3:])", "0_if_len1", "temporal_cadence", False),
    "last_to_mean_dt_ratio": ("Final gap divided by session mean gap (+1 smoothed)", "ratio", "(last_dt+1)/(mean_dt+1)", "1_if_len1", "temporal_cadence", False),
    "dt_cv": ("Coefficient of variation of inter-event gaps", "ratio", "std_dt / (mean_dt + 1)", "0_if_len_le2", "temporal_cadence", False),
    "zero_dt_ratio": ("Fraction of consecutive intervals <= 1.0 second", "proportion_[0,1]", "mean(dt <= 1.0)", "0_if_len1", "temporal_cadence", False),
    "day_of_week_sin": ("Sine of UTC weekday at prediction timestamp", "unit_circle", "sin(2pi * dow / 7)", "clock_computed", "calendar_clock", True),
    "day_of_week_cos": ("Cosine of UTC weekday at prediction timestamp", "unit_circle", "cos(2pi * dow / 7)", "clock_computed", "calendar_clock", True),
    "is_weekend": ("UTC weekend indicator (Saturday/Sunday)", "binary_{0,1}", "1[dow >= 5]", "clock_computed", "calendar_clock", True),
    "u_prior_24h_sessions": ("Customer sessions ended within 24h strictly before session start", "count", "causal_24h_sess_cnt", "0_if_new_visitor", "customer_history", False),
    "u_prior_72h_sessions": ("Customer sessions ended within 72h strictly before session start", "count", "causal_72h_sess_cnt", "0_if_new_visitor", "customer_history", False),
    "u_prior_7d_sessions": ("Customer sessions ended within 7d strictly before session start", "count", "causal_7d_sess_cnt", "0_if_new_visitor", "customer_history", False),
    "u_hours_since_last_sess": ("Hours elapsed since visitor's previous session end (168h cap)", "hours", "min(168, gap_sec / 3600)", "168.0_if_new_visitor", "customer_history", False),
    "u_prior_7d_views": ("Visitor view events in past 7d prior sessions", "count", "sum_7d(views)", "0_if_new_visitor", "customer_history", False),
    "u_prior_7d_carts": ("Visitor cart events in past 7d prior sessions", "count", "sum_7d(carts)", "0_if_new_visitor", "customer_history", False),
    "u_prior_7d_purchases": ("Visitor completed purchase sessions in past 7d", "count", "sum_7d(purchases)", "0_if_new_visitor", "customer_history", False),
    "u_prior_24h_carts": ("Visitor cart events in past 24h prior sessions", "count", "sum_24h(carts)", "0_if_new_visitor", "customer_history", False),
    "u_prior_24h_purchases": ("Visitor completed purchase sessions in past 24h", "count", "sum_24h(purchases)", "0_if_new_visitor", "customer_history", False),
    "u_prior_7d_purch_rate": ("Prior 7d purchase sessions per prior 7d session", "proportion_[0,1]", "u_7d_purch / max(1, u_7d_sess)", "0_if_no_prior", "customer_history", False),
    "u_prior_7d_cart_to_view": ("Prior 7d carts divided by prior 7d views", "ratio", "u_7d_carts / max(1, u_7d_views)", "0_if_no_prior", "customer_history", False),
    "u_last_sess_had_cart": ("Whether visitor's immediately prior session contained cart", "binary_{0,1}", "1[last_sess_carts > 0]", "0_if_new_visitor", "customer_history", False),
    "u_last_sess_had_purch": ("Whether visitor's immediately prior session ended in purchase", "binary_{0,1}", "1[last_sess_purch]", "0_if_new_visitor", "customer_history", False),
    "u_last_sess_n_events": ("Event count of visitor's immediately prior session", "count", "last_sess.n_events", "0_if_new_visitor", "customer_history", False),
    "u_last_sess_duration_sec": ("Duration in seconds of visitor's immediately prior session", "seconds", "last_sess.duration_sec", "0_if_new_visitor", "customer_history", False),
    "u_mean_prior_sess_events": ("Mean events per prior 7d session", "events", "avg_7d(n_events)", "0_if_new_visitor", "customer_history", False),
    "views_after_last_cart": ("Number of views after final cart in prefix", "count", "sum(ev[last_cart+1:]==view)", "0_if_no_cart", "cart_progression", False),
    "views_before_first_cart": ("Number of views before first cart (or total views if none)", "count", "sum(ev[:first_cart]==view)", "views_if_no_cart", "cart_progression", False),
    "last_ev_view_after_cart": ("Indicator that prefix has a cart AND last event is view", "binary_{0,1}", "1[has_cart & ev[-1]==view]", "0_if_no_cart", "cart_progression", False),
    "cart_rate_per_min": ("Cart velocity per prefix minute (+1 min floor)", "carts_per_min", "carts / (duration_min + 1)", "0_if_no_cart", "cart_progression", False),
    "cart_decay_10s": ("Ultra-short 10s exponential recency-weighted cart sum", "decay_weight", "sum(exp(-dt_end / 10))", "0_if_no_cart", "temporal_cadence", False),
    "view_decay_10s": ("Ultra-short 10s exponential recency-weighted view sum", "decay_weight", "sum(exp(-dt_end / 10))", "0_if_no_view", "temporal_cadence", False),
    "dt_iqr": ("Interquartile range (P75 - P25) of consecutive event gaps", "seconds", "percentile(dt, 75) - percentile(dt, 25)", "0_if_len1", "temporal_cadence", False),
    "min_inter_event_sec": ("Minimum positive/non-negative consecutive inter-event gap", "seconds", "min(dt[1:])", "0_if_len1", "temporal_cadence", False),
    "second_max_prod_freq": ("Second largest product visit frequency across prefix events", "count", "sort(cum_freq)[-2]", "0_if_len1", "product_focus", False),
    "prod_revisit_concentration": ("Ratio of second-visit item events to first-visit unique items", "ratio", "sum(cum_freq==2)/max(1,sum(cum_freq==1))", "0_default", "product_focus", False),
    "u_prior_revisited_prod_cnt": ("Prefix item events matching items visited in past 30d prior sessions", "count", "sum(pid in prior_30d_prods)", "0_if_no_prior", "customer_history", False),
    "u_prior_carted_prod_match_cnt": ("Prefix item events matching items carted in past 30d prior sessions", "count", "sum(pid in prior_30d_carts)", "0_if_no_prior", "customer_history", False),
    "u_prior_purchased_prod_match_cnt": ("Prefix item events matching items purchased in past 30d prior sessions", "count", "sum(pid in prior_30d_purchs)", "0_if_no_prior", "customer_history", False),
}


def build_canonical_feature_specs() -> list[FeatureSpec]:
    """Return full FeatureSpec metadata for all 83 canonical domain-invariant features."""
    specs: list[FeatureSpec] = []
    for col in CANONICAL_83_COLS:
        defn, units, xform, miss_pol, grp, tz_flag = _UNITS_AND_DEFS[col]
        specs.append(
            FeatureSpec(
                name=col,
                definition=defn,
                dtype="float32",
                units=units,
                source_datasets=("REES46", "Retailrocket"),
                transformation=xform,
                missing_value_policy=miss_pol,
                temporal_availability="causal_observed_prefix_[0:k]_and_strict_prior_sessions_<t_sess_start",
                compatibility_status="CANONICAL_DIRECTLY_MAPPED",
                behavioural_group=grp,
                timezone_sensitive=tz_flag,
            )
        )
    return specs


def get_canonical_feature_names(include_clock_shortcuts: bool = True) -> list[str]:
    if include_clock_shortcuts:
        return list(CANONICAL_83_COLS)
    return list(CANONICAL_BEHAVIOUR_NO_CLOCK_78_COLS)


def validate_canonical_schema() -> dict[str, Any]:
    specs = build_canonical_feature_specs()
    names = [s.name for s in specs]
    assert len(specs) == 83, f"Expected 83 canonical specs, got {len(specs)}"
    assert len(set(names)) == 83, "Duplicate feature names in CANONICAL_83_COLS"
    assert not (set(names) & set(EXCLUDED_APPROX_CATEGORY_COLS)), "Approximated category features leaked into canonical 83"
    assert not (set(names) & set(FORBIDDEN_LEAKAGE_COLS)), "Forbidden leakage col inside canonical 83"
    group_counts: dict[str, int] = {}
    for s in specs:
        group_counts[s.behavioural_group] = group_counts.get(s.behavioural_group, 0) + 1
    return {
        "n_canonical_features": len(specs),
        "n_pure_behaviour_no_clock_features": len(CANONICAL_BEHAVIOUR_NO_CLOCK_78_COLS),
        "n_excluded_approx_category": len(EXCLUDED_APPROX_CATEGORY_COLS),
        "n_excluded_merchant_specific": 31,
        "timezone_sensitive_features": list(CLOCK_SHORTCUT_COLS),
        "group_counts": group_counts,
        "valid": True,
    }


def export_canonical_schema_report(out_dir: Path | str = P15_OUT_DIR) -> dict[str, Any]:
    summary = validate_canonical_schema()
    specs = [asdict(s) for s in build_canonical_feature_specs()]
    report = {
        **summary,
        "excluded_approximated_category_cols": list(EXCLUDED_APPROX_CATEGORY_COLS),
        "exclusion_justification": (
            "11 category structural features depend on merchant-specific taxonomy granularity and annotation missingness "
            "(REES46 32.2% missing vs Retailrocket 9.3% missing), and 31 brand/price/ID/prior features either do not exist "
            "or use unverified currency scaling across merchants. Neither approximated nor unavailable fields are included "
            "in the canonical 83-feature behavioural representation."
        ),
        "features": specs,
    }
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    (od / "canonical_schema_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
