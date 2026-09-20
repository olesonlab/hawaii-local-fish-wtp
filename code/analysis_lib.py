"""Analysis utilities for the Hawaiʻi local-fish DCE manuscript.

This module reconstructs choices from the FINAL Qualtrics export and FINAL QSF
by matching the entire selected fish profile (price, species/grade, origin,
freshness, sustainability), not price alone.

The code is intentionally self-contained (NumPy/SciPy) so that the econometric
specifications reported in the manuscript can be reproduced without a
specialized discrete-choice package.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2, norm

FINAL_QSF_SURVEY_ID = "SV_czN3YznDlKbv1l3"
MAIN_CAMPAIGN = "Qual2741-0311hawaiiscaled"
ATTRS = ["SQ", "price", "ahi_high", "ahi_med", "ahi_cook", "ono", "local", "fresh", "sust"]
SPECIES_WTP_ATTRS = ["ahi_high", "ahi_med", "ahi_cook", "ono"]
FOCAL_ATTRS = ["local", "sust", "fresh"]
# Report/model coefficient order after species terms is local, fresh, sustainable.
WTP_ATTRS = SPECIES_WTP_ATTRS + ["local", "fresh", "sust"]

# 2019 Hawaiʻi adult population margins used for Appendix A.6 post-stratification.
# Counts sum to 1,116,004 in each margin. Source: U.S. Census Bureau
# Population Estimates Program (2019 adult resident population; manuscript cites
# U.S. Census Bureau, 2020). Molokaʻi survey respondents are mapped to Maui County.
WEIGHTING_TARGET_COUNTS = {
    "sex": {"Male": 554053, "Female": 561951},
    "age": {"<=34": 318869, ">34": 797135},
    "county": {"Hawaii": 158312, "Honolulu": 769692, "Kauai": 56631, "Maui": 131369},
}

SPECIES_MAP = {
    "ahi highest grade": "ahi_high",
    "ahi middle grade": "ahi_med",
    "ahi medium grade": "ahi_med",
    "ahi cooking grade": "ahi_cook",
    "ono": "ono",
    "mahimahi": "mahimahi",
    "mahi-mahi": "mahimahi",
}


def _strip_tags(html: str) -> str:
    text = re.sub(r"<[^>]+>", "", str(html))
    text = text.replace("&nbsp;", " ").replace("\r", "")
    return text


def _clean_lines(text: str) -> List[str]:
    return [x.strip().lower() for x in str(text).split("\n") if x.strip()]


def parse_profile_text(text: str):
    """Parse a QSF display or Qualtrics selected-choice text into a profile.

    Returns 'optout' for the generic opt-out, otherwise a dict with price,
    species, local, fresh, sust. Returns None if the text cannot be parsed.
    """
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return None
    text = _strip_tags(text)
    if "would not choose" in text.lower():
        return "optout"
    lines = _clean_lines(text)
    if len(lines) < 5:
        return None
    price_m = re.search(r"\$\s*([\d.]+)", lines[0])
    if not price_m:
        return None
    price = float(price_m.group(1))
    species = None
    for label, code in SPECIES_MAP.items():
        if label in lines[1]:
            species = code
            break
    if species is None:
        return None
    local = int("landed in hawai" in lines[2])
    fresh = int("never frozen" in lines[3])
    sust = int(lines[4].startswith("sustainably labeled"))
    return {"price": price, "species": species, "local": local, "fresh": fresh, "sust": sust}


def profile_key(p: dict) -> Tuple:
    return (round(float(p["price"]), 2), p["species"], int(p["local"]), int(p["fresh"]), int(p["sust"]))


def parse_final_qsf(qsf_path: str | Path, enforce_final_id: bool = True):
    qsf_path = Path(qsf_path)
    with qsf_path.open(encoding="utf-8") as f:
        qsf = json.load(f)
    sid = qsf.get("SurveyEntry", {}).get("SurveyID")
    if enforce_final_id and sid != FINAL_QSF_SURVEY_ID:
        raise ValueError(
            f"This does not appear to be the final/main-wave QSF. Found SurveyID={sid!r}; "
            f"expected {FINAL_QSF_SURVEY_ID!r}. The 74-person first-pilot QSF must not be used."
        )

    questions = {}
    for e in qsf.get("SurveyElements", []):
        payload = e.get("Payload", {})
        if e.get("Element") != "SQ" or not isinstance(payload, dict):
            continue
        tag = payload.get("DataExportTag", "")
        if not tag.startswith("Q8."):
            continue
        choices = payload.get("Choices", {})
        order = payload.get("ChoiceOrder", list(choices.keys()))
        alts, optout_num = [], None
        for cnum in order:
            disp = choices[str(cnum)]["Display"]
            parsed = parse_profile_text(disp)
            if parsed == "optout":
                optout_num = str(cnum)
            elif parsed is not None:
                alts.append((str(cnum), parsed))
        if len(alts) == 2 and optout_num is not None:
            questions[tag] = {"alts": alts, "optout_num": optout_num}
    if len(questions) != 60:
        raise ValueError(f"Expected 60 fully parsed final DCE cards; found {len(questions)}")
    return qsf, questions


def load_qualtrics_xlsx(xlsx_path: str | Path) -> pd.DataFrame:
    """Load a Qualtrics XLSX whose first two data rows are metadata rows."""
    raw = pd.read_excel(xlsx_path)
    data = raw.iloc[2:].reset_index(drop=True).copy()
    data.insert(0, "resp_id", np.arange(1, len(data) + 1))
    data["duration_sec"] = pd.to_numeric(data["Duration (in seconds)"], errors="coerce")
    return data


def q8_sort_key(s: str):
    parts = s.split(".")
    return tuple(int(x) for x in parts[1:])


def reconstruct_choices(data: pd.DataFrame, cards_qsf: dict):
    """Reconstruct choices using the FULL selected profile.

    Also computes a price-only counterfactual to document the coding issue found
    during the independent audit.
    """
    q8cols = sorted([c for c in data.columns if c.startswith("Q8.") and c in cards_qsf], key=q8_sort_key)
    rows = []
    audit = {
        "failed_response_parses": [],
        "ambiguous_full_profile_matches": [],
        "equal_price_cards": [],
        "price_only_misclassified_tasks": [],
    }

    for qid, card in cards_qsf.items():
        prices = [round(a[1]["price"], 2) for a in card["alts"]]
        if len(set(prices)) < 2:
            audit["equal_price_cards"].append(qid)

    for _, row in data.iterrows():
        rid = int(row["resp_id"])
        for qid in q8cols:
            resp_text = row.get(qid)
            if pd.isna(resp_text):
                continue
            card = cards_qsf[qid]
            sig = parse_profile_text(resp_text)
            if sig is None:
                audit["failed_response_parses"].append({"resp_id": rid, "card": qid, "text": str(resp_text)})
                continue

            is_optout = sig == "optout"
            chosen_num = card["optout_num"] if is_optout else None
            price_only_num = card["optout_num"] if is_optout else None

            if not is_optout:
                matches = [cnum for cnum, attrs in card["alts"] if profile_key(attrs) == profile_key(sig)]
                if len(matches) != 1:
                    audit["ambiguous_full_profile_matches"].append(
                        {"resp_id": rid, "card": qid, "matches": matches, "profile": sig}
                    )
                    continue
                chosen_num = matches[0]
                # This reproduces the former erroneous price-only matching rule for audit only.
                for cnum, attrs in card["alts"]:
                    if abs(float(attrs["price"]) - float(sig["price"])) < 0.01:
                        price_only_num = cnum
                        break
                if price_only_num != chosen_num:
                    audit["price_only_misclassified_tasks"].append(
                        {"resp_id": rid, "card": qid, "correct_choice_num": chosen_num, "price_only_choice_num": price_only_num}
                    )

            for alt_idx, (cnum, attrs) in enumerate(card["alts"], start=1):
                rows.append(
                    {
                        "resp_id": rid,
                        "card": qid,
                        "alt": alt_idx,
                        "chosen": int(cnum == chosen_num),
                        "price": attrs["price"],
                        "species": attrs["species"],
                        "local": attrs["local"],
                        "fresh": attrs["fresh"],
                        "sust": attrs["sust"],
                        "SQ": 0,
                    }
                )
            rows.append(
                {
                    "resp_id": rid,
                    "card": qid,
                    "alt": 3,
                    "chosen": int(is_optout),
                    "price": 0.0,
                    "species": None,
                    "local": 0,
                    "fresh": 0,
                    "sust": 0,
                    "SQ": 1,
                }
            )

    long_df = pd.DataFrame(rows)
    chk = long_df.groupby(["resp_id", "card"])["chosen"].sum()
    audit["choice_tasks"] = int(len(chk))
    audit["tasks_with_exactly_one_choice"] = int((chk == 1).sum())
    audit["tasks_with_no_choice"] = int((chk == 0).sum())
    audit["n_equal_price_cards"] = len(audit["equal_price_cards"])
    audit["n_price_only_misclassified_tasks_all_waves"] = len(audit["price_only_misclassified_tasks"])
    return long_df, audit


def add_design_dummies(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    x["ahi_high"] = (x["species"] == "ahi_high").astype(float)
    x["ahi_med"] = (x["species"] == "ahi_med").astype(float)
    x["ahi_cook"] = (x["species"] == "ahi_cook").astype(float)
    x["ono"] = (x["species"] == "ono").astype(float)
    return x


def make_analytical_sample(
    data: pd.DataFrame,
    long_all: pd.DataFrame,
    main_campaign: str = MAIN_CAMPAIGN,
    duration_limit_sec: float = 2400,
):
    main = data[(data["opp"] == main_campaign) & (data["DistributionChannel"] != "preview")].copy()
    counts = {"main_wave_completed": int(len(main))}
    slow = main["duration_sec"] > duration_limit_sec
    counts["slow_gt_40min"] = int(slow.sum())
    main = main.loc[~slow].copy()

    task_counts = long_all.groupby("resp_id")["card"].nunique()
    sq_chosen = long_all[(long_all["SQ"] == 1) & (long_all["chosen"] == 1)].groupby("resp_id").size()
    optout_count = sq_chosen.reindex(task_counts.index, fill_value=0)
    persistent = set(optout_count[(task_counts == 6) & (optout_count == 6)].index)
    mask = main["resp_id"].isin(persistent)
    counts["additional_persistent_optout_6_of_6"] = int(mask.sum())
    main = main.loc[~mask].copy()

    long_analytical = long_all[long_all["resp_id"].isin(main["resp_id"])].copy()
    long_analytical = add_design_dummies(long_analytical)
    counts["final_n"] = int(main.shape[0])
    counts["choice_tasks_final"] = int(long_analytical.groupby(["resp_id", "card"]).ngroups)
    counts["task_count_distribution"] = {
        str(k): int(v) for k, v in long_analytical.groupby("resp_id")["card"].nunique().value_counts().sort_index().items()
    }
    # The final dataset used in the manuscript should reproduce these values exactly.
    if counts["final_n"] != 359 or counts["task_count_distribution"] != {"6": 359}:
        raise ValueError(f"Unexpected analytical sample: {counts}")
    return main, long_analytical, counts


def scrub_pii(df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "IPAddress", "LocationLatitude", "LocationLongitude", "RecipientLastName",
        "RecipientFirstName", "RecipientEmail", "ExternalReference",
    ]
    return df.drop(columns=[c for c in cols if c in df.columns])


def make_group_variables(long_df: pd.DataFrame, demo: pd.DataFrame) -> pd.DataFrame:
    d = long_df.merge(demo[["resp_id", "Q124", "Q33", "Q9", "Q25"]], on="resp_id", how="left")
    young = {"18 - 24", "25 - 34"}
    d["age_group"] = d["Q124"].apply(
        lambda x: "Young (<=34)" if x in young else ("Adult (>34)" if pd.notna(x) else np.nan)
    )
    below = {"Up to $20,000 per year", "$20,001 to $40,000 per year", "$40,001 to $60,000 per year"}
    d["income_group"] = d["Q33"].apply(
        lambda v: np.nan if pd.isna(v) or v == "Prefer not to answer" else ("Lower-income analysis group" if v in below else "Higher-income analysis group")
    )
    fishing = {
        "Fishing for fun", "Fishing for food for my household or family",
        "Fishing to share catch with other members of the community",
        "Fishing for special occasions or events", "Fishing as a cultural practice", "Commercial fishing",
    }
    def fs(v):
        if pd.isna(v):
            return np.nan
        sels = [s.strip() for s in str(v).split(",")]
        if "Fishing for food for my household or family" in sels:
            return "Fish for food"
        if not any(s in fishing for s in sels):
            return "Non-fishing"
        return np.nan
    d["fish_group"] = d["Q9"].apply(fs)
    return d


# ---------- Conditional logit ----------
def choice_arrays(df: pd.DataFrame, attrs: List[str] = ATTRS):
    groups = list(df.groupby(["resp_id", "card"], sort=False))
    X = np.stack([g.sort_values("alt")[attrs].to_numpy(float) for _, g in groups])
    chosen = np.array([np.argmax(g.sort_values("alt")["chosen"].to_numpy()) for _, g in groups])
    resp = np.array([key[0] for key, _ in groups])
    return X, chosen, resp


def cl_fg(beta: np.ndarray, X: np.ndarray, chosen: np.ndarray):
    V = np.einsum("tak,k->ta", X, beta)
    vmax = V.max(1, keepdims=True)
    E = np.exp(V - vmax)
    P = E / E.sum(1, keepdims=True)
    ll = (V[np.arange(len(chosen)), chosen] - vmax[:, 0] - np.log(E.sum(1))).sum()
    grad = X[np.arange(len(chosen)), chosen, :].sum(0) - np.einsum("ta,tak->k", P, X)
    return -ll, -grad


def cl_hessian_negll(beta: np.ndarray, X: np.ndarray):
    V = np.einsum("tak,k->ta", X, beta)
    E = np.exp(V - V.max(1, keepdims=True))
    P = E / E.sum(1, keepdims=True)
    term1 = np.einsum("ta,tai,taj->ij", P, X, X)
    means = np.einsum("ta,tak->tk", P, X)
    return term1 - np.einsum("ti,tj->ij", means, means)


def wtp_delta(beta: np.ndarray, cov: np.ndarray, attrs: List[str] = ATTRS):
    bp = beta[attrs.index("price")]
    pi = attrs.index("price")
    out = {}
    for a in WTP_ATTRS:
        j = attrs.index(a)
        bk = beta[j]
        w = -bk / bp
        g = np.zeros(len(beta))
        g[j] = -1 / bp
        g[pi] = bk / (bp ** 2)
        var = float(g @ cov @ g)
        se = math.sqrt(max(var, 0.0))
        out[a] = {"wtp": float(w), "se": se, "ci_lo": float(w - 1.96 * se), "ci_hi": float(w + 1.96 * se)}
    return out


def fit_cl(df: pd.DataFrame, attrs: List[str] = ATTRS, start: np.ndarray | None = None, clustered: bool = False):
    X, chosen, resp = choice_arrays(df, attrs)
    if start is None:
        start = np.zeros(len(attrs))
    r = minimize(cl_fg, start, args=(X, chosen), jac=True, method="BFGS", options={"gtol": 1e-8, "maxiter": 3000})
    beta = r.x
    H = cl_hessian_negll(beta, X)
    bread = np.linalg.inv(H)
    if clustered:
        V = np.einsum("tak,k->ta", X, beta)
        E = np.exp(V - V.max(1, keepdims=True))
        P = E / E.sum(1, keepdims=True)
        task_scores = X[np.arange(len(chosen)), chosen, :] - np.einsum("ta,tak->tk", P, X)
        uniq = np.unique(resp)
        S = np.stack([task_scores[resp == rid].sum(0) for rid in uniq])
        cov = bread @ (S.T @ S) @ bread
    else:
        cov = bread
    se = np.sqrt(np.diag(cov))
    p = 2 * (1 - norm.cdf(np.abs(beta / se)))
    return {
        "beta": beta, "cov": cov, "se": se, "p": p, "wtp": wtp_delta(beta, cov, attrs),
        "ll": float(-r.fun), "n": int(df["resp_id"].nunique()), "attrs": attrs,
        "max_abs_gradient": float(np.max(np.abs(cl_fg(beta, X, chosen)[1]))),
    }


def _weighted_cl_fg(beta: np.ndarray, X: np.ndarray, chosen: np.ndarray, task_weights: np.ndarray):
    """Negative weighted CL log likelihood and gradient for fixed task weights."""
    V = np.einsum("tak,k->ta", X, beta)
    vmax = V.max(1, keepdims=True)
    E = np.exp(V - vmax)
    P = E / E.sum(1, keepdims=True)
    ll_i = V[np.arange(len(chosen)), chosen] - vmax[:, 0] - np.log(E.sum(1))
    score_i = X[np.arange(len(chosen)), chosen, :] - np.einsum("ta,tak->tk", P, X)
    return -float(np.dot(task_weights, ll_i)), -np.einsum("t,tk->k", task_weights, score_i)


def _weighted_cl_hessian_negll(beta: np.ndarray, X: np.ndarray, task_weights: np.ndarray):
    V = np.einsum("tak,k->ta", X, beta)
    E = np.exp(V - V.max(1, keepdims=True))
    P = E / E.sum(1, keepdims=True)
    means = np.einsum("ta,tak->tk", P, X)
    cov_t = np.einsum("ta,tak,tal->tkl", P, X, X) - np.einsum("tk,tl->tkl", means, means)
    return np.einsum("t,tkl->kl", task_weights, cov_t)


def fit_cl_weighted(
    df: pd.DataFrame,
    respondent_weights: Dict[str, float],
    attrs: List[str] = ATTRS,
    start: np.ndarray | None = None,
):
    """Conditional logit with fixed respondent post-stratification weights.

    The same respondent weight is applied to each of that respondent's six choice
    tasks. Uncertainty uses a respondent-clustered sandwich covariance with the
    post-stratification weights treated as fixed, matching Appendix A.6.
    """
    X, chosen, resp = choice_arrays(df, attrs)
    task_weights = np.array([respondent_weights[str(r)] for r in resp], dtype=float)
    if start is None:
        start = np.zeros(len(attrs))
    r = minimize(
        _weighted_cl_fg, start, args=(X, chosen, task_weights), jac=True, method="BFGS",
        options={"gtol": 1e-8, "maxiter": 3000},
    )
    beta = r.x
    H = _weighted_cl_hessian_negll(beta, X, task_weights)
    bread = np.linalg.inv(H)

    V = np.einsum("tak,k->ta", X, beta)
    E = np.exp(V - V.max(1, keepdims=True))
    P = E / E.sum(1, keepdims=True)
    task_scores = (X[np.arange(len(chosen)), chosen, :] - np.einsum("ta,tak->tk", P, X)) * task_weights[:, None]
    uniq = np.unique(resp)
    S = np.stack([task_scores[resp == rid].sum(0) for rid in uniq])
    cov = bread @ (S.T @ S) @ bread
    se = np.sqrt(np.diag(cov))
    p = 2 * (1 - norm.cdf(np.abs(beta / se)))
    return {
        "beta": beta, "cov": cov, "se": se, "p": p, "wtp": wtp_delta(beta, cov, attrs),
        "ll_weighted": float(-r.fun), "n": int(df["resp_id"].nunique()), "attrs": attrs,
        "max_abs_gradient": float(np.max(np.abs(_weighted_cl_fg(beta, X, chosen, task_weights)[1]))),
    }


def wtp_difference_test(fit: dict, a1: str, a2: str):
    beta, cov, attrs = fit["beta"], fit["cov"], fit["attrs"]
    bp = beta[attrs.index("price")]
    pi = attrs.index("price")
    def grad(a):
        j = attrs.index(a); g = np.zeros(len(beta)); g[j] = -1 / bp; g[pi] = beta[j] / bp**2; return g
    w1, w2 = fit["wtp"][a1]["wtp"], fit["wtp"][a2]["wtp"]
    gd = grad(a1) - grad(a2)
    se = math.sqrt(float(gd @ cov @ gd))
    z = (w1 - w2) / se
    p = 2 * (1 - norm.cdf(abs(z)))
    return {"a1": a1, "a2": a2, "diff": w1 - w2, "se": se, "z": z, "p": p}


# ---------- Panel mixed logit ----------
def panel_arrays(long_df: pd.DataFrame):
    ids = sorted(long_df["resp_id"].unique())
    nr = len(ids)
    X = np.zeros((nr, 6, 3, len(ATTRS)))
    Y = np.zeros((nr, 6, 3))
    for i, rid in enumerate(ids):
        rdf = long_df[long_df["resp_id"] == rid]
        cards = sorted(rdf["card"].unique(), key=q8_sort_key)
        if len(cards) != 6:
            raise ValueError(f"Respondent {rid} has {len(cards)} tasks, expected 6")
        for t, card in enumerate(cards):
            g = rdf[rdf["card"] == card].sort_values("alt")
            X[i, t] = g[ATTRS].to_numpy(float)
            Y[i, t] = g["chosen"].to_numpy(float)
    return ids, X, Y


def halton(n: int, base: int = 2):
    seq = np.zeros(n)
    for i in range(n):
        f = 1.0; r = 0.0; x = i + 1
        while x:
            f /= base; r += f * (x % base); x //= base
        seq[i] = r
    return seq


def halton_normal_draws(nr: int, D: int):
    return norm.ppf(np.clip(halton(nr * D).reshape(nr, D), 0.001, 0.999))


def numerical_hessian_from_gradient(func, x, args=(), eps=1e-4):
    H = np.zeros((len(x), len(x)))
    for j in range(len(x)):
        h = eps * max(1.0, abs(x[j]))
        xp = x.copy(); xm = x.copy(); xp[j] += h; xm[j] -= h
        gp = func(xp, *args)[1]; gm = func(xm, *args)[1]
        H[:, j] = (gp - gm) / (2 * h)
    return (H + H.T) / 2


def fit_mxl(long_df: pd.DataFrame, draws_count: int = 200, start=None, compute_se: bool = True):
    ids, X4, Y = panel_arrays(long_df)
    nr = len(ids)
    chosen_idx = Y.argmax(axis=2)
    ir = np.arange(nr)[:, None]; it = np.arange(6)[None, :]
    Xchosen = X4[ir, it, chosen_idx, :]
    Z = halton_normal_draws(nr, draws_count)

    def fg(th, Z):
        D = Z.shape[1]
        mu = th[0]; sig = np.exp(th[1]); bf = th[2:]
        bsq = mu + sig * Z
        Vfix = np.einsum("rtak,k->rta", X4[:, :, :, 1:], bf)
        V = Vfix[:, None, :, :] + X4[:, :, :, 0][:, None, :, :] * bsq[:, :, None, None]
        E = np.exp(V - V.max(3, keepdims=True)); P = E / E.sum(3, keepdims=True)
        cp = (P * Y[:, None, :, :]).sum(3)
        logL = np.log(np.clip(cp, 1e-300, None)).sum(2)
        m = logL.max(1, keepdims=True); e = np.exp(logL - m); den = e.sum(1, keepdims=True); q = e / den
        ll = (m[:, 0] + np.log(den[:, 0]) - np.log(D)).sum()
        EX = np.einsum("rdta,rtak->rdtk", P, X4)
        S = (Xchosen[:, None, :, :] - EX).sum(2)
        g = np.empty(10)
        g[0] = (q * S[:, :, 0]).sum()
        g[1] = (q * S[:, :, 0] * (sig * Z)).sum()
        for j in range(8):
            g[j + 2] = (q * S[:, :, j + 1]).sum()
        return -ll, -g

    if start is None:
        start = np.array([-1.2, np.log(1.77), -0.08, 1.02, 0.56, 0.25, -0.20, 0.82, 0.51, 0.83])
    r = minimize(fg, np.asarray(start, float), args=(Z,), jac=True, method="BFGS", options={"gtol": 1e-6, "maxiter": 1500})
    th = r.x
    sq_sd = float(np.exp(th[1]))
    fixed_price = th[2]
    wtp = {a: float(-th[j] / fixed_price) for j, a in enumerate(WTP_ATTRS, start=3)}
    result = {
        "theta": th, "ll": float(-r.fun), "sq_mean": float(th[0]), "sq_sd": sq_sd,
        "wtp": wtp, "draws": draws_count, "max_abs_gradient": float(np.max(np.abs(fg(th, Z)[1]))),
    }
    if compute_se:
        H = numerical_hessian_from_gradient(fg, th, (Z,))
        cov = np.linalg.inv(H)
        se_raw = np.sqrt(np.diag(cov))
        se_sq_sd = float(sq_sd * se_raw[1])
        estimates = np.r_[th[0], sq_sd, th[2:]]
        ses = np.r_[se_raw[0], se_sq_sd, se_raw[2:]]
        p = 2 * (1 - norm.cdf(np.abs(estimates / ses)))
        result.update({"cov_theta": cov, "estimates_report_order": estimates, "se_report_order": ses, "p_report_order": p})
    return result



# ---------- Latent class model ----------
def fit_lcm_candidates(long_df: pd.DataFrame, cl_fit: dict, starts3=35, starts4=80, seed=20260907):
    """Estimate 2-, 3-, and 4-class LCMs with deterministic class-splitting multistarts.

    The 3-class search splits the converged 2-class solution; the 4-class search
    splits the converged 3-class solution. This is much faster than unconstrained
    random starts while still exploring multiple basins. Separate RNG streams
    use the same fixed seed so results are deterministic.
    """
    ids, X4, Y = panel_arrays(long_df)
    nr = len(ids); K = len(ATTRS)
    chosen_idx = Y.argmax(axis=2); ir = np.arange(nr)[:, None]; it = np.arange(6)[None, :]
    Xchosen = X4[ir, it, chosen_idx, :]

    def fg(par, C):
        betas = par[: C * K].reshape(C, K)
        gam = np.r_[par[C * K :], 0.0]
        ex = np.exp(gam - gam.max()); pi = ex / ex.sum()
        lls = np.zeros((nr, C)); scores = np.zeros((nr, C, K))
        for c in range(C):
            V = np.einsum("rtak,k->rta", X4, betas[c])
            E = np.exp(V - V.max(2, keepdims=True)); P = E / E.sum(2, keepdims=True)
            cp = (P * Y).sum(2); lls[:, c] = np.log(np.clip(cp, 1e-300, None)).sum(1)
            EX = np.einsum("rta,rtak->rtk", P, X4)
            scores[:, c, :] = (Xchosen - EX).sum(1)
        ln = lls + np.log(pi)[None, :]
        m = ln.max(1, keepdims=True); en = np.exp(ln - m); den = en.sum(1, keepdims=True); post = en / den
        ll = (m[:, 0] + np.log(den[:, 0])).sum()
        gb = np.einsum("rc,rck->ck", post, scores)
        gg = np.array([(post[:, j] - pi[j]).sum() for j in range(C - 1)])
        return -ll, -np.r_[gb.ravel(), gg]

    # Two-class solution from broad, historically informed but deliberately rough starts.
    b1 = np.array([-2.08, -0.068, 1.12, 0.80, 0.42, -0.09, 0.68, 0.40, 0.76])
    b2 = np.array([-0.14, -0.112, 0.90, 0.14, 0.12, -0.26, 0.93, 0.63, 0.85])
    r2 = minimize(fg, np.r_[b1, b2, np.log(0.563 / 0.437)], args=(2,), jac=True,
                  method="BFGS", options={"gtol": 1e-7, "maxiter": 3000})

    def unpack_parent(par, C):
        betas = par[: C*K].reshape(C, K)
        gam = np.r_[par[C*K:], 0.0]
        ex = np.exp(gam - gam.max()); shares = ex/ex.sum()
        return betas, shares

    scales = [0.15, 0.30, 0.50, 0.80, 1.20]
    base_sd = np.array([1.2, 0.08, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7])

    def split_multistart(parent, parent_C, N, rng):
        pb, ps = unpack_parent(parent.x, parent_C)
        results = []
        for n in range(N):
            split = n % parent_C
            scale = scales[(n // parent_C) % len(scales)]
            delta = rng.normal(0, scale * base_sd)
            frac = rng.uniform(0.2, 0.8)
            betas, shares = [], []
            for c in range(parent_C):
                if c == split:
                    betas.extend([pb[c] + delta, pb[c] - delta])
                    shares.extend([ps[c] * frac, ps[c] * (1-frac)])
                else:
                    betas.append(pb[c]); shares.append(ps[c])
            betas = np.stack(betas); shares = np.asarray(shares)
            logits = np.log(shares[:-1] / shares[-1])
            start = np.r_[betas.ravel(), logits]
            r = minimize(fg, start, args=(parent_C+1,), jac=True, method="BFGS",
                         options={"gtol": 1e-6, "maxiter": 3000})
            results.append(r)
        return min(results, key=lambda z: z.fun), [float(-r.fun) for r in results]

    # Separate deterministic streams make the searches reproducible and independently repeatable.
    r3, ll3_starts = split_multistart(r2, 2, starts3, np.random.default_rng(seed))
    r4, ll4_starts = split_multistart(r3, 3, starts4, np.random.default_rng(seed))
    fits = {2: r2, 3: r3, 4: r4}
    fitstats = {}
    for C, r in fits.items():
        k = C * K + C - 1; ll = -r.fun
        fitstats[C] = {"ll": float(ll), "K": k, "AIC": float(-2 * ll + 2 * k), "BIC": float(-2 * ll + k * np.log(nr))}

    # Retain the 2-class solution for the manuscript on parsimony/interpretability grounds.
    # BIC is modestly lower for 3 classes, but that solution mainly subdivides the
    # smaller 2-class segment while leaving the larger class essentially unchanged.
    p2 = r2.x
    H2 = numerical_hessian_from_gradient(fg, p2, (2,))
    V2 = np.linalg.inv(H2); se2 = np.sqrt(np.diag(V2)); pv2 = 2 * (1 - norm.cdf(np.abs(p2 / se2)))
    beta2 = p2[: 2 * K].reshape(2, K)
    logits2 = np.r_[p2[2 * K :], 0.0]; ex2 = np.exp(logits2 - logits2.max()); pi2 = ex2 / ex2.sum()

    price_idx = ATTRS.index("price")
    provenance = int(np.argmax(beta2[:, price_idx]))  # less-negative price coefficient
    selective = [c for c in range(2) if c != provenance][0]
    order2 = [provenance, selective]
    labels2 = ["Provenance/quality-driven", "Price-sensitive/selective"]
    classes = []
    for label, c in zip(labels2, order2):
        b = beta2[c]; base = c * K
        classes.append({
            "label": label, "computational_class": c + 1, "share": float(pi2[c]),
            "beta": b, "se": se2[base : base + K], "p": pv2[base : base + K],
            "wtp": {a: float(-b[ATTRS.index(a)] / b[price_idx]) for a in WTP_ATTRS},
        })

    # Classification diagnostics for the retained 2-class model.
    betas = beta2
    gam = logits2
    lls = np.zeros((nr, 2))
    for c in range(2):
        V = np.einsum("rtak,k->rta", X4, betas[c])
        E = np.exp(V - V.max(2, keepdims=True)); P = E / E.sum(2, keepdims=True)
        cp = (P * Y).sum(2); lls[:, c] = np.log(np.clip(cp, 1e-300, None)).sum(1)
    ln = lls + np.log(pi2)[None, :]
    m = ln.max(1, keepdims=True); en = np.exp(ln - m); post = en / en.sum(1, keepdims=True)
    entropy = -np.sum(post * np.log(np.clip(post, 1e-300, None)))
    normalized_entropy = 1 - entropy / (nr * np.log(2))
    mean_max_posterior = float(post.max(1).mean())

    # Record how the 3-class sensitivity solution splits the retained structure.
    beta3, pi3 = unpack_parent(r3.x, 3)
    price_sensitive3 = int(np.argmin(beta3[:, price_idx]))
    sq_idx = ATTRS.index("SQ")
    remaining3 = [c for c in range(3) if c != price_sensitive3]
    selective3 = max(remaining3, key=lambda c: beta3[c, sq_idx])
    provenance3 = [c for c in remaining3 if c != selective3][0]
    sensitivity3 = {
        "provenance_quality_share": float(pi3[provenance3]),
        "selective_premium_share": float(pi3[selective3]),
        "price_sensitive_share": float(pi3[price_sensitive3]),
    }

    return {
        "fit_stats": fitstats, "classes": classes, "selected_classes": 2,
        "classification": {
            "normalized_entropy": float(normalized_entropy),
            "mean_max_posterior_probability": mean_max_posterior,
        },
        "sensitivity_3class_shares": sensitivity3,
        "raw_results": fits,
        "multistart_summary": {
            "starts_3class": starts3, "starts_4class": starts4,
            "best_3class_ll": max(ll3_starts), "best_4class_ll": max(ll4_starts),
            "top5_3class_ll": sorted(ll3_starts, reverse=True)[:5],
            "top5_4class_ll": sorted(ll4_starts, reverse=True)[:5],
            "seed_each_search": seed,
        },
    }


# ---------- Appendix robustness ----------
def _weighting_age_group(v):
    if v in ("18 - 24", "25 - 34"):
        return "<=34"
    if v in ("35 - 44", "45 - 54", "55 - 64", "65 - 74", "75 - 84"):
        return ">34"
    return None


def _weighting_county_group(v):
    return {
        "Oʻahu": "Honolulu", "Hawaiʻi": "Hawaii", "Kauaʻi": "Kauai",
        "Maui": "Maui", "Molokaʻi": "Maui",
    }.get(v)


def population_weighting_sensitivity(long_df: pd.DataFrame, demo: pd.DataFrame, full_fit: dict):
    """Appendix A.6 post-stratification sensitivity analysis.

    Rakes respondent weights to the 2019 Hawaiʻi adult population marginal
    distributions for binary sex, age (<=34 vs >34), and county. Respondents
    outside the Census binary sex categories are omitted from this sensitivity
    analysis only. The main unweighted N=359 model remains primary.
    """
    req = {"resp_id", "Q22", "Q25", "Q124"}
    missing = req - set(demo.columns)
    if missing:
        raise ValueError(f"Weighting analysis requires demographic columns: {sorted(missing)}")

    d = demo[["resp_id", "Q22", "Q25", "Q124"]].copy()
    d["resp_id"] = d["resp_id"].astype(str)
    d["weight_sex"] = d["Q25"].where(d["Q25"].isin(["Male", "Female"]))
    d["weight_age"] = d["Q124"].map(_weighting_age_group)
    d["weight_county"] = d["Q22"].map(_weighting_county_group)
    eligible = d.dropna(subset=["weight_sex", "weight_age", "weight_county"]).copy()
    ids = eligible["resp_id"].tolist()
    if len(ids) != 356:
        raise ValueError(f"Expected 356 weighting-eligible respondents, found {len(ids)}")

    props = {
        var: {k: n / sum(counts.values()) for k, n in counts.items()}
        for var, counts in WEIGHTING_TARGET_COUNTS.items()
    }
    cat_col = {"sex": "weight_sex", "age": "weight_age", "county": "weight_county"}
    weights = {rid: 1.0 for rid in ids}
    iterations = 0
    for iterations in range(1, 1001):
        old = np.array([weights[rid] for rid in ids])
        for var in ("sex", "age", "county"):
            col = cat_col[var]
            cur = {k: 0.0 for k in props[var]}
            for row in eligible[["resp_id", col]].itertuples(index=False):
                cur[getattr(row, col)] += weights[row.resp_id]
            for level, target_prop in props[var].items():
                factor = (target_prop * len(ids)) / cur[level]
                for row in eligible[["resp_id", col]].itertuples(index=False):
                    if getattr(row, col) == level:
                        weights[row.resp_id] *= factor
        new = np.array([weights[rid] for rid in ids])
        if np.max(np.abs(new - old)) < 1e-12:
            break

    sub = long_df[long_df["resp_id"].astype(str).isin(ids)].copy()
    # Ensure respondent IDs are string-compatible with the weight map.
    sub["resp_id"] = sub["resp_id"].astype(str)
    unweighted_356 = fit_cl(sub, start=full_fit["beta"])
    weighted = fit_cl_weighted(sub, weights, start=unweighted_356["beta"])

    rows = []
    for a in WTP_ATTRS:
        u359 = full_fit["wtp"][a]
        u356 = unweighted_356["wtp"][a]
        w = weighted["wtp"][a]
        rows.append({
            "attribute": a,
            "unweighted_n359_wtp": u359["wtp"],
            "unweighted_binary_sex_n356_wtp": u356["wtp"],
            "weighted_n356_wtp": w["wtp"],
            "weighted_cluster_se": w["se"],
            "weighted_ci_lo": w["ci_lo"],
            "weighted_ci_hi": w["ci_hi"],
            "weighted_minus_unweighted_n359": w["wtp"] - u359["wtp"],
            "percent_change_vs_unweighted_n359": 100 * (w["wtp"] - u359["wtp"]) / abs(u359["wtp"]),
        })

    wv = np.array(list(weights.values()), dtype=float)
    achieved = {}
    for var in ("sex", "age", "county"):
        col = cat_col[var]
        vals = {}
        for level in props[var]:
            mask = eligible[col] == level
            vals[level] = float(sum(weights[rid] for rid in eligible.loc[mask, "resp_id"]) / wv.sum())
        achieved[var] = vals
    diagnostics = {
        "method": "Iterative proportional fitting (raking) to 2019 Hawaiʻi adult population margins for binary sex, age (<=34 vs >34), and county; Maui and Molokaʻi survey respondents mapped to Maui County.",
        "n_full": int(full_fit["n"]),
        "n_weighted": len(ids),
        "target_counts": WEIGHTING_TARGET_COUNTS,
        "target_proportions": props,
        "achieved_proportions": achieved,
        "iterations": iterations,
        "weight_min": float(wv.min()),
        "weight_max": float(wv.max()),
        "weight_mean": float(wv.mean()),
        "weight_sd": float(wv.std(ddof=0)),
        "effective_sample_size": float(wv.sum() ** 2 / (wv @ wv)),
        "weighted_price_coef": float(weighted["beta"][ATTRS.index("price")]),
        "unweighted_price_coef_n359": float(full_fit["beta"][ATTRS.index("price")]),
        "max_abs_gradient_weighted": weighted["max_abs_gradient"],
    }
    return rows, diagnostics


def optout_sensitivity(long_df, grouped_df, full_fit):
    sq = long_df[(long_df["SQ"] == 1) & (long_df["chosen"] == 1)].groupby("resp_id").size()
    sq = sq.reindex(long_df["resp_id"].unique(), fill_value=0)
    out = []
    for label, threshold in [("Full sample", None), ("Excl. opt out >=5/6", 5), ("Excl. opt out >=4/6", 4)]:
        ids = set(long_df["resp_id"].unique()) if threshold is None else set(sq[sq < threshold].index)
        fit = fit_cl(grouped_df[grouped_df["resp_id"].isin(ids)], start=full_fit["beta"])
        out.append({"Sample": label, "N": fit["n"], **{a: fit["wtp"][a]["wtp"] for a in ["local", "sust", "fresh", "ahi_high"]}})
    return out


def subgroup_analysis(grouped_df: pd.DataFrame, full_fit: dict):
    frames = {
        "Full sample": grouped_df,
        "Young (<=34)": grouped_df[grouped_df["age_group"] == "Young (<=34)"],
        "Adult (>34)": grouped_df[grouped_df["age_group"] == "Adult (>34)"],
        "Female": grouped_df[grouped_df["Q25"] == "Female"],
        "Male": grouped_df[grouped_df["Q25"] == "Male"],
        "Lower-income analysis group": grouped_df[grouped_df["income_group"] == "Lower-income analysis group"],
        "Higher-income analysis group": grouped_df[grouped_df["income_group"] == "Higher-income analysis group"],
        "Fish for food": grouped_df[grouped_df["fish_group"] == "Fish for food"],
        "Non-fishing": grouped_df[grouped_df["fish_group"] == "Non-fishing"],
    }
    fits = {k: fit_cl(v, start=full_fit["beta"]) for k, v in frames.items()}
    pairs = [
        ("Age", "Young (<=34)", "Adult (>34)"),
        ("Gender", "Female", "Male"),
        ("Income", "Lower-income analysis group", "Higher-income analysis group"),
        ("Fishing", "Fish for food", "Non-fishing"),
    ]
    diffs = []
    for dim, g1, g2 in pairs:
        for a in FOCAL_ATTRS:
            x1 = fits[g1]["wtp"][a]; x2 = fits[g2]["wtp"][a]
            d = x1["wtp"] - x2["wtp"]; se = math.hypot(x1["se"], x2["se"]); z = d / se
            diffs.append({"dimension": dim, "attribute": a, "group1": g1, "group2": g2, "wtp1": x1["wtp"], "wtp2": x2["wtp"], "diff": d, "se_diff": se, "z": z, "p": 2 * (1 - norm.cdf(abs(z)))})
    # Additional four gender species/grade tests, outside the manuscript's 12-test Bonferroni family.
    gender_extra = []
    for a in SPECIES_WTP_ATTRS:
        x1 = fits["Female"]["wtp"][a]; x2 = fits["Male"]["wtp"][a]
        d = x1["wtp"] - x2["wtp"]; se = math.hypot(x1["se"], x2["se"]); z = d / se
        gender_extra.append({"dimension": "Gender", "attribute": a, "wtp1": x1["wtp"], "wtp2": x2["wtp"], "diff": d, "se_diff": se, "z": z, "p": 2 * (1 - norm.cdf(abs(z)))})
    return fits, diffs, gender_extra


def local_fishery_table(demo: pd.DataFrame):
    vals = demo["Q103"].dropna().astype(str)
    fish = [
        "Small-boat fishery", "Shore fishing", "Spearfishing",
        "Aquaculture within Hawaiʻi waters", "Hawaiʻi longline fishery",
    ]
    rows = []
    for item in fish:
        n = int(vals.str.split(",").apply(lambda xs: item in [x.strip() for x in xs]).sum())
        rows.append({"Fishery type": item, "n": n, "% of respondents": 100 * n / len(vals)})
    return rows, int(len(vals))


def interaction_robustness(long_df: pd.DataFrame):
    d = long_df.copy()
    d["local_sust"] = d["local"] * d["sust"]
    d["local_fresh"] = d["local"] * d["fresh"]
    d["sust_fresh"] = d["sust"] * d["fresh"]
    d["three"] = d["local"] * d["sust"] * d["fresh"]
    pair_attrs = ATTRS + ["local_sust", "local_fresh", "sust_fresh"]
    full_attrs = pair_attrs + ["three"]
    pfit = fit_cl(d, attrs=pair_attrs, clustered=True)
    ffit = fit_cl(d, attrs=full_attrs, start=np.r_[pfit["beta"], 0.0], clustered=True)

    q = pfit["beta"][-3:]; V = pfit["cov"][-3:, -3:]
    wald = float(q @ np.linalg.inv(V) @ q); wald_p = float(chi2.sf(wald, 3))

    # Joint test of all interaction terms in the full factorial specification.
    full_int_inds = [full_attrs.index(x) for x in ["local_sust", "local_fresh", "sust_fresh", "three"]]
    q4 = ffit["beta"][full_int_inds]
    V4 = ffit["cov"][np.ix_(full_int_inds, full_int_inds)]
    wald4 = float(q4 @ np.linalg.inv(V4) @ q4)
    wald4_p = float(chi2.sf(wald4, 4))

    terms = []
    for a in ["local_sust", "local_fresh", "sust_fresh"]:
        j = pair_attrs.index(a)
        terms.append({"term": a, "beta": float(pfit["beta"][j]), "clustered_se": float(pfit["se"][j]), "p": float(pfit["p"][j])})
    j3 = full_attrs.index("three")
    terms.append({"term": "three", "beta": float(ffit["beta"][j3]), "clustered_se": float(ffit["se"][j3]), "p": float(ffit["p"][j3])})

    # Implied WTP for all three attributes under the pairwise-interaction model.
    inds = [pair_attrs.index(x) for x in ["local", "sust", "fresh", "local_sust", "local_fresh", "sust_fresh"]]
    pi = pair_attrs.index("price"); num = float(sum(pfit["beta"][i] for i in inds)); bp = float(pfit["beta"][pi])
    w = -num / bp
    g = np.zeros(len(pair_attrs)); g[inds] = -1 / bp; g[pi] = num / bp**2
    se = math.sqrt(float(g @ pfit["cov"] @ g))

    # Same bundle under the full factorial specification, including the three-way term.
    full_inds = [full_attrs.index(x) for x in ["local", "sust", "fresh", "local_sust", "local_fresh", "sust_fresh", "three"]]
    fpi = full_attrs.index("price"); fnum = float(sum(ffit["beta"][i] for i in full_inds)); fbp = float(ffit["beta"][fpi])
    fw = -fnum / fbp
    fg = np.zeros(len(full_attrs)); fg[full_inds] = -1 / fbp; fg[fpi] = fnum / fbp**2
    fse = math.sqrt(float(fg @ ffit["cov"] @ fg))

    return {
        "pairwise_fit": pfit, "full_factorial_fit": ffit,
        "wald_chi2_3": wald, "wald_p": wald_p,
        "wald_chi2_4": wald4, "wald4_p": wald4_p,
        "terms": terms,
        "all_three_wtp": w, "all_three_se": se, "all_three_ci": [w - 1.96 * se, w + 1.96 * se],
        "all_three_wtp_full_factorial": fw,
        "all_three_se_full_factorial": fse,
        "all_three_ci_full_factorial": [fw - 1.96 * fse, fw + 1.96 * fse],
    }


def jsonable(obj):
    if isinstance(obj, dict): return {str(k): jsonable(v) for k, v in obj.items() if k != "raw_results"}
    if isinstance(obj, (list, tuple)): return [jsonable(x) for x in obj]
    if isinstance(obj, np.ndarray): return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)): return obj.item()
    return obj
