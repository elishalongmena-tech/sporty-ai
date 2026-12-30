import argparse
import csv
import json
import math
import os
import urllib.request
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np

WAT = ZoneInfo("Africa/Lagos")

# None = include ALL dates in FIXTURES (never locked to today only)
# Optional CLI override: python scan_league.py --date 2027-01-02
DATE_FILTER = None

BANKROLL_NGN = 10000
MIN_EDGE = 0.03
KELLY_FRACTION = 0.25
MAX_SINGLE_STAKE_NGN = 500
MAX_ACCA_STAKE_NGN = 300
DECAY = 0.985
ALLOWED_MARKETS = {"1X", "X2", "12", "1", "2", "Over 2.5"}

LEAGUES = {
    "E0": "https://www.football-data.co.uk/mmz4281/2627/E0.csv",
    "SP1": "https://www.football-data.co.uk/mmz4281/2627/SP1.csv",
    "I1": "https://www.football-data.co.uk/mmz4281/2627/I1.csv",
    "D1": "https://www.football-data.co.uk/mmz4281/2627/D1.csv",
}

# Tuple format: (league_code, home_team, away_team, real_odds_map, kickoff_wat_iso)
FIXTURES = [
    ("E0", "Fulham", "Arsenal", {}, "2026-12-30T20:30:00+01:00"),
    ("E0", "Crystal Palace", "Bournemouth", {}, "2026-12-30T20:30:00+01:00"),
    ("E0", "Coventry", "Brentford", {}, "2026-12-30T20:30:00+01:00"),
    ("E0", "Man United", "Sunderland", {}, "2026-12-30T20:30:00+01:00"),
    ("E0", "Newcastle", "Nott'm Forest", {}, "2026-12-30T20:30:00+01:00"),
    ("E0", "Aston Villa", "Liverpool", {}, "2026-12-30T21:15:00+01:00"),
    ("E0", "Ipswich", "Chelsea", {}, "2026-12-30T21:15:00+01:00"),
    ("E0", "Leeds", "Everton", {}, "2027-01-01T21:00:00+01:00"),
    ("E0", "Brighton", "Man United", {}, "2027-01-02T13:30:00+01:00"),
    ("E0", "Sunderland", "Hull", {}, "2027-01-02T16:00:00+01:00"),
    ("E0", "Arsenal", "Ipswich", {}, "2027-01-02T16:00:00+01:00"),
    ("E0", "Liverpool", "Coventry", {}, "2027-01-02T16:00:00+01:00"),
    ("E0", "Brentford", "Crystal Palace", {}, "2027-01-02T16:00:00+01:00"),
    ("E0", "Nott'm Forest", "Fulham", {}, "2027-01-02T16:00:00+01:00"),
    ("E0", "Bournemouth", "Aston Villa", {}, "2027-01-02T18:30:00+01:00"),
    ("E0", "Chelsea", "Newcastle", {}, "2027-01-03T15:00:00+01:00"),
    ("E0", "Man City", "Tottenham", {}, "2027-01-03T17:30:00+01:00"),
]


def parse_args():
    parser = argparse.ArgumentParser(description="Scan league fixtures with optional WAT date filter.")
    parser.add_argument(
        "--date",
        default=None,
        help="Optional WAT date filter: ALL, TODAY, or YYYY-MM-DD (defaults to DATE_FILTER).",
    )
    return parser.parse_args()


def load_odds_override(path="odds_override.json"):
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"Skip {path}: {e}")
        return {}


def to_wat_iso(raw):
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=WAT)
        return dt.astimezone(WAT).isoformat()
    except ValueError:
        return str(raw)


def wat_date_key(kickoff_iso):
    if not kickoff_iso:
        return "TBD"
    try:
        dt = datetime.fromisoformat(str(kickoff_iso).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=WAT)
        return dt.astimezone(WAT).strftime("%Y-%m-%d")
    except ValueError:
        return str(kickoff_iso)[:10] or "TBD"


def resolve_target_date(cli_date, today_str):
    raw = cli_date if cli_date is not None else DATE_FILTER
    if not raw:
        return None
    norm = str(raw).strip().upper()
    if norm in {"ALL", "NONE"}:
        return None
    if norm == "TODAY":
        return today_str
    return str(raw).strip()


def download_csvs(codes):
    os.makedirs("data", exist_ok=True)
    for code in codes:
        url = LEAGUES.get(code)
        if not url:
            continue
        out = f"data/{code}_2627.csv"
        try:
            urllib.request.urlretrieve(url, out)
            print(f"Updated {out}")
        except Exception as e:
            print(f"Skip download {code}: {e}")


def load_league_strengths(code):
    path = f"data/{code}_2627.csv"
    if not os.path.exists(path) and code == "E0" and os.path.exists("E0_2627.csv"):
        path = "E0_2627.csv"
    if not os.path.exists(path):
        return None

    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r.get("FTHG") and r.get("FTAG"):
                rows.append(r)

    if not rows:
        return None

    n = len(rows)
    h_gf, h_ga, h_w = {}, {}, {}
    a_gf, a_ga, a_w = {}, {}, {}
    th_w = ta_w = th_g = ta_g = 0.0

    for idx, r in enumerate(rows):
        w = DECAY ** (n - 1 - idx)
        ht, at = r["HomeTeam"].strip(), r["AwayTeam"].strip()
        hg, ag = int(r["FTHG"]), int(r["FTAG"])
        th_w += w
        ta_w += w
        th_g += hg * w
        ta_g += ag * w
        h_gf[ht] = h_gf.get(ht, 0.0) + hg * w
        h_ga[ht] = h_ga.get(ht, 0.0) + ag * w
        h_w[ht] = h_w.get(ht, 0.0) + w
        a_gf[at] = a_gf.get(at, 0.0) + ag * w
        a_ga[at] = a_ga.get(at, 0.0) + hg * w
        a_w[at] = a_w.get(at, 0.0) + w

    ah = th_g / th_w
    aa = ta_g / ta_w
    teams = sorted(set(h_w) | set(a_w))
    strengths = {}
    for t in teams:
        strengths[t] = {
            "ha": ((h_gf.get(t, 0.0) + ah) / (h_w.get(t, 0.0) + 1.0)) / ah,
            "hd": ((h_ga.get(t, 0.0) + aa) / (h_w.get(t, 0.0) + 1.0)) / aa,
            "aa": ((a_gf.get(t, 0.0) + aa) / (a_w.get(t, 0.0) + 1.0)) / aa,
            "ad": ((a_ga.get(t, 0.0) + ah) / (a_w.get(t, 0.0) + 1.0)) / ah,
        }
    return {"ah": ah, "aa": aa, "matches": n, "teams": strengths}


def probs_from_xg(hx, ax, max_goals=6):
    p1 = px = p2 = po25 = 0.0
    pmf = lambda k, lam: (lam ** k) * math.exp(-lam) / math.factorial(k)
    for h in range(max_goals + 1):
        for a in range(max_goals + 1):
            p = pmf(h, hx) * pmf(a, ax)
            if h > a:
                p1 += p
            elif h == a:
                px += p
            else:
                p2 += p
            if h + a > 2:
                po25 += p
    return {
        "1": p1,
        "X": px,
        "2": p2,
        "1X": p1 + px,
        "12": p1 + p2,
        "X2": px + p2,
        "Over 2.5": po25,
    }


def pick_suggestion(probs):
    main_mkt = max(("1", "X", "2"), key=lambda k: probs[k])
    dc_mkt = max(("1X", "12", "X2"), key=lambda k: probs[k])
    best_mkt = dc_mkt if (probs["X"] >= 0.27 or probs[dc_mkt] >= probs[main_mkt] + 0.12) else main_mkt
    return main_mkt, dc_mkt, best_mkt


def fair_odds_from_prob(p):
    if not p or p <= 0.01:
        return 1.1
    return round(max(1.05, (1.0 / p) * 0.94), 2)


def main():
    args = parse_args()
    now_wat = datetime.now(WAT)
    today_str = now_wat.strftime("%Y-%m-%d")
    target_date = resolve_target_date(args.date, today_str)

    overrides = load_odds_override()
    normalized_fixtures = []
    dates_available = set()

    for item in FIXTURES:
        code, ht, at = item[0], item[1], item[2]
        odds_map = item[3] if len(item) > 3 and isinstance(item[3], dict) else {}
        kickoff = item[4] if len(item) > 4 else None
        match_label = f"[{code}] {ht} vs {at}"
        ov = overrides.get(match_label, {})
        if isinstance(ov.get("odds"), dict) and ov["odds"]:
            odds_map = ov["odds"]
        kickoff = to_wat_iso(ov.get("kickoff") or kickoff)
        d_key = wat_date_key(kickoff)
        dates_available.add(d_key)

        if target_date and d_key != target_date:
            continue
        normalized_fixtures.append((code, ht, at, odds_map, kickoff, match_label, d_key))

    codes = sorted({x[0] for x in normalized_fixtures} | {"E0"})
    download_csvs(codes)
    models = {c: load_league_strengths(c) for c in codes}

    predictions = []
    value_picks = []
    total_matches = 0
    default_team = {"ha": 1.0, "hd": 1.0, "aa": 1.0, "ad": 1.0}

    for code, ht, at, odds_map, kickoff, match_label, d_key in normalized_fixtures:
        m = models.get(code) or {"ah": 1.35, "aa": 1.15, "teams": {}}
        h_stats = m["teams"].get(ht)
        a_stats = m["teams"].get(at)
        if h_stats is None or a_stats is None:
            print(f"Fallback strength for {code} {ht} vs {at} (missing in CSV)")
            h_stats = h_stats or default_team
            a_stats = a_stats or default_team

        total_matches += 1
        hx = h_stats["ha"] * a_stats["ad"] * m["ah"]
        ax = a_stats["aa"] * h_stats["hd"] * m["aa"]
        probs = probs_from_xg(hx, ax)
        main_mkt, dc_mkt, best_mkt = pick_suggestion(probs)
        best_prob = probs[best_mkt]
        assumed_odds = fair_odds_from_prob(best_prob)

        predictions.append({
            "match": match_label,
            "date_wat": d_key,
            "kickoff": kickoff,
            "xg": f"{hx:.2f}-{ax:.2f}",
            "lean": main_mkt,
            "lean_prob": round(probs[main_mkt], 3),
            "safe_dc": dc_mkt,
            "safe_prob": round(probs[dc_mkt], 3),
            "recommended_market": best_mkt,
            "recommended_prob": round(best_prob, 3),
            "fair_odds": assumed_odds,
            "o25_prob": round(probs["Over 2.5"], 3),
        })

        for mkt, odds in odds_map.items():
            mkt_norm = "Over 2.5" if str(mkt).lower() in {"o2.5", "over 2.5"} else str(mkt).upper()
            if mkt_norm not in ALLOWED_MARKETS:
                continue
            try:
                odds_val = float(odds)
            except (TypeError, ValueError):
                continue
            if odds_val <= 1.0:
                continue

            p = probs[mkt_norm]
            edge = p - (1.0 / odds_val)
            if edge >= MIN_EDGE:
                b = odds_val - 1.0
                kelly = max(0.0, ((b * p) - (1.0 - p)) / b)
                stake = int(min(MAX_SINGLE_STAKE_NGN, round(BANKROLL_NGN * kelly * KELLY_FRACTION)))
                value_picks.append({
                    "match": match_label,
                    "date_wat": d_key,
                    "kickoff": kickoff,
                    "market": mkt_norm,
                    "odds": odds_val,
                    "assumed_odds": False,
                    "model_prob": round(p, 3),
                    "edge": round(edge, 3),
                    "stake_ngn": stake,
                })

    predictions.sort(key=lambda x: (x["kickoff"] or "", -x["recommended_prob"]))
    value_picks.sort(key=lambda x: x["edge"], reverse=True)

    acca_source = []
    seen = set()
    for p in value_picks:
        key = p["match"]
        if key not in seen:
            seen.add(key)
            acca_source.append({
                "match": p["match"],
                "kickoff": p.get("kickoff"),
                "market": p["market"],
                "odds": p["odds"],
                "assumed_odds": False,
                "model_prob": p["model_prob"],
                "verified_ev": True,
            })
        if len(acca_source) == 3:
            break

    if not acca_source:
        for pred in sorted(predictions, key=lambda x: x["recommended_prob"], reverse=True):
            key = pred["match"]
            if key not in seen and pred["recommended_prob"] >= 0.45:
                seen.add(key)
                acca_source.append({
                    "match": key,
                    "kickoff": pred.get("kickoff"),
                    "market": pred["recommended_market"],
                    "odds": pred["fair_odds"],
                    "assumed_odds": True,
                    "model_prob": pred["recommended_prob"],
                    "verified_ev": False,
                })
            if len(acca_source) == 3:
                break

    combined_odds = float(np.prod([float(x["odds"]) for x in acca_source])) if acca_source else 0.0
    combined_prob = float(np.prod([float(x["model_prob"]) for x in acca_source])) if acca_source else 0.0
    acca_verified = bool(acca_source) and all(x["verified_ev"] for x in acca_source)
    acca_stake = min(MAX_ACCA_STAKE_NGN, round(BANKROLL_NGN * 0.02)) if acca_source else 0
    potential_win_ngn = round(acca_stake * combined_odds) if combined_odds > 0 else 0

    payload = {
        "generated_at": now_wat.isoformat(),
        "date_filter": target_date or "ALL",
        "dates_available": sorted(dates_available),
        "matches_analyzed": total_matches,
        "bankroll_ngn": BANKROLL_NGN,
        "max_single_stake_ngn": MAX_SINGLE_STAKE_NGN,
        "predictions": predictions,
        "value_picks": value_picks,
        "suggested_acca": {
            "legs": len(acca_source),
            "verified_ev": acca_verified,
            "combined_odds": round(combined_odds, 2) if acca_source else 0.0,
            "est_win_prob": round(combined_prob, 3),
            "suggested_stake_ngn": acca_stake,
            "potential_win_ngn": potential_win_ngn,
            "selections": acca_source,
        },
    }

    with open("daily_picks.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Filter: {target_date or 'ALL'} | Predictions: {len(predictions)} | Verified +EV picks: {len(value_picks)}")


if __name__ == "__main__":
    main()
    
