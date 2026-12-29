import csv, json, math, os, urllib.request
from datetime import datetime
import numpy as np

BANKROLL_NGN = 10000
MIN_EDGE = 0.03
KELLY_FRACTION = 0.25
MAX_SINGLE_STAKE_NGN = 500
MAX_ACCA_STAKE_NGN = 300
DECAY = 0.985

LEAGUES = {
    "E0":  "https://www.football-data.co.uk/mmz4281/2627/E0.csv",
    "SP1": "https://www.football-data.co.uk/mmz4281/2627/SP1.csv",
    "I1":  "https://www.football-data.co.uk/mmz4281/2627/I1.csv",
    "D1":  "https://www.football-data.co.uk/mmz4281/2627/D1.csv",
}

# Set to {} when you only want pure model predictions without placeholder odds.
# Add live SportyBet odds when testing real +EV edge.
FIXTURES = [
    ("E0", "Fulham", "Arsenal", {"2": 1.68, "X2": 1.22, "12": 1.35}),
    ("E0", "Ipswich", "Chelsea", {}),
    ("E0", "Coventry", "Brentford", {}),
    ("E0", "Newcastle", "Nott'm Forest", {}),
    ("E0", "Crystal Palace", "Bournemouth", {}),
    ("E0", "Man United", "Sunderland", {}),
    ("E0", "Aston Villa", "Liverpool", {}),
]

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
        th_w += w; ta_w += w
        th_g += hg * w; ta_g += ag * w
        h_gf[ht] = h_gf.get(ht, 0.0) + hg * w
        h_ga[ht] = h_ga.get(ht, 0.0) + ag * w
        h_w[ht]  = h_w.get(ht, 0.0) + w
        a_gf[at] = a_gf.get(at, 0.0) + ag * w
        a_ga[at] = a_ga.get(at, 0.0) + hg * w
        a_w[at]  = a_w.get(at, 0.0) + w

    ah, aa = th_g / th_w, ta_g / ta_w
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
            if h > a: p1 += p
            elif h == a: px += p
            else: p2 += p
            if h + a > 2: po25 += p
    return {"1": p1, "X": px, "2": p2, "1X": p1+px, "12": p1+p2, "X2": px+p2, "Over 2.5": po25}

def pick_suggestion(probs):
    # Primary lean from 1X2, plus safer Double Chance when draw risk is elevated
    main_mkt = max(("1", "X", "2"), key=lambda k: probs[k])
    dc_mkt = "1X" if probs["1X"] >= probs["X2"] else "X2"
    if probs["X"] >= 0.27:
        safe_mkt = dc_mkt
    else:
        safe_mkt = max(("1X", "12", "X2"), key=lambda k: probs[k])
    return main_mkt, safe_mkt

codes = sorted({x[0] for x in FIXTURES} | {"E0"})
download_csvs(codes)
models = {c: load_league_strengths(c) for c in codes}

predictions = []
value_picks = []
total_matches = 0

for code, m in models.items():
    if m:
        total_matches += m["matches"]
        print(f"[{code}] {m['matches']} matches | avg xG {m['ah']:.2f}-{m['aa']:.2f}")

for code, ht, at, odds_map in FIXTURES:
    m = models.get(code)
    if not m or ht not in m["teams"] or at not in m["teams"]:
        print(f"Skip {code}: {ht} vs {at} (check CSV team name)")
        continue

    hx = m["teams"][ht]["ha"] * m["teams"][at]["ad"] * m["ah"]
    ax = m["teams"][at]["aa"] * m["teams"][ht]["hd"] * m["aa"]
    probs = probs_from_xg(hx, ax)
    main_mkt, safe_mkt = pick_suggestion(probs)
    main_prob = probs[main_mkt]

    predictions.append({
        "match": f"[{code}] {ht} vs {at}",
        "xg": f"{hx:.2f}-{ax:.2f}",
        "lean": main_mkt,
        "lean_prob": round(main_prob, 3),
        "fair_odds": round(1.0 / main_prob, 2) if main_prob > 0 else 99.0,
        "safe_dc": safe_mkt,
        "safe_prob": round(probs[safe_mkt], 3),
        "o25_prob": round(probs["Over 2.5"], 3),
    })

    for mkt, odds in odds_map.items():
        if not odds or odds <= 1.0:
            continue
        p = probs[mkt]
        edge = p - (1.0 / odds)
        if edge >= MIN_EDGE:
            b = odds - 1.0
            kelly = max(0.0, ((b * p) - (1.0 - p)) / b)
            stake = int(min(MAX_SINGLE_STAKE_NGN, round(BANKROLL_NGN * kelly * KELLY_FRACTION)))
            value_picks.append({
                "match": f"[{code}] {ht} vs {at}",
                "market": mkt,
                "odds": odds,
                "fair_odds": round(1.0 / p, 2) if p > 0 else 99.0,
                "model_prob": round(p, 3),
                "edge": round(edge, 3),
                "stake_ngn": stake,
            })

predictions.sort(key=lambda x: x["lean_prob"], reverse=True)
value_picks.sort(key=lambda x: x["edge"], reverse=True)

# Build a 3-leg suggested acca from top distinct matches:
# Prefer verified +EV picks; fall back to highest-probability model suggestions if none exist.
acca_source = []
seen = set()
for p in value_picks:
    key = p["match"]
    if key not in seen:
        seen.add(key)
        acca_source.append({
            "match": p["match"],
            "market": p["market"],
            "odds": p["odds"],
            "model_prob": p["model_prob"],
            "verified_ev": True,
        })
    if len(acca_source) == 3:
        break

if not acca_source:
    for pred in predictions:
        key = pred["match"]
        if key not in seen and pred["lean_prob"] >= 0.45:
            seen.add(key)
            acca_source.append({
                "match": pred["match"],
                "market": pred["lean"],
                "odds": pred["fair_odds"],
                "model_prob": pred["lean_prob"],
                "verified_ev": False,
            })
        if len(acca_source) == 3:
            break

combined_odds = float(np.prod([x["odds"] for x in acca_source])) if acca_source else 0.0
combined_prob = float(np.prod([x["model_prob"] for x in acca_source])) if acca_source else 0.0
acca_verified = all(x["verified_ev"] for x in acca_source) if acca_source else False
acca_stake = min(MAX_ACCA_STAKE_NGN, round(BANKROLL_NGN * 0.02)) if (acca_source and acca_verified) else 0

payload = {
    "generated_at": datetime.now().isoformat(),
    "matches_analyzed": total_matches,
    "bankroll_ngn": BANKROLL_NGN,
    "max_single_stake_ngn": MAX_SINGLE_STAKE_NGN,
    "predictions": predictions,
    "value_picks": value_picks,
    "suggested_acca": {
        "legs": len(acca_source),
        "verified_ev": acca_verified,
        "combined_odds": round(combined_odds, 2),
        "est_win_prob": round(combined_prob, 3),
        "suggested_stake_ngn": acca_stake,
        "selections": acca_source,
    },
}

with open("daily_picks.json", "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2)

print(f"Predictions: {len(predictions)} | Verified +EV picks: {len(value_picks)} -> daily_picks.json")
