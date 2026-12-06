#!/usr/bin/env python3
"""Undervisited Radar: rank eligible games likeliest to pass 100k visits.

Approach: estimate the week kind from established-game drift, score every
eligible game with a small ensemble of linear models over level / growth /
shape / staying-power features (weights fitted offline on the 12 public
practice snapshots), and emit a list whose length matches the week kind.
Stdlib only, deterministic, no network.
"""
import bisect
import json
import math
import os
import statistics
import sys


def clip(x, a, b):
    return a if x < a else b if x > b else x


def slope_of(vals, start=0):
    pts = [(start + i, math.log(x + 5.0)) for i, x in enumerate(vals) if x > 0]
    if len(pts) < 2:
        return 0.0
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    den = sum((x - mx) ** 2 for x, y in pts)
    if not den:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in pts) / den


def platform_drift(games):
    """Median log change (last 4 days vs first 4) among established games."""
    vals = []
    for g in games:
        d = g.get("daily_visits") or []
        if g.get("visits", 0) >= 25000 and len(d) >= 14:
            a = sum(d[:4]) / 4.0
            b = sum(d[-4:]) / 4.0
            if a > 20:
                vals.append(math.log((b + 1.0) / (a + 1.0)))
    return statistics.median(vals) if vals else 0.0


def week_kind(drift):
    if drift < -0.17:
        return "empty"
    if drift < -0.012:
        return "quiet"
    if drift > 0.15:
        return "viral"
    return "normal"


def features(g, drift):
    d = [float(x) for x in (g.get("daily_visits") or [])]
    while len(d) < 14:
        d = [0.0] + d
    d = d[-14:]
    v = float(g.get("visits", 0))
    fav = float(g.get("favorites", 0)) / max(1.0, v)
    sess = float(g.get("avg_session_min", 0))
    age = float(g.get("days_since_release", 1) or 1)
    last3 = sum(d[-3:]) / 3.0
    prev3 = sum(d[-6:-3]) / 3.0
    last7 = sum(d[-7:]) / 7.0
    first7 = sum(d[:7]) / 7.0
    med = statistics.median(d[-7:])
    nonzero = [x for x in d if x > 0]
    medall = statistics.median(nonzero) if nonzero else 0.0
    mx = max(d)
    imax = d.index(mx)
    sl = slope_of(d)
    rsl = slope_of(d[-7:], 7)
    esl = slope_of(d[:7], 0)
    sl4 = slope_of(d[-4:], 10)
    nz = sum(1 for x in d if x > 0)
    srt = sorted(d[-7:])
    trim = sum(srt[1:-1]) / 5.0
    stay = (0.5 * clip(math.log(fav + 0.002) + 3.2, -1.5, 1.5)
            + 0.5 * clip(math.log(sess + 1.0) - 2.5, -1.5, 1.5))
    projs = []
    for tau in (5.0, 10.0, 20.0):
        gg = clip(0.6 * rsl + 0.4 * sl, -0.08, 0.30)
        tot = 0.0
        cum = 0.0
        for t in range(1, 31):
            cum += gg * math.exp(-(t - 1) / tau)
            tot += max(last3, 1.0) * math.exp(clip(cum, -2.0, 4.0))
        projs.append(math.log((v + tot) / 100000.0))
    spike = math.log((mx + 5.0) / (medall + 5.0))
    prior = d[-10:-3] if len(d) >= 10 else d[:-3]
    recent_spike = math.log((max(d[-3:]) + 5.0)
                             / (statistics.median(prior or [0.0]) + 5.0))
    log_last3 = math.log(last3 + 5.0)
    logfav = math.log(fav + 0.002)
    logsess = math.log(sess + 1.0)
    slope = clip(sl, -0.3, 0.4)
    rslope = clip(rsl, -0.3, 0.4)
    young7 = 1.0 if age <= 7 else 0.0
    fade = clip(math.log((last3 + 5.0) / (max(d[:7]) + 5.0)), -2.0, 2.0) \
        if age <= 14 else 0.0
    if age > 11:
        prior_med = statistics.median(d[:11])
    else:
        early = [x for x in d[:11] if x > 0]
        prior_med = statistics.median(early) if early else 0.0
    cap = max(50.0, 3.0 * medall)
    robust = [min(x, cap) if x > 0 else 0.0 for x in d]
    robust_slope = clip(slope_of(robust), -0.3, 0.4)
    robust_rslope = clip(slope_of(robust[-7:], 7), -0.3, 0.4)
    age1 = 1.0 if age <= 1 else 0.0
    midage = 1.0 if 15 <= age <= 45 else 0.0
    age45 = 1.0 if age > 45 else 0.0
    drift_pos = max(drift, 0.0)
    drift_neg = min(drift, 0.0)
    f = {}
    f["log_last3"] = log_last3
    f["log_last"] = math.log(d[-1] + 5.0)
    f["log_trim"] = math.log(trim + 5.0)
    f["log_v"] = math.log(v + 10.0)
    f["need_ratio"] = math.log(max(1.0, 100000.0 - v) / 30.0 / (last3 + 5.0))
    f["slope"] = slope
    f["rslope"] = rslope
    f["eslope"] = clip(esl, -0.3, 0.4)
    f["slope4"] = clip(sl4, -0.4, 0.5)
    f["accel"] = clip(rsl - esl, -0.4, 0.4)
    f["growth3"] = clip(math.log((last3 + 5.0) / (prev3 + 5.0)), -1.5, 1.5)
    f["growth7"] = clip(math.log((last7 + 5.0) / (first7 + 5.0)), -2.0, 2.0) \
        if age >= 10 else 0.0
    f["fav"] = clip(fav, 0.0, 0.2)
    f["logfav"] = logfav
    f["sess"] = clip(sess, 0.0, 40.0)
    f["logsess"] = logsess
    f["stay"] = stay
    f["logage"] = math.log(age)
    f["young3"] = 1.0 if age <= 3 else 0.0
    f["young7"] = young7
    f["old60"] = 1.0 if age > 60 else 0.0
    f["nz"] = nz / 14.0
    f["last_over_max"] = d[-1] / max(1.0, mx)
    f["last3_over_max"] = last3 / max(1.0, mx)
    f["peak_age"] = (13 - imax) / 13.0
    f["spike"] = clip(spike, 0.0, 4.0)
    f["recent_spike"] = clip(recent_spike, 0.0, 4.0)
    f["jump_last"] = clip(math.log((d[-1] + 5.0) / (prev3 + 5.0)), -1.5, 2.5)
    f["sum14_ratio"] = sum(d) / max(1.0, v)
    f["cv"] = clip(statistics.pstdev(d[-7:]) / (last7 + 5.0), 0.0, 3.0)
    f["mono"] = sum(1 for i in range(8, 14) if d[i] >= d[i - 1]) / 6.0
    f["proj5"], f["proj10"], f["proj20"] = projs
    f["drift"] = drift
    f["slope_stay"] = slope * stay
    f["rslope_stay"] = rslope * stay
    f["young_level"] = young7 * log_last3
    f["young_fav"] = young7 * logfav
    f["young_sess"] = young7 * logsess
    f["young_slope"] = young7 * rslope
    f["drift_slope"] = drift * slope
    f["drift_level"] = drift * log_last3
    f["level_slope"] = log_last3 * slope
    f["fav_sess"] = logfav * logsess
    f["fade"] = fade
    f["log_med7"] = math.log(med + 5.0)
    f["log_min3"] = math.log(min(d[-3:]) + 5.0)
    f["log_prior_med"] = math.log(prior_med + 5.0)
    f["spike_share"] = mx / max(1.0, sum(d))
    f["last3_over_prior"] = clip(math.log((last3 + 5.0) / (prior_med + 5.0)),
                                  -1.0, 4.0)
    f["robust_slope"] = robust_slope
    f["robust_rslope"] = robust_rslope
    f["log_robust_last3"] = math.log(sum(robust[-3:]) / 3.0 + 5.0)
    f["young_high"] = young7 * max(0.0, log_last3 - 7.0)
    f["young_level_sq"] = young7 * (log_last3 - 6.0) ** 2
    f["age1"] = age1
    f["age23"] = 1.0 if 2 <= age <= 3 else 0.0
    f["age1_level"] = age1 * log_last3
    f["age1_stay"] = age1 * stay
    f["midage"] = midage
    f["age45"] = age45
    f["drift_pos"] = drift_pos
    f["drift_neg"] = drift_neg
    f["drift_young"] = drift * young7
    f["drift_stay"] = drift * stay
    f["drift_proj"] = drift * projs[1]
    f["drift_age1"] = drift * age1
    f["stay_sq"] = stay * stay
    f["slope_sq"] = slope ** 2
    f["rslope_sq"] = rslope ** 2
    f["level_sq"] = (log_last3 - 6.0) ** 2
    f["slope_hi"] = max(0.0, slope - 0.08)
    f["slope_neg"] = min(0.0, slope)
    f["rslope_neg"] = min(0.0, rslope)
    f["young_fade"] = young7 * fade
    f["young_stay"] = young7 * stay
    f["mid_slope"] = midage * slope
    f["old_level"] = age45 * log_last3
    f["v_high"] = max(0.0, f["log_v"] - 9.5)
    f["stay_level"] = stay * log_last3
    f["stay_proj"] = stay * projs[1]
    return f


FEATURE_ORDER = [
    "log_last3", "log_last", "log_trim", "log_v", "need_ratio", "slope",
    "rslope", "eslope", "slope4", "accel", "growth3", "growth7", "fav",
    "logfav", "sess", "logsess", "stay", "logage", "young3", "young7",
    "old60", "nz", "last_over_max", "last3_over_max", "peak_age", "spike",
    "recent_spike", "jump_last", "sum14_ratio", "cv", "mono", "proj5",
    "proj10", "proj20", "drift", "slope_stay", "rslope_stay", "young_level",
    "young_fav", "young_sess", "young_slope", "drift_slope", "drift_level",
    "level_slope", "fav_sess", "fade", "log_med7", "log_min3",
    "log_prior_med", "spike_share", "last3_over_prior", "robust_slope",
    "robust_rslope", "log_robust_last3", "young_high", "young_level_sq",
    "age1", "age23", "age1_level", "age1_stay", "midage", "age45",
    "drift_pos", "drift_neg", "drift_young", "drift_stay", "drift_proj",
    "drift_age1", "stay_sq", "slope_sq", "rslope_sq", "level_sq",
    "slope_hi", "slope_neg", "rslope_neg", "young_fade", "young_stay",
    "mid_slope", "old_level", "v_high", "stay_level", "stay_proj",
    "pct_log_last3", "pct_slope", "pct_rslope", "pct_logfav", "pct_logsess",
    "pct_growth3", "pct_proj10", "pct_stay",
]
PCT_KEYS = ["log_last3", "slope", "rslope", "logfav", "logsess", "growth3",
            "proj10", "stay"]

# Linear ensemble fitted on the public practice snapshots:
# REG predicts log final visits, SQRT predicts sqrt final visits,
# LOGIT predicts breakout log-odds. Weights are raw-feature coefficients.
REG_B = 7.547801
REG = [-0.101178, 0.059097, -0.056817, 0.228746, 0.095078, -2.35892,
       -0.238612, 0.493052, -0.469177, -0.465199, 0.15413, 0.07398,
       -1.00813, -0.079684, -0.00544, -0.109726, -0.092749, 0.02184,
       0.299901, 0.035063, -0.131287, 0.095456, 0.192568, -0.155045,
       -0.01942, -0.066224, -0.047866, 0.067813, 0.149064, -0.127957,
       0.296768, 0.257537, 0.217293, 0.199424, -0.089276, 1.822449,
       -0.117025, -0.004978, 0.000437, 0.031686, -1.012672, 4.601414,
       0.031318, -0.041311, 0.007565, -0.002069, 0.023014, 0.033536,
       -0.01898, 0.265034, -0.12363, 5.809328, -1.833613, 0.245676,
       -0.805961, 0.017776, 1.230568, -0.039134, -0.049936, 0.701145,
       0.078054, 0.087995, -0.11596, -0.155021, 0.590063, 0.266372,
       -0.012461, 2.060349, 0.011884, 2.288278, -7.631325, -0.028777,
       1.117284, 0.401489, -0.532403, -0.04067, 0.351922, 0.421612,
       0.012427, 0.0888, 0.053056, -0.055936, -0.119417, -0.21147,
       -0.023457, -0.033046, 0.227829, 0.283232, -0.175844, 0.027914]
SQRT_B = -1.462782
SQRT = [-0.108614, 0.0658, -0.054022, 0.056722, 0.062763, -6.508949,
        0.45214, 0.5181, -0.318632, -0.240253, 0.217777, 0.102906,
        -0.926785, -0.083389, -0.008365, -0.083421, -0.077672, -0.025485,
        0.154435, 0.125703, -0.065045, 0.203548, 0.155861, -0.213351,
        0.014982, -0.019912, -0.067618, 0.029643, -0.047136, 0.141991,
        0.217764, -0.010136, 0.035514, 0.145338, -0.075666, 1.215872,
        -0.101554, -0.031017, -0.028677, 0.042982, -1.180259, 5.20862,
        0.069569, 0.765466, -0.001746, 0.001203, 0.010496, 0.039659,
        0.001864, -0.542014, -0.135891, 4.780471, -1.830463, 0.384094,
        -0.435023, -0.030591, 0.253107, 0.115147, 0.162711, 0.73228,
        0.042314, 0.060391, -0.092431, -0.145791, 0.704847, 0.436759,
        0.005818, 2.396709, 0.035608, 1.47395, -5.612382, 0.054831,
        2.525613, -0.034592, -0.680382, -0.031058, 0.142769, 0.576195,
        0.019008, 0.325225, 0.058743, -0.01617, 0.09709, -0.076783,
        0.058182, 0.055108, 0.134422, 0.072107, 0.376651, 0.170335]
LOGIT_B = -7.321766
LOGIT = [0.050135, 0.061583, 0.033492, 0.043958, -0.048167, 0.495848,
         -0.082393, 1.945215, -0.147242, -0.716367, 0.060379, 0.036114,
         1.324914, 0.103178, 0.002987, 0.068809, 0.101657, -0.017711,
         0.066842, 0.003816, -0.147663, -0.032455, 0.397194, 0.372866,
         -0.069945, -0.123133, -0.010132, 0.026347, 0.031582, -0.059716,
         0.504036, 0.052125, 0.043807, 0.038517, 0.382337, 1.1063,
         -0.08912, 0.006722, 0.004088, 0.013549, -0.30519, 6.881602,
         0.106627, 0.166634, 0.005714, 0.021671, 0.048874, 0.058091,
         0.031292, -0.126008, 0.016464, 1.100902, 0.155753, 0.087415,
         -0.868777, -0.075991, 0.609304, -0.111399, 0.171521, 1.162133,
         0.105566, -0.055406, 0.436403, 0.774265, 1.097432, 1.019645,
         -0.007827, 4.716992, -0.086056, 3.54635, -2.580667, -0.006213,
         2.047111, 0.183399, 0.395436, 0.002031, 0.19505, 3.139621,
         -0.023217, -0.063527, 0.030712, -0.004103, 0.297743, 0.036055,
         0.019289, 0.222392, 0.171472, 0.135349, 0.20207, 0.207284]
MODELS = [(REG_B, REG, 0.6), (SQRT_B, SQRT, 0.2), (LOGIT_B, LOGIT, 0.2)]
# Prior over the number of breakouts, by week kind (rules give the ranges).
BREAKOUT_PRIOR = {
    "quiet": [(2, 0.40), (3, 0.35), (4, 0.25)],
    "normal": [(t, 0.20) for t in range(4, 9)],
}
LENGTH_RANGE = {"quiet": range(2, 5), "normal": range(4, 9)}


def expected_utility_length(probs, kind):
    """Pick list length maximising expected passes at bars 0.2 / 0.4 / 0.6.

    probs are breakout probabilities in ranked order; pick correctness is
    treated as independent and the breakout count follows the kind prior.
    Extra picks help reach a bar but enlarge the score denominator once the
    list outgrows the breakout count, so the optimum is interior.
    """
    best_len, best_eu = None, -1.0
    for length in LENGTH_RANGE[kind]:
        if length > len(probs):
            break
        dist = {0.0: 1.0}
        for i in range(length):
            gain = 1.0 / math.log2(i + 2)
            nxt = {}
            for total, pr in dist.items():
                nxt[total] = nxt.get(total, 0.0) + pr * (1.0 - probs[i])
                key = round(total + gain, 10)
                nxt[key] = nxt.get(key, 0.0) + pr * probs[i]
            dist = nxt
        eu = 0.0
        for count, p_count in BREAKOUT_PRIOR[kind]:
            denom = sum(1.0 / math.log2(i + 2)
                        for i in range(max(length, min(count, 10))))
            for total, pr in dist.items():
                score = total / denom
                eu += p_count * pr * ((score >= 0.2) + (score >= 0.4)
                                       + (score >= 0.6))
        if eu > best_eu + 1e-12:
            best_len, best_eu = length, eu
    return best_len if best_len is not None else min(3, len(probs))


def rank_snapshot(games):
    drift = platform_drift(games)
    kind = week_kind(drift)
    eligible = [g for g in games if g.get("visits", 0) < 25000]
    if not eligible or kind == "empty":
        return []
    rows = []
    for g in eligible:
        rows.append((str(g["id"]), features(g, drift)))
    for key in PCT_KEYS:
        vals = sorted(f[key] for _, f in rows)
        denom = max(1, len(vals) - 1)
        for _, f in rows:
            f["pct_" + key] = bisect.bisect_left(vals, f[key]) / denom
    vectors = [[f[k] for k in FEATURE_ORDER] for _, f in rows]
    blended = [0.0] * len(rows)
    logit_scores = [0.0] * len(rows)
    for intercept, weights, blend_w in MODELS:
        scores = [intercept + sum(w * x for w, x in zip(weights, vec))
                  for vec in vectors]
        if weights is LOGIT:
            logit_scores = scores
        order = sorted(range(len(rows)), key=lambda i: (-scores[i], rows[i][0]))
        denom = max(1, len(rows) - 1)
        for rank, idx in enumerate(order):
            blended[idx] += blend_w * (1.0 - rank / denom)
    order = sorted(range(len(rows)), key=lambda i: (-blended[i], rows[i][0]))
    ranked = [rows[i][0] for i in order]
    if kind == "viral":
        return ranked[:10]
    probs = [1.0 / (1.0 + math.exp(-clip(logit_scores[i], -30.0, 30.0)))
             for i in order]
    return ranked[:expected_utility_length(probs, kind)]


def main(argv):
    in_dir = argv[1] if len(argv) > 1 else os.environ.get("RADAR_IN", "/input")
    out_dir = argv[2] if len(argv) > 2 else os.environ.get("RADAR_OUT", "/output")
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8-sig") as fh:
            snapshot = json.load(fh)
        ranked = rank_snapshot(snapshot.get("games") or [])
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
