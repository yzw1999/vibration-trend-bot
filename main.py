"""Vibration trend classification and onset estimation (stdlib only).

Method (log-space, robust):
 1. Split floor (inactive) readings from active ones via a bimodality test
    on log values: if the median is >3x the 10th percentile, a low floor
    cluster exists; the split is the geometric mean of the floor median
    and the active median.
 2. Drop isolated glitches: a reading whose log value deviates >1.0 from
    the median of its neighbouring active readings (both sides) is a glitch.
 3. Insufficient-data rules A/B/C from the brief.
 4. Changepoint search on the active log series: best two-flat (step) split
    and best flat-then-linear (rise) split by SSE, with prefix sums (O(n)).
 5. Label from post-onset behaviour: return-to-baseline -> spike_recovery,
    strong positive post slope / late > early -> sustained_rise,
    otherwise step_stable; no significant change -> no_change.
Onset is the midpoint of the two active readings bracketing the split.
"""
import json
import math
import os


def median(xs):
    s = sorted(xs)
    n = len(s)
    if not n:
        return 0.0
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


def mad(xs):
    if not xs:
        return 0.0
    mid = median(xs)
    return median([abs(x - mid) for x in xs])


def short_tail_departure(all_t, all_y, at, ay):
    """Brief rule C: 2-5 elevated readings at the very end, close to the last
    pre-departure reading.  Returns the tail length, or None."""
    m = len(ay)
    if m < 12:
        return None
    scale = max(mad(ay), 0.08)
    for k in (2, 3, 4, 5):
        if m - k < 6:
            continue
        tail = ay[-k:]
        base = ay[:-k]
        bmed, tmed = median(base), median(tail)
        rise = tmed - bmed
        if rise < max(0.35, 2.5 * scale):
            continue
        if min(tail) - bmed < max(0.25, 1.5 * scale):
            continue
        # A return to an earlier high regime is not a new departure.
        upper = sorted(base)[-max(1, len(base) // 10)]
        if tmed <= upper + 0.15 * rise:
            continue
        # Time test uses the full active timestamps, glitches included.
        thr = bmed + 0.4 * rise
        first = None
        for i, (t, y) in enumerate(zip(all_t, all_y)):
            if y > thr and t >= at[-k]:
                first = i
                break
        if first is None or first == 0:
            continue
        if all_t[-1] - 0.5 * (all_t[first - 1] + all_t[first]) >= 7.0:
            continue
        return k
    return None


def classify(ts, vs):
    n = len(ts)
    if n < 4:
        return "insufficient_data", None
    logs = [math.log(max(v, 1e-12)) for v in vs]
    # ---- 1. floor / active split ----
    med = median(logs)
    p10 = sorted(logs)[max(0, n // 10)]
    active_idx = list(range(n))
    if med - p10 > math.log(3.0):
        floor_med = median([x for x in logs if x <= p10 + 0.35])
        hi_med = median([x for x in logs if x >= med])
        floor_thr = 0.5 * (floor_med + hi_med)
        active_idx = [i for i in range(n) if logs[i] > floor_thr]
    all_act_t = [ts[i] for i in active_idx]
    all_act_y = [logs[i] for i in active_idx]
    # ---- 2. glitch removal (isolated, both neighbours disagree) ----
    act_logs = all_act_y
    keep = []
    for j, i in enumerate(active_idx):
        neigh = []
        for k in (j - 2, j - 1, j + 1, j + 2):
            if 0 <= k < len(active_idx):
                neigh.append(act_logs[k])
        if len(neigh) >= 2:
            m = median(neigh)
            if abs(logs[i] - m) > 1.0:
                continue
        keep.append(i)
    at = [ts[i] for i in keep]
    ay = [logs[i] for i in keep]
    # ---- 3. insufficient-data rules A and B ----
    # Glitches during active periods count towards the active reading count.
    if len(active_idx) < 15:
        return "insufficient_data", None
    if all_act_t and all_act_t[-1] - all_act_t[0] < 14.0:
        return "insufficient_data", None
    m = len(at)
    if m < 15:
        return "insufficient_data", None
    # ---- 4. prefix sums for changepoint search ----
    ys = []
    for j in range(m):
        w = ay[max(0, j - 1):min(m, j + 2)]
        ys.append(median(w))
    S = [0.0] * (m + 1)
    S2 = [0.0] * (m + 1)
    ST = [0.0] * (m + 1)
    ST2 = [0.0] * (m + 1)
    SYT = [0.0] * (m + 1)
    for j in range(m):
        S[j + 1] = S[j] + ys[j]
        S2[j + 1] = S2[j] + ys[j] * ys[j]
        ST[j + 1] = ST[j] + at[j]
        ST2[j + 1] = ST2[j] + at[j] * at[j]
        SYT[j + 1] = SYT[j] + ys[j] * at[j]

    def sse_flat(a, b):
        cnt = b - a
        if cnt <= 0:
            return 0.0
        s = S[b] - S[a]
        s2 = S2[b] - S2[a]
        return max(0.0, s2 - s * s / cnt)

    def sse_lin(a, b):
        cnt = b - a
        if cnt < 3:
            return sse_flat(a, b)
        st = ST[b] - ST[a]
        st2 = ST2[b] - ST2[a]
        sy = S[b] - S[a]
        syt = SYT[b] - SYT[a]
        s2 = S2[b] - S2[a]
        den = cnt * st2 - st * st
        if den <= 1e-12:
            return sse_flat(a, b)
        slope = (cnt * syt - st * sy) / den
        return max(0.0, s2 - sy * sy / cnt - slope * slope * den / cnt)

    best = None  # (sse_step, k, pre_mean, post_mean)
    best_rise = None  # (sse_rise, k, slope)
    for k in range(6, m - 6):
        if at[k - 1] - at[0] < 10.0 or at[-1] - at[k] < 14.0:
            continue
        s_step = sse_flat(0, k) + sse_flat(k, m)
        if best is None or s_step < best[0]:
            best = (s_step, k, S[k] / k, (S[m] - S[k]) / (m - k))
        s_rise = sse_flat(0, k) + sse_lin(k, m)
        if s_rise is not None and (best_rise is None or s_rise < best_rise[0]):
            cnt = m - k
            st = ST[m] - ST[k]
            st2 = ST2[m] - ST2[k]
            sy = S[m] - S[k]
            syt = SYT[m] - SYT[k]
            den = cnt * st2 - st * st
            slope = (cnt * syt - st * sy) / den if den > 1e-12 else 0.0
            best_rise = (s_rise, k, slope)

    # Rule C: only when no earlier change has been confirmed.  A step split
    # always precedes a tail of at most five readings (post side >= 6).
    tail_len = short_tail_departure(all_act_t, all_act_y, at, ay)
    if tail_len is not None:
        if best is None or best[3] - best[2] < 0.15:
            return "insufficient_data", None
    if best is None:
        return "no_change", None
    s_step, k, pre_mean, post_mean = best
    # ---- 5. label decision ----
    onset = 0.5 * (at[k - 1] + at[k])

    def seg_mean(t0, t1):
        vals = [ys[j] for j in range(k, m) if t0 <= at[j] < t1]
        return median(vals) if vals else None

    early_post = seg_mean(onset, onset + 14.0)
    late_post = seg_mean(at[-1] - 14.0, at[-1] + 1e-9)
    mid_post = seg_mean(onset + 14.0, onset + 28.0)
    third = max(2, m // 3)
    if early_post is None:
        early_post = median(ys[k:k + third])
    if mid_post is None:
        mid_post = median(ys[k:])
    if late_post is None:
        late_post = median(ys[-third:])
    peak_post = max(early_post, mid_post)

    # spike: peak well above baseline, late back most of the way
    if (peak_post - pre_mean > 0.30
            and late_post - pre_mean < 0.5 * (peak_post - pre_mean)
            and late_post < peak_post - 0.25):
        return "spike_recovery", onset
    # sustained rise: post slope positive and late clearly above early
    if best_rise is not None:
        _, kr, slope = best_rise
        delta_late = late_post - early_post
        if slope > 0 and delta_late > 0.30 and best_rise[0] < 0.90 * s_step:
            for j in range(1, m - 3):
                nxt = ys[j + 1:j + 4]
                if ys[j] > pre_mean + 0.15 and sum(1 for x in nxt if x > pre_mean + 0.10) >= 2:
                    onset = 0.5 * (at[j - 1] + at[j])
                    break
            return "sustained_rise", onset
    # step needs a real level shift
    if post_mean - pre_mean >= 0.15:
        return "step_stable", onset
    if (peak_post - pre_mean > 0.35
            and late_post - pre_mean < 0.5 * (peak_post - pre_mean)):
        return "spike_recovery", onset
    return "no_change", None


def main():
    inp = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out, exist_ok=True)
    for name in sorted(os.listdir(inp)):
        if not name.endswith(".in"):
            continue
        try:
            with open(os.path.join(inp, name), encoding="utf-8") as f:
                data = json.load(f)
            label, onset = classify(data["timestamps"], data["values"])
        except Exception:
            label, onset = "no_change", None
        stem = name[:-3]
        with open(os.path.join(out, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps({"label": label, "onset_time": onset}, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
