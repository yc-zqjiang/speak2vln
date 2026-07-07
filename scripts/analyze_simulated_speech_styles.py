#!/usr/bin/env python3
"""Analyze simulated speech-style IR2R arms on the 40 substituted routes."""
import json
import math
import os

C2 = "/home/kj/GSA_family/contribution3"
ST = f"{C2}/experiments/simulated_speech_styles_study"
ROUTES = set(json.load(open(f"{C2}/experiments/realuser_study/realuser_routes.json")))


def load_arm(arm):
    path = f"{C2}/experiments/ir2r_user/eval/{arm}/logs/ir2r_results_best_ir2r.json"
    if not os.path.exists(path):
        return None
    obj = json.load(open(path))
    return obj[arm]["per_ep_success"]


def mcnemar(pairs):
    broke = sum(1 for a, b in pairs if a == 1 and b == 0)
    fixed = sum(1 for a, b in pairs if a == 0 and b == 1)
    n = broke + fixed
    if n == 0:
        return broke, fixed, 1.0
    chi = (abs(broke - fixed) - 1) ** 2 / n
    return broke, fixed, math.erfc(math.sqrt(chi / 2))


def spearman(xs, ys):
    def ranks(vals):
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        out = [0.0] * len(vals)
        i = 0
        while i < len(vals):
            j = i
            while j < len(vals) and vals[order[j]] == vals[order[i]]:
                j += 1
            rank = (i + j - 1) / 2 + 1
            for k in range(i, j):
                out[order[k]] = rank
            i = j
        return out

    n = len(xs)
    if n < 2:
        return float("nan")
    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    denx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    deny = math.sqrt(sum((b - my) ** 2 for b in ry))
    return num / (denx * deny) if denx and deny else float("nan")


def main():
    manifest = json.load(open(f"{ST}/arm_manifest.json"))
    canon = load_arm("standard")
    if canon is None:
        raise SystemExit("missing standard IR2R eval arm")
    ids = sorted(i for i in ROUTES if i in canon)
    sr_c = 100 * sum(canon[i] for i in ids) / len(ids)

    print(f"=== Simulated speech-style shift on IR2R subset ({len(ids)} routes) ===")
    print("NOTE: synthetic role-play only; do not report as real-user data.")
    print(f"canonical SR: {sr_c:.1f}")
    all_pairs = []
    sb_srs = []
    rows = []
    for arm, meta in sorted(manifest.items()):
        succ = load_arm(arm)
        if succ is None:
            print(f"  {arm}: missing eval result")
            continue
        pairs = [(int(canon[i]), int(succ[i])) for i in ids if i in succ]
        all_pairs.extend(pairs)
        sr = 100 * sum(b for _, b in pairs) / len(pairs)
        broke, fixed, p = mcnemar(pairs)
        delta = sr - sr_c
        rows.append((arm, meta["participant_id"], meta["style_desc"], sr, delta, broke, fixed, p, meta.get("sbsod_score", "")))
        if meta.get("sbsod_score", "") != "":
            sb_srs.append((float(meta["sbsod_score"]), sr))

    for arm, pid, desc, sr, delta, broke, fixed, p, sb in rows:
        print(f"  {arm:24s} {pid:8s} SR {sr:5.1f}  DeltaSR {delta:+5.1f}  "
              f"broke {broke:2d} fixed {fixed:2d} p={p:.3g} | SBSOD {sb} | {desc}")

    broke, fixed, p = mcnemar(all_pairs)
    sr_pool = 100 * sum(b for _, b in all_pairs) / len(all_pairs)
    print(f"\nPOOLED over speech styles: SR {sr_pool:.1f} | DeltaSR {sr_pool-sr_c:+.1f} | "
          f"McNemar broke {broke} fixed {fixed} p={p:.3g} (n={len(all_pairs)})")
    rho = None
    if len(sb_srs) >= 3:
        xs, ys = zip(*sb_srs)
        rho = spearman(list(xs), list(ys))
        print(f"Spearman(SBSOD, simulated-style SR): {rho:+.3f} (n={len(sb_srs)})")

    out = f"{ST}/analysis_summary.tsv"
    with open(out, "w") as f:
        f.write("arm\tparticipant_id\tstyle_desc\tsr\tdelta_sr\tbroke\tfixed\tmcnemar_p\tsbsod_score\n")
        for row in rows:
            f.write("\t".join(str(x) for x in row) + "\n")
        f.write(f"POOLED\tALL\tALL\t{sr_pool:.3f}\t{sr_pool-sr_c:.3f}\t{broke}\t{fixed}\t{p:.6g}\t\n")
        if rho is not None:
            f.write(f"SPEARMAN_SBSOD_SR\tALL\tALL\t{rho:.6g}\t\t\t\t\t\n")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
