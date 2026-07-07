#!/usr/bin/env python3
"""Parse a combined simulated speech-style file into IR2R text arms.

The source file is synthetic role-play data. Keep these outputs separate from
real participant arms and report them only as a simulation/sensitivity study.
"""
import csv
import json
import os
import re
import sys

C2 = "/home/kj/GSA_family/contribution2"
SRC = f"{C2}/people_exp/PARTICIPANT_FORM_filled_5_speech_styles_SIMULATED.md"
OUT = f"{C2}/experiments/simulated_speech_styles_study"
ROUTE_MAP = json.load(open(f"{C2}/experiments/realuser_study/route_map.json"))
REVERSE = {2, 6, 8, 10, 11, 12, 13, 15}


def safe_name(text):
    text = re.sub(r"[^A-Za-z0-9]+", "_", text.strip()).strip("_").lower()
    return text or "style"


def sbsod_score(body):
    vals = {}
    for m in re.finditer(r"Q(\d{2})\s*\[1-7\]:\s*([1-7])", body):
        vals[int(m.group(1))] = int(m.group(2))
    if len(vals) < 10:
        return ""
    scored = [(8 - v if k in REVERSE else v) for k, v in vals.items()]
    return round(sum(scored) / len(scored), 3)


def parse(path):
    text = open(path, encoding="utf-8", errors="ignore").read()
    parts = re.split(r"(?m)^## Role\s+(\d+)\s*-\s*(.+?)\s*$", text)
    roles = []
    for i in range(1, len(parts), 3):
        role_num = int(parts[i])
        style_desc = parts[i + 1].strip()
        body = parts[i + 2]
        name = (re.search(r"\*\*Your name or any nickname:\*\*\s*([^\n]+)", body) or [None, ""])[1].strip()
        participant = name or f"Style {role_num}"
        pref_landmark = (re.search(r"\*\*a\)\s*landmarks\s*/\s*turns\s*/\s*both:\*\*\s*([^\n]+)", body) or [None, ""])[1].strip()
        pref_perspective = (re.search(r"\*\*b\)\s*step-by-step\s*/\s*map\s*/\s*both:\*\*\s*([^\n]+)", body) or [None, ""])[1].strip()
        rewrites = {}
        for m in re.finditer(r"(?m)^R(\d{2}):\s*(.+?)\s*$", body):
            rid = ROUTE_MAP.get(f"R{m.group(1)}")
            if rid:
                rewrites[rid] = re.sub(r"\s+", " ", m.group(2).strip())
        roles.append({
            "role_num": role_num,
            "style_desc": style_desc,
            "participant_id": participant,
            "arm": f"simspeech_p{role_num}_{safe_name(participant)}",
            "pref_landmark": pref_landmark,
            "pref_perspective": pref_perspective,
            "sbsod_score": sbsod_score(body),
            "rewrites": rewrites,
        })
    return roles


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else SRC
    roles = parse(path)
    if not roles:
        raise SystemExit(f"no speech styles parsed from {path}")
    os.makedirs(f"{OUT}/styled", exist_ok=True)

    manifest = {}
    with open(f"{OUT}/simulated_speech_responses.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "participant_id", "style_desc", "route_id", "assigned_frame",
            "rewrite_text", "sbsod_score", "pref_landmark", "pref_perspective", "arm",
        ])
        for role in roles:
            if len(role["rewrites"]) != len(ROUTE_MAP):
                print(f'WARNING: {role["participant_id"]} has {len(role["rewrites"])}/{len(ROUTE_MAP)} routes')
            manifest[role["arm"]] = {
                "participant_id": role["participant_id"],
                "style_desc": role["style_desc"],
                "sbsod_score": role["sbsod_score"],
                "pref_landmark": role["pref_landmark"],
                "pref_perspective": role["pref_perspective"],
            }
            json.dump(role["rewrites"], open(f'{OUT}/styled/{role["arm"]}.json', "w"), indent=2)
            for rid, txt in sorted(role["rewrites"].items()):
                w.writerow([
                    role["participant_id"], role["style_desc"], rid, "simulated_speech_style",
                    txt, role["sbsod_score"], role["pref_landmark"], role["pref_perspective"], role["arm"],
                ])

    json.dump(manifest, open(f"{OUT}/arm_manifest.json", "w"), indent=2)
    readme = f"{OUT}/README.md"
    if not os.path.exists(readme):
        with open(readme, "w") as f:
            f.write(
                "# Simulated speech-style study\n\n"
                "Source: `people_exp/PARTICIPANT_FORM_filled_5_speech_styles_SIMULATED.md`.\n\n"
                "These are synthetic speech-style role-play answers and must not be reported as real-user data.\n"
            )
    print(f"parsed {len(roles)} simulated speech styles -> {OUT}")
    for role in roles:
        print(f'  {role["arm"]}: {role["participant_id"]} | {len(role["rewrites"])}/40 routes | SBSOD {role["sbsod_score"]}')


if __name__ == "__main__":
    main()
