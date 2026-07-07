#!/usr/bin/env python3
"""Generate the self-contained participant form (one file you send to each non-expert volunteer) +
a route-id map for parsing. The form has a plain-language cover, the Santa Barbara Sense-of-Direction
questionnaire, and the 40 routes (clean labels R01..R40) each with the original directions + a blank."""
import json

C2 = '/home/kj/GSA_family/contribution3'
ST = f'{C2}/experiments/realuser_study'
routes = json.load(open(f'{ST}/realuser_routes.json'))
items = list(routes.items())   # preserves packet order

SBSOD = [
 "I am very good at giving directions.",
 "I have a poor memory for where I left things.",
 "I am very good at judging distances.",
 'My "sense of direction" is very good.',
 "I tend to think of my environment in terms of compass directions (North/South/East/West).",
 "I very easily get lost in a new city.",
 "I enjoy reading maps.",
 "I have trouble understanding directions.",
 "I am very good at reading maps.",
 "I don't remember routes very well while riding as a passenger in a car.",
 "I don't enjoy giving directions.",
 "It's not important to me to know where I am.",
 "I usually let someone else do the navigational planning for long trips.",
 "I can usually remember a new route after I have traveled it only once.",
 "I don't have a very good mental map of my environment.",
]

L = []
L += [
 "# A short language study: how YOU give directions  (about 30-40 minutes)\n",
 "Thank you for helping! There are **no right or wrong answers** — we are studying the natural variety in",
 "how different people phrase walking directions. You do NOT need any special knowledge.\n",
 "## What to do",
 "1. Fill in Part 1 (a few quick questions about you).",
 "2. In Part 2, you'll see 40 short sets of indoor walking directions. For each one, **rewrite it the way",
 "   YOU would naturally say it** to a friend — your own words, your own length and style.",
 "3. **One rule (important):** keep the *same route* — the same turns (if it says turn left, keep it left),",
 "   the same starting point and the same destination. Only change *how you say it*, not *where it goes*.",
 "4. Type your version on the `Your version:` line under each one. Save the file and send it back.\n",
 "There are no trick questions; just be natural. If a set of directions is confusing, do your best.\n",
 "---\n",
 "## Part 1 — A few quick questions\n",
 "**Your name or any nickname (just a label so we can keep your answers together):** ____________________\n",
 "**a) When you give directions, do you lean more on LANDMARKS (\"past the kitchen, by the big window\")",
 "   or on TURNS/DISTANCES (\"go left, then 10 steps\")?  Answer landmarks / turns / both:** ____________\n",
 "**b) Do you picture directions more as a STEP-BY-STEP walk, or more as a MAP/layout in your head?",
 "   Answer step-by-step / map / both:** ____________\n",
 "**Sense-of-direction questions.** For each, write a number from **1 to 7**:",
 "  (1 = strongly agree, 4 = neutral, 7 = strongly disagree)\n",
]
for i, s in enumerate(SBSOD, 1):
    L.append(f"Q{i:02d} [1-7]: ____   {s}")
L += [
 "\n---\n",
 "## Part 2 — Rewrite these 40 sets of directions in your own words\n",
 "Reminder: keep the same turns / start / destination — only change the wording. Leave none blank.\n",
]
for n, (rid, txt) in enumerate(items, 1):
    L.append(f"### R{n:02d}")
    L.append(f"Original: {txt}")
    L.append("Your version: ")
    L.append("")
L.append("---\nThat's everything — thank you so much! Please save and send the file back.")

open(f'{ST}/PARTICIPANT_FORM.md', 'w').write('\n'.join(L))
json.dump({f'R{n:02d}': rid for n, (rid, _) in enumerate(items, 1)},
          open(f'{ST}/route_map.json', 'w'), indent=2)
print(f'wrote {ST}/PARTICIPANT_FORM.md ({len(items)} routes) + route_map.json')
