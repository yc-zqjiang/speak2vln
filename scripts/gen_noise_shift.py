#!/usr/bin/env python3
"""Non-style INPUT SHIFT for the CERTIN 2nd-instance: ASR/transcription-style corruption of
navigation instructions (a shift the frozen policy is brittle to, distinct from user-style).
PRESERVES direction/ordinal/spatial tokens (so the shift is RECOVERABLE, not semantics-destroying
— same faithfulness discipline as the styling audit). Deterministic per-id (hash-seeded).

Operations on non-protected words: ASR homophone swaps, function-word drops, word duplications,
adjacent transpositions. Rate tunable via NOISE_RATE env (default 0.30).

Usage: IN=<id->text json> OUT=<id->noised json> [NOISE_RATE=0.30] python scripts/gen_noise_shift.py
"""
import os, json, hashlib, random

PROTECT = set('''left right up down upward downward forward forwards back backward backwards around
straight first second third fourth fifth sixth last next stop stops wait waits stairs stair upstairs
downstairs top bottom north south east west into onto out outside inside enter enters exit exits
turn turns left-hand right-hand corner end ending begin door doorway hallway corridor room'''.split())
# ASR-style homophone / near-homophone confusions (only applied to NON-protected tokens)
HOMO = {
    'through': 'threw', 'past': 'passed', 'hall': 'haul', 'by': 'buy', 'wood': 'would',
    'there': 'their', 'theyre': 'their', 'your': 'youre', 'to': 'too', 'two': 'too',
    'aisle': 'isle', 'whole': 'hole', 'way': 'weigh', 'great': 'grate', 'plain': 'plane',
    'flower': 'flour', 'cell': 'sell', 'one': 'won', 'four': 'for', 'ate': 'eight',
    'pause': 'paws', 'beside': 'besides', 'walk': 'wok', 'hall.': 'haul.',
}
FUNC = {'the', 'a', 'an', 'and', 'of', 'to', 'then', 'now'}


KB = {'a':'sq','e':'wr','i':'ou','o':'ip','s':'ad','t':'ry','n':'mb','r':'et',
      'l':'k','d':'sf','c':'xv','h':'gj','m':'n','u':'iy','w':'qe','g':'fh'}


def _typo(w, rng):
    """character-level ASR/typing noise on one word (1-2 ops)."""
    if len(w) <= 2:
        return w
    for _ in range(rng.choice([1, 1, 2])):
        i = rng.randrange(len(w))
        op = rng.random()
        if op < 0.30 and i < len(w) - 1:                       # transpose adjacent chars
            w = w[:i] + w[i+1] + w[i] + w[i+2:]
        elif op < 0.55:                                        # delete a char
            w = w[:i] + w[i+1:]
        elif op < 0.78 and w[i].lower() in KB:                 # keyboard-neighbour substitution
            w = w[:i] + rng.choice(KB[w[i].lower()]) + w[i+1:]
        else:                                                  # duplicate a char
            w = w[:i] + w[i] + w[i:]
    return w


def corrupt(text, rate):
    h = int(hashlib.md5(text.encode()).hexdigest(), 16)
    rng = random.Random(h)
    words = text.split()
    out = []
    for w in words:
        core = w.lower().strip('.,;:!?')
        if core in PROTECT:
            out.append(w); continue
        r = rng.random()
        if core in HOMO and r < rate * 0.5:
            repl = HOMO[core]
            out.append(repl.capitalize() if w[:1].isupper() else repl); continue
        if core in FUNC and r < rate * 0.5:
            continue                                  # drop function word
        if r < rate:                                  # character-level typo (the strong, non-style op)
            pre = w[:len(w) - len(w.lstrip('.,;:!?'))]
            suf = w[len(w.rstrip('.,;:!?')):]
            body = w[len(pre):len(w) - len(suf)] if suf else w[len(pre):]
            out.append(pre + _typo(body, rng) + suf); continue
        if r < rate + 0.05:
            out.append(w); out.append(w); continue    # ASR duplication
        out.append(w)
    # occasional adjacent transposition of two non-protected words
    i = 0
    while i < len(out) - 1:
        a, b = out[i].lower().strip('.,;:!?'), out[i + 1].lower().strip('.,;:!?')
        if a not in PROTECT and b not in PROTECT and rng.random() < rate * 0.08:
            out[i], out[i + 1] = out[i + 1], out[i]
            i += 2
        else:
            i += 1
    return ' '.join(out)


def main():
    src = json.load(open(os.environ['IN']))
    rate = float(os.environ.get('NOISE_RATE', '0.30'))
    out = {k: corrupt(v, rate) for k, v in src.items()}
    json.dump(out, open(os.environ['OUT'], 'w'), indent=0)
    # quick audit: spatial-token preservation + change magnitude
    import difflib
    SP = PROTECT
    drop = same = 0
    for k in src:
        a = [w.lower().strip('.,;:!?') for w in src[k].split() if w.lower().strip('.,;:!?') in SP]
        b = [w.lower().strip('.,;:!?') for w in out[k].split() if w.lower().strip('.,;:!?') in SP]
        if a != b:
            drop += 1
        if src[k] == out[k]:
            same += 1
    chg = sum(1 - difflib.SequenceMatcher(None, src[k].split(), out[k].split()).ratio() for k in src) / len(src)
    print(f'noised {len(out)} | rate={rate} | mean word-change={chg:.3f} | spatial-token mismatch={drop} ({100*drop/len(src):.1f}%) | unchanged={same}')
    print('sample:', list(out.items())[0])


if __name__ == '__main__':
    main()
