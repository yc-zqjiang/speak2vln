#!/usr/bin/env python3
"""Generate a realistic ASR-channel input shift for IR2R instructions.

This is a fast screening pipeline for a real transcription channel:
canonical text -> Edge TTS audio -> degraded phone/noisy channel -> Whisper ASR.
The output is an {instr_id: transcript} JSON that can be materialized with
scripts/build_ir2r_variant.py and evaluated by scripts/run_ir2r_eval_arm.sh.

It is not a substitute for human-recorded speech, but it uses a real ASR model
and real audio-channel errors rather than hand-authored text typos.

Usage:
  MAX_EP=40 OUT=experiments/real_asr_shift/asr_phone40.json \
    python scripts/gen_asr_channel_shift.py
"""
from __future__ import annotations

import asyncio
import csv
import difflib
import json
import os
import random
import re
import subprocess
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import edge_tts
import imageio_ffmpeg
import soundfile as sf
import torch
from transformers import pipeline


C2 = Path("/home/kj/GSA_family/contribution3")
IR = C2 / "experiments" / "ir2r_user"
STD = IR / "ir2r_val_unseen.json"

OUT = Path(os.environ.get("OUT", C2 / "experiments/real_asr_shift/asr_phone.json"))
WORK = Path(os.environ.get("WORK", C2 / "experiments/real_asr_shift/audio"))
MANIFEST = Path(os.environ.get("MANIFEST", str(OUT) + ".manifest.csv"))
MAX_EP = int(os.environ.get("MAX_EP", "40"))
START = int(os.environ.get("START", "0"))
SAMPLE = os.environ.get("SAMPLE", "slice")
SEED = int(os.environ.get("SEED", "627"))
VOICE = os.environ.get("VOICE", "en-US-EmmaMultilingualNeural")
TTS_RATE = os.environ.get("TTS_RATE", "+25%")
ASR_MODEL = os.environ.get("ASR_MODEL", "openai/whisper-tiny.en")
KEEP_AUDIO = os.environ.get("KEEP_AUDIO", "1") == "1"
ATEMPO = float(os.environ.get("ATEMPO", "1.12"))
NOISE_AMP = float(os.environ.get("NOISE_AMP", "0.012"))
LOWPASS = int(os.environ.get("LOWPASS", "3400"))
ECHO_DELAY = int(os.environ.get("ECHO_DELAY", "45"))
ECHO_DECAY = float(os.environ.get("ECHO_DECAY", "0.18"))


def clean_id(instr_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", instr_id)


def load_ir2r_texts() -> List[Tuple[str, str]]:
    data = json.load(open(STD))
    rows = []
    for tour in data["tours"]:
        for ep in tour["episodes"]:
            rows.append((ep["instr_id"], ep["instruction"]))
    rows.sort(key=lambda x: x[0])
    return rows


def select_rows(rows: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    if SAMPLE == "random":
        rng = random.Random(SEED)
        chosen = rows[:]
        rng.shuffle(chosen)
        return chosen[START : START + MAX_EP]
    if SAMPLE != "slice":
        raise ValueError(f"unsupported SAMPLE={SAMPLE!r}; use 'slice' or 'random'")
    return rows[START : START + MAX_EP]


async def synth_one(text: str, mp3_path: Path) -> None:
    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    if mp3_path.exists() and mp3_path.stat().st_size > 0:
        return
    comm = edge_tts.Communicate(text, VOICE, rate=TTS_RATE)
    await comm.save(str(mp3_path))


def degrade_to_wav(mp3_path: Path, wav_path: Path) -> None:
    """Convert to 16k mono WAV with a phone/noisy channel.

    The filter preserves speech intelligibility but induces plausible ASR
    deletion/substitution errors: faster speech, narrowband audio, mild echo,
    and low-amplitude pink noise.
    """
    if wav_path.exists() and wav_path.stat().st_size > 0:
        return
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    filt = (
        f"[0:a]atempo={ATEMPO},highpass=f=180,lowpass=f={LOWPASS},"
        f"aecho=0.8:0.7:{ECHO_DELAY}:{ECHO_DECAY},aresample=8000,aresample=16000[a];"
        f"anoisesrc=color=pink:amplitude={NOISE_AMP}[n];"
        "[a][n]amix=inputs=2:duration=first:weights=1 1,volume=1.0[out]"
    )
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(mp3_path),
        "-filter_complex",
        filt,
        "-map",
        "[out]",
        "-ar",
        "16000",
        "-ac",
        "1",
        str(wav_path),
    ]
    subprocess.check_call(cmd)


def word_change(a: str, b: str) -> float:
    tokenize = lambda s: re.sub(r"[^a-z0-9']+", " ", s.lower()).split()
    aw, bw = tokenize(a), tokenize(b)
    if not aw and not bw:
        return 0.0
    return 1.0 - difflib.SequenceMatcher(None, aw, bw).ratio()


def spatial_mismatch(a: str, b: str) -> bool:
    spatial = {
        "left", "right", "straight", "forward", "back", "around", "up", "down",
        "stairs", "stair", "upstairs", "downstairs", "first", "second", "third",
        "fourth", "fifth", "last", "next", "door", "doorway", "hall", "hallway",
        "room", "bathroom", "bedroom", "kitchen",
    }
    strip = lambda s: re.sub(r"[^a-z0-9 ]+", " ", s.lower()).split()
    aa = [w for w in strip(a) if w in spatial]
    bb = [w for w in strip(b) if w in spatial]
    return aa != bb


def transcribe(asr, wav_path: Path) -> str:
    audio, sr = sf.read(wav_path)
    if audio.ndim > 1:
        audio = audio[:, 0]
    out = asr({"array": audio, "sampling_rate": sr})
    return out["text"].strip()


def write_manifest(rows: Iterable[Dict[str, object]]) -> None:
    rows = list(rows)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST, "w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "instr_id",
                "source",
                "asr",
                "word_change",
                "spatial_mismatch",
                "mp3",
                "wav",
            ],
        )
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = select_rows(load_ir2r_texts())
    existing: Dict[str, str] = {}
    if OUT.exists():
        existing = json.load(open(OUT))

    missing = [instr_id for instr_id, _ in rows if instr_id not in existing]
    print(
        f"ASR channel shift | n={len(rows)} start={START} voice={VOICE} "
        f"sample={SAMPLE} seed={SEED} tts_rate={TTS_RATE} "
        f"asr={ASR_MODEL} atempo={ATEMPO} "
        f"lowpass={LOWPASS} noise={NOISE_AMP}",
        flush=True,
    )
    asr = None
    if missing:
        asr = pipeline(
            "automatic-speech-recognition",
            model=ASR_MODEL,
            device=0 if torch.cuda.is_available() else -1,
        )
    else:
        print("all selected ids already transcribed; recomputing manifest only", flush=True)

    manifest_rows: List[Dict[str, object]] = []
    outputs: Dict[str, str] = dict(existing)
    for idx, (instr_id, text) in enumerate(rows, 1):
        stem = clean_id(instr_id)
        mp3 = WORK / f"{stem}.mp3"
        wav = WORK / f"{stem}.wav"
        if instr_id not in outputs:
            assert asr is not None
            asyncio.run(synth_one(text, mp3))
            degrade_to_wav(mp3, wav)
            outputs[instr_id] = transcribe(asr, wav)
            json.dump(outputs, open(OUT, "w"), indent=2)
        wc = word_change(text, outputs[instr_id])
        sm = spatial_mismatch(text, outputs[instr_id])
        manifest_rows.append(
            {
                "instr_id": instr_id,
                "source": text,
                "asr": outputs[instr_id],
                "word_change": f"{wc:.3f}",
                "spatial_mismatch": int(sm),
                "mp3": str(mp3 if KEEP_AUDIO else ""),
                "wav": str(wav if KEEP_AUDIO else ""),
            }
        )
        print(
            f"[{idx:03d}/{len(rows):03d}] {instr_id} change={wc:.3f} "
            f"spatial_mismatch={int(sm)} :: {outputs[instr_id][:110]}",
            flush=True,
        )
    write_manifest(manifest_rows)
    mean_change = sum(float(r["word_change"]) for r in manifest_rows) / max(1, len(manifest_rows))
    n_spatial = sum(int(r["spatial_mismatch"]) for r in manifest_rows)
    print(
        f"wrote {OUT} and {MANIFEST} | mean word-change={mean_change:.3f} "
        f"| spatial mismatches={n_spatial}/{len(manifest_rows)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
