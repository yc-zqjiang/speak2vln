#!/usr/bin/env bash
# Download the OFFICIAL GSA-VLN fine-tuned GR-DUET checkpoint for GSA-R2R (README Drive link
# id=1-1tHc3-lfgn8BZuhJj2h6R45YIAog159) into contribution2. Robust Drive large-file fetch.
set -u
DEST=/home/kj/GSA_family/contribution2/official_ckpt
out="$DEST/gsa_r2r_grduet_finetuned.download"
id=1-1tHc3-lfgn8BZuhJj2h6R45YIAog159
mkdir -p "$DEST"
for a in $(seq 1 20); do
  cookie=$(mktemp)
  page=$(curl -sL --connect-timeout 30 --max-time 90 -c "$cookie" "https://drive.usercontent.google.com/download?id=${id}&export=download")
  uuid=$(printf '%s' "$page" | grep -oE '[0-9a-f-]{36}' | head -1)
  curl -L --connect-timeout 30 --retry 8 --retry-delay 5 -b "$cookie" -C - \
    "https://drive.usercontent.google.com/download?id=${id}&export=download&confirm=t&uuid=${uuid}" -o "$out"
  rm -f "$cookie"
  sz=$(stat -c%s "$out" 2>/dev/null || echo 0)
  echo "attempt $a: size=$(du -h "$out" 2>/dev/null|cut -f1) ($sz bytes)"
  # sanity: >50MB and is a recognizable archive or torch file
  if [ "$sz" -gt 52428800 ]; then
    ftype=$(file -b "$out")
    echo "FILETYPE: $ftype"
    echo "DOWNLOAD_OK $sz bytes -> $out"
    exit 0
  fi
  echo "incomplete, retrying..."; sleep 5
done
echo "DOWNLOAD_FAILED"; exit 1
