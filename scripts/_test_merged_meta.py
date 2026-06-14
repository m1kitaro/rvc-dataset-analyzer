#!/usr/bin/env python3
"""make_merged_meta.py の自動検証スクリプト。"""
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

tmp = Path(tempfile.mkdtemp())
meta1 = {"sr": 40000, "files": {
    "00000/seg_0": {"gt_wav": "C:/cat1/wavs/00000/seg_0.wav"},
    "00000/seg_1": {"gt_wav": "C:/cat1/wavs/00000/seg_1.wav"},
    "00000\\seg_2": {"gt_wav": "C:/cat1/wavs/00000/seg_2.wav"},  # Windows区切り
}}
meta2 = {"sr": 40000, "files": {
    "00000/seg_a": {"gt_wav": "C:/cat2/wavs/00000/seg_a.wav"},
    "00000/seg_b": {"gt_wav": "C:/cat2/wavs/00000/seg_b.wav"},
}}
m1p = tmp / "meta1.json"
m2p = tmp / "meta2.json"
m1p.write_text(json.dumps(meta1), encoding="utf-8")
m2p.write_text(json.dumps(meta2), encoding="utf-8")
h1 = hashlib.md5(m1p.read_bytes()).hexdigest()
h2 = hashlib.md5(m2p.read_bytes()).hexdigest()

excl = tmp / "exclude.txt"
excl.write_text("cat1/00000/seg_1\n", encoding="utf-8")
outp = tmp / "merged/meta.json"

r = subprocess.run([
    sys.executable, "scripts/make_merged_meta.py",
    "--meta", f"cat1={m1p}",
    "--meta", f"cat2={m2p}",
    "--exclude", str(excl),
    "--out", str(outp),
], capture_output=True)
if r.returncode != 0:
    sys.stderr.buffer.write(b"STDERR: " + r.stderr + b"\n")
    sys.exit(1)

merged = json.loads(outp.read_text(encoding="utf-8"))
files = merged["files"]
keys = sorted(files.keys())

checks = [
    ("sr引き継ぎ", merged.get("sr") == 40000),
    ("seg_0 key存在", "cat1__00000/seg_0" in files),
    ("seg_1 除外済み", "cat1__00000/seg_1" not in files),
    ("seg_2 Windowsキー正規化", "cat1__00000/seg_2" in files),
    ("seg_a key存在", "cat2__00000/seg_a" in files),
    ("path無変更", files.get("cat1__00000/seg_0", {}).get("gt_wav") == "C:/cat1/wavs/00000/seg_0.wav"),
    ("meta1 無変更(hash)", hashlib.md5(m1p.read_bytes()).hexdigest() == h1),
    ("meta2 無変更(hash)", hashlib.md5(m2p.read_bytes()).hexdigest() == h2),
]
for label, result in checks:
    mark = "OK" if result else "FAIL"
    print(f"  [{mark}] {label}")
all_ok = all(r for _, r in checks)
sys.exit(0 if all_ok else 1)
