"""Generate Owl Builders Level 1 clips with local Kokoro. No hosted TTS.

Needs the public kokoro-v1.0.onnx and voices-v1.0.bin files, plus ffmpeg.
Voice is af_heart, the same voice as Way Home. Nothing here calls a paid API.

    python tools/owl_builders/gen_audio.py

Models default to /tmp/kokoro/. Override with KOKORO_MODEL and KOKORO_VOICES.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from lesson_platform.owl_builders import MANIFEST_PATH, build_manifest, load_script  # noqa: E402


def _ffmpeg(src: Path, dest: Path, codec_args: list[str]) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), *codec_args, str(dest)],
        check=True,
    )


def main() -> int:
    model = os.getenv("KOKORO_MODEL", "/tmp/kokoro/kokoro-v1.0.onnx")
    voices = os.getenv("KOKORO_VOICES", "/tmp/kokoro/voices-v1.0.bin")
    from kokoro_onnx import Kokoro

    script = load_script()
    if script["voice"] != "af_heart":
        raise SystemExit("refusing to generate with a voice other than af_heart")
    kokoro = Kokoro(model, voices)
    out_dir = ROOT / "static" / "owl_builders" / "audio"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest()
    MANIFEST_PATH.write_text(
        __import__("json").dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for line in script["lines"]:
            samples, sample_rate = kokoro.create(
                line["text"],
                voice="af_heart",
                speed=float(script["speed"]),
                lang=script["lang"],
            )
            peak = float(np.max(np.abs(samples))) if len(samples) else 0.0
            if peak > 0:
                samples = samples * (0.89 / peak)
            wav = tmp_path / (line["id"] + ".wav")
            sf.write(wav, samples, sample_rate)
            _ffmpeg(wav, out_dir / (line["id"] + ".opus"), ["-c:a", "libopus", "-b:a", "32k"])
            _ffmpeg(wav, out_dir / (line["id"] + ".mp3"), ["-codec:a", "libmp3lame", "-qscale:a", "5"])
            print(line["id"])
    print("clips", len(script["lines"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
