"""Verbatim-ish transcript with word timestamps.

The initial prompt is full of disfluencies so Whisper keeps "um"/"uh" instead
of silently cleaning them up.

Usage: python transcribe.py <media> <out.json> [en|he]
"""
import json
import sys

import mlx_whisper

PROMPTS = {
    "en": ("Um, so, uh, I- I think that, you know, basically, um, this is, uh, "
           "like, the thing, right? Okay. So, uh, let's- let's see."),
    "he": "אה, אז, אממ, כאילו, בעצם, אה, זה סוג של, אממ, הדבר הזה, נכון? אוקיי. אז, אה, בואו נראה.",
}


def main(src, dst, lang="en"):
    res = mlx_whisper.transcribe(
        src,
        path_or_hf_repo="mlx-community/whisper-large-v3-turbo",
        language=lang,
        word_timestamps=True,
        initial_prompt=PROMPTS[lang],
        condition_on_previous_text=False,
        verbose=None,
    )
    with open(dst, "w") as f:
        json.dump(res, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "en")
