from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.transcribe.release_info import ICON_OUTPUT_RELATIVE_PATH, ICON_SOURCE_RELATIVE_PATH


ICON_SIZES = [(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]


def generate_icon(*, source_path: Path, output_path: Path) -> Path:
    from PIL import Image

    source_path = source_path.resolve()
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with Image.open(source_path) as source:
        image = source.convert("RGBA")
        side = max(image.width, image.height)
        canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
        paste_xy = ((side - image.width) // 2, (side - image.height) // 2)
        canvas.paste(image, paste_xy, image)
        canvas.save(output_path, format="ICO", sizes=ICON_SIZES)
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=str(ICON_SOURCE_RELATIVE_PATH))
    parser.add_argument("--output", default=str(ICON_OUTPUT_RELATIVE_PATH))
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    output = generate_icon(
        source_path=(root / args.source),
        output_path=(root / args.output),
    )
    print(str(output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
