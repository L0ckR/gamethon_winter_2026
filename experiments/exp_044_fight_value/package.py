"""Combine frozen training and server-calibration artifacts for inference."""

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent


def main():
    data = {
        name: json.loads((OUT / file).read_text())
        for name, file in (("heads", "heads.json"), ("response", "responses.json"))
    }
    (OUT / "model.json").write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
