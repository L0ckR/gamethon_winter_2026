"""Build a single routing change against the teammate revision used by the server trial."""
import json
from pathlib import Path
import subprocess
import tempfile


def build(out, old, new, go):
    build_files(out, {"routing.go": [(old, new)]}, go)


def build_files(out, edits, go):
    repo = out.parents[1]
    bridge = out.parent / "exp_094_blocked_routes"
    revision = "a688d21f198c2d6a9c9d085f9f04e88009702f3f"
    subprocess.run(["git", "diff", "--quiet", revision, "--", "strategy", "go.mod"], cwd=repo, check=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        folder = Path(tmp)
        replacements = {}
        for name, changes in edits.items():
            src = repo / "strategy" / name
            source = src.read_text()
            for before, after in changes:
                if source.count(before) != 1:
                    raise SystemExit(f"Unexpected planner source in {name}")
                source = source.replace(before, after)
            changed = folder / name
            changed.write_text(source)
            replacements[str(src)] = str(changed)
        overlay = folder / "overlay.json"
        overlay.write_text(json.dumps({"Replace": replacements}))
        binary = folder / "route_planner"
        subprocess.run([go, "build", "-overlay", str(overlay),
                        "-o", str(binary), "."], cwd=bridge, check=True)
        binary.replace(out / binary.name)
