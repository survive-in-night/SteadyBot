"""Resume mountain training and compare at 1600 before Jump Mix."""

from pathlib import Path
import argparse
import os
import subprocess
import sys
import json
import tempfile
import traceback
from .universal_queue import stages, train, release_viewer, check_checkpoint


def run_queue(source: Path, baseline: Path):
    baseline = baseline.resolve()
    source = source.resolve()
    if "starts" not in json.loads(baseline.read_text()):
        raise ValueError("Missing baseline start hash")
    step = int(source.stem.removeprefix("model_"))
    if not 350 <= step < 1600:
        raise ValueError("Expected a mountain checkpoint between 350 and 1599")
    folder = Path(tempfile.mkdtemp(prefix=f"hills{step}_", dir="logs"))
    reach, mix = stages()
    if reach <= 1601:
        raise ValueError("ReachPoint must continue beyond 1600")
    check_checkpoint(source, step)
    key = "STEADYBOT_UPGRADE_TERRAIN_WHEELS"
    if step == 350:
        os.environ[key] = "1"
    try:
        run = train(folder, "reach_terrain", "terrain_training.json", 1600 - step, source)
    finally:
        os.environ.pop(key, None)
    checkpoint = run / "model_1600.pt"
    check_checkpoint(checkpoint, 1600)
    release_viewer(run)
    try:
        result = folder / "new1600.json"
        with (folder / "evaluation.log").open("w") as stream:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "steadybot.training.mjlab_pipeline.hill_eval",
                    str(checkpoint),
                    str(result),
                ],
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=600,
            )
        old = json.loads(baseline.read_text())
        new = json.loads(result.read_text())
        if old["starts"] != new["starts"]:
            raise ValueError("Different start sets")
        (folder / "comparison.json").write_text(
            json.dumps(dict(old=old, new=new), indent=2)
        )
    except Exception:
        traceback.print_exc()
    nextdir = folder / "continue"
    nextdir.mkdir()
    run = train(
        nextdir, "reach_terrain", "terrain_training.json", reach - 1601, checkpoint
    )
    checkpoint = run / f"model_{reach - 1}.pt"
    check_checkpoint(checkpoint, reach - 1)
    release_viewer(run)
    final = train(folder, "jump_mix", "jump_mix_training.json", mix, checkpoint)
    check_checkpoint(final / f"model_{reach + mix - 1}.pt", reach + mix - 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    run_queue(args.checkpoint, args.baseline)
