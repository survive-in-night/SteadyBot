"""Compare a terrain policy on fixed mixed and level routes."""
import json
from pathlib import Path
import shutil
import subprocess
import sys


def flat_source(run):
    """Follow full resumes back to the original flat actor."""
    seen = set()
    while run not in seen:
        seen.add(run)
        source = Path(json.loads((run / "provenance.json").read_text())["source"]).resolve()
        run = source.parent
        if "terrain_seed" not in json.loads((run / "scenario.json").read_text()):
            return source
    raise ValueError("Cycle in terrain resume history")


def evaluate(checkpoint):
    run = checkpoint.parent
    output = run / "evaluations"
    source = flat_source(run)
    baseline = source.parent / "evaluations" / f"{source.stem.split('_')[-1]}.json"

    def score(model, scenario, report):
        if not report.exists():
            subprocess.run([sys.executable, "-u", "-m", "steadybot.entrypoints.eval_mjlab",
                            "Mjlab-FollowPoint-Flat-SteadyBot", "--checkpoint", str(model),
                            "--config", str(run / "training.json"), "--scenario-config", str(scenario),
                            "--num-envs", "128", "--steps", "2400", "--seed", "742",
                            "--output", str(report)], check=True)
        return json.loads(report.read_text(encoding="utf-8"))["first_episode_outcome_counts"]["success"]

    flat = source.parent / "scenario.json"
    reference = score(source, flat, baseline if baseline.exists() else output / "baseline.json")
    key = checkpoint.stem.split("_")[-1]
    terrain = score(checkpoint, run / "scenario.json", output / f"{key}.json")
    retained = score(checkpoint, flat, output / f"{key}.flat.json")
    best = run / "best_terrain.json"
    if retained >= reference - 128 * .05 and (not best.exists() or terrain > json.loads(best.read_text())["terrain"]):
        tmp = run / "best_terrain.tmp"
        shutil.copyfile(checkpoint, tmp)
        tmp.replace(run / "best_terrain.pt")
        best.write_text(json.dumps(dict(iteration=int(key), terrain=terrain, flat=retained, reference=reference)))


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]).resolve())
