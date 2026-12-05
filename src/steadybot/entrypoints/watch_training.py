"""Independent-world interactive training preview."""

from __future__ import annotations

import argparse
from pathlib import Path

from steadybot.entrypoints.paths import MODEL_XML
from steadybot.training.independent_preview import IndependentTrainingPreview


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--skill", help="Compatibility option; rollout stores task IDs")
    parser.add_argument("--preview-envs", type=int, default=4,
                        help="Number of separate MuJoCo viewport windows")
    args = parser.parse_args()
    IndependentTrainingPreview(
        MODEL_XML, args.checkpoint.with_suffix(".rollout.npz"),
        max_environments=args.preview_envs).run()


if __name__ == "__main__":
    main()
