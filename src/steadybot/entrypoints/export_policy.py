"""Export an MJLab/rsl_rl checkpoint to the Raspberry Pi ONNX package."""

import argparse
from pathlib import Path

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("task_id")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--quantization", choices=("none", "int8"))
    args = parser.parse_args()
    from steadybot.training.mjlab_pipeline.exporter import export_rsl_checkpoint

    print(export_rsl_checkpoint(args.task_id, args.checkpoint, args.output, quantization=args.quantization))


if __name__ == "__main__":
    main()
