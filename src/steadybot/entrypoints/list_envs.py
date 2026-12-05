"""List SteadyBot tasks without importing the retired JAX training backend."""

from __future__ import annotations

from steadybot.training.mjlab_pipeline.registry import STEADYBOT_TASKS


def main() -> None:
    for task in STEADYBOT_TASKS.values():
        scenarios = ", ".join(task.scenarios)
        print(f"{task.task_id:34}  {scenarios}")


if __name__ == "__main__":
    main()
