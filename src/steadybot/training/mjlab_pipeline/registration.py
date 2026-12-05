"""MJLab task registration entry point."""

from mjlab.tasks.registry import list_tasks, register_mjlab_task

from .env_cfg import make_steadybot_env_cfg
from .registry import STEADYBOT_TASKS
from .rl_cfg import make_steadybot_ppo_cfg
from .runner import SteadyBotOnPolicyRunner


def register_steadybot_tasks() -> None:
    existing = set(list_tasks())
    for definition in STEADYBOT_TASKS.values():
        if definition.task_id in existing:
            continue
        register_mjlab_task(
            task_id=definition.task_id,
            env_cfg=make_steadybot_env_cfg(definition),
            play_env_cfg=make_steadybot_env_cfg(definition, play=True),
            rl_cfg=make_steadybot_ppo_cfg(definition),
            runner_cls=SteadyBotOnPolicyRunner,
        )


register_steadybot_tasks()
