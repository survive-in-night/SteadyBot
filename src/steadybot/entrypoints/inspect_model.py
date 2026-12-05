"""CLI entrypoint that prints MJCF joints, actuators, sensors and bodies."""
from steadybot.entrypoints.paths import MODEL_XML
from steadybot.infrastructure.mujoco.inspector import MujocoModelInspector


def main() -> None:
    MujocoModelInspector(MODEL_XML).print_report()


if __name__ == "__main__":
    main()
