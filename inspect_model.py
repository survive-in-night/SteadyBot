"""Compatibility launcher. Preferred command after `pip install -e .`:
    steadybot-inspect
"""
try:
    from steadybot.entrypoints.inspect_model import main
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Install the project first:\n"
        "    python -m pip install -e ."
    ) from exc

if __name__ == "__main__":
    main()
