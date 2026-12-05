"""Compatibility launcher. Preferred command after `pip install -e .`:
    steadybot-tune
"""
try:
    from steadybot.entrypoints.auto_tune import main
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Install the project first:\n"
        "    python -m pip install -e ."
    ) from exc

if __name__ == "__main__":
    main()
