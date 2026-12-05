"""Compatibility launcher for the static COM/axle geometry inspector."""
try:
    from steadybot.entrypoints.inspect_balance_geometry import main
except ModuleNotFoundError as exc:
    raise SystemExit(
        'Install the project first:\n    python -m pip install -e .'
    ) from exc

if __name__ == '__main__':
    main()
