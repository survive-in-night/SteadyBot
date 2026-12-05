"""Print total COM versus wheel axle without starting MuJoCo."""
from steadybot.analysis.balance_geometry import (
    StaticBalanceGeometryAnalyzer,
    format_balance_geometry_report,
)
from steadybot.entrypoints.paths import MODEL_XML


def main() -> None:
    report = StaticBalanceGeometryAnalyzer(MODEL_XML).analyze()
    print(format_balance_geometry_report(report))


if __name__ == '__main__':
    main()
