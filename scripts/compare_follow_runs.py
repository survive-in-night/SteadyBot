"""Compare matched FollowPoint first episodes as paired checkpoints become available."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def load_report(run, iteration):
    folder = run / "evaluations"
    output = folder / f"{iteration}.json"
    checkpoint = (Path(json.loads((run / "provenance.json").read_text())["source"]) if iteration < 0 else run / f"model_{iteration}.pt")
    if output.exists():
        try:
            report = json.loads(output.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            # The runner can still be writing this evaluation.
            return None
        if "target_maneuvers" in report["initial_state"]:
            return report
        output = folder / f"{iteration}.matched.json"
        if output.exists():
            return json.loads(output.read_text(encoding="utf-8"))
    if not checkpoint.exists():
        return None
    # Training launches its own evaluation every 500 iterations except zero.
    # Allow it time to finish, then recover a missing result.
    if iteration > 0 and time.time() - checkpoint.stat().st_mtime < 1800:
        return None
    folder.mkdir(exist_ok=True)
    temporary = output.with_suffix(".compare.tmp")
    with output.with_suffix(".compare.log").open("w") as stream:
        subprocess.run([sys.executable, "-m", "steadybot.entrypoints.eval_mjlab",
                        "Mjlab-FollowPoint-Flat-SteadyBot", "--checkpoint", str(checkpoint),
                        "--config", str(run/"training.json"), "--scenario-config", str(run/"scenario.json"), "--num-envs", "128", "--steps", "2200", "--seed", "742",
                        "--output", str(temporary)], stdout=stream, stderr=subprocess.STDOUT, check=True)
    temporary.replace(output)
    return json.loads(output.read_text(encoding="utf-8"))


def values(report):
    world_count = report["num_independent_worlds"]
    outcomes = report["first_episode_outcome_counts"]
    if reach := report.get("reach_point_first_episode"):
        first = reach["mean_first_entry_s_among_successes"]
        speeds = [reach.get(f"{stat}_far_approach_m_s") for stat in ("mean", "p95", "max")]
        return [str(outcomes["success"]), str(outcomes["fall"]), f"{first:.2f}" if first is not None else "—",
                f"{outcomes['success']}/{reach['entered']}", f"{reach.get('held_after_exit', '—')}/{reach['exited_after_entry']}", *[f"{v:.3f}" if v is not None else "—" for v in speeds]]
    phases = report["follow_point_first_episode"]
    result = [outcomes[key] / world_count * 100 for key in ("success", "fall", "target_lost")]
    result.extend([report["first_episode_median_distance_m"], 100 * report["first_episode_reverse_fraction"],
                   phases["start"].get("tilt_rms_deg")])
    result.append(phases["straight"].get("hip_roll_within_2deg"))
    for phase in ("turn", "burst"):
        result.append(phases[phase].get("p95_m"))
        recovery = report["follow_point_recovery"][phase]
        result.append(f'{recovery["returned_episodes"]}/{recovery["exposed_episodes"]}')
    return [f"{n:.3f}" if isinstance(n, float) else "—" if n is None else str(n) for n in result]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--after-iteration", type=int, default=-2, help="Skip milestones from before a resumed run")
    args = parser.parse_args()
    rows = []
    title = "# FollowPoint — сравнение общей награды и раздельных проходов\n\n"
    header = ("На каждом чекпойнте проверяются первые эпизоды на 128 одинаковых маршрутах. "
              "Seed 742, горизонт 2200 шагов. "
              "A — общая награда, B — два прохода на баланс и два на преследование. "
              "Для восстановления указано число вернувшихся в радиус 20 см из дошедших до манёвра. "
              "Прочерк означает отсутствие наблюдений.\n\n"
              "| Чекпойнт | Модель | Успех, % | Падение, % | Потеря цели, % | Дистанция, медиана, м | "
              "Задний ход, % | Наклон на старте, RMS, ° | Доля прямой в ±2° | Поворот, P95, м | Вернулись | Рывок, P95, м | Вернулись |\n"
              "|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    scenario = json.loads((args.control / "scenario.json").read_text(encoding="utf-8"))
    milestones = [-1, *range(499, 5000, 500)]
    if scenario.get("adaptive_reach_rewards") == "return_v4":
        milestones.insert(1, 150)
    for iteration in milestones:
        if iteration <= args.after_iteration:
            continue
        while True:
            reports = [load_report(run, iteration) for run in (args.control, args.split)]
            if all(reports):
                break
            time.sleep(45)
        a, b = reports
        if "reach_point_first_episode" in a:
            title = "# ReachPoint A/B\n\n"
            header = ("128 одинаковых стартов, seed 742. Успех требует двух секунд удержания.\n\n"
                      "| Итераций | Модель | Успехов | Падений | До входа у успешных, с | Удержались / вошли | Удержались после выезда / выехали | Сближение от 1 м, среднее, м/с | P95, м/с | Максимум, м/с |\n"
                      "|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for key in ("initial_state", "effective_overlay", "num_independent_worlds", "seed", "steps", "step_dt_s"):
            if a[key] != b[key]:
                raise ValueError(f"Unmatched {key} at {iteration}")
        if "target_maneuvers" not in a["initial_state"]:
            raise ValueError("Missing route parameters in evaluation")
        for label, report in zip(("A", "B"), reports):
            rows.append("| " + " | ".join([str(iteration+1), label, *values(report)]) + " |\n")
        status = f"Проверен чекпойнт **{iteration+1}** из **5000**.\n\n"
        if iteration == 4999:
            diffs = {outcome: 100 * (b["first_episode_outcome_counts"][outcome]
                                     - a["first_episode_outcome_counts"][outcome]) / a["num_independent_worlds"]
                     for outcome in ("fall", "success", "target_lost")}
            distance = b["first_episode_median_distance_m"] - a["first_episode_median_distance_m"]
            status += (f"Разница B относительно A на финальном чекпойнте. "
                       f"Успешные маршруты {diffs['success']:+.1f} п.п., падения {diffs['fall']:+.1f} п.п., "
                       f"потери цели {diffs['target_lost']:+.1f} п.п., медианная дистанция {distance:+.3f} м. "
                       "Для успехов лучше большее значение, для остальных трёх показателей — меньшее.\n\n")
        temporary = args.output.with_suffix(".tmp")
        temporary.write_text(title + status + header + "".join(rows), encoding="utf-8")
        os.replace(temporary, args.output)


if __name__ == "__main__":
    main()
