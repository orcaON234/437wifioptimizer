"""Export an offline coverage map from a host survey CSV."""

import argparse
import csv
import math
from pathlib import Path

import cv2
import matplotlib
import numpy as np

from rssi_heatmap import WifiHeatmapOptimizer

matplotlib.use("Agg")
from matplotlib import pyplot as plt


class SurveyGrid:
    """Metric grid for replaying a CSV without loading camera templates."""

    res = 0.10

    def __init__(self, width_m: float, height_m: float):
        self.width_m = width_m
        self.height_m = height_m
        self.cols = math.ceil(width_m / self.res)
        self.rows = math.ceil(height_m / self.res)
        x = (np.arange(self.cols) + 0.5) * self.res
        y = (np.arange(self.rows) + 0.5) * self.res
        self.occupancy_grid = (y[:, None] > height_m) | (x[None, :] > width_m)

    def grid_to_meters(self, row: int, col: int) -> tuple[float, float]:
        return (col + 0.5) * self.res, (row + 0.5) * self.res


def load_survey(csv_path: Path, grid: SurveyGrid) -> WifiHeatmapOptimizer:
    optimizer = WifiHeatmapOptimizer(grid)
    samples = {}
    with csv_path.open(newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        required = {"sample_id", "x_m", "y_m", "zone", "rssi_dbm"}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")

        for row in reader:
            if (row.get("phase") or "surveying").strip() != "surveying":
                continue
            if (row.get("in_boundary") or "true").strip().lower() in {"false", "0"}:
                continue

            try:
                x = float(row["x_m"])
                y = float(row["y_m"])
                dbm = float(row["rssi_dbm"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid coordinates or RSSI on CSV line {reader.line_num}") from exc

            zone = (row["zone"] or "").strip()
            sample_id = (row["sample_id"] or "").strip()
            if not zone or not sample_id or not all(map(math.isfinite, (x, y, dbm))):
                raise ValueError(f"Incomplete or non-finite sample on CSV line {reader.line_num}")
            if 0 <= x <= grid.width_m and 0 <= y <= grid.height_m:
                samples.setdefault((sample_id, x, y), {})[zone] = dbm

    if not samples:
        raise ValueError("No in-bound survey measurements found. Check the CSV and room dimensions.")

    for (_, x, y), readings in samples.items():
        optimizer.add_measurement(x, y, readings)
    return optimizer


def export_heatmap(
    optimizer: WifiHeatmapOptimizer,
    output: Path,
    synthetic: bool = False,
    placements: list[dict] | None = None,
) -> list[dict]:
    grid = optimizer.mapper
    heatmaps = optimizer.compute_idw_heatmaps()
    fixed_router = set(heatmaps) == {"home_router"}
    if placements is None:
        placements = optimizer.rank_top_locations(top_k=3)
    values = [dbm for sample in optimizer.samples for dbm in sample["rssi"].values()]
    vmin, vmax = min(values), max(values)
    if vmin == vmax:
        vmin, vmax = vmin - 1, vmax + 1
    cols = min(len(heatmaps), 3)
    rows = math.ceil(len(heatmaps) / cols)

    fig, axes = plt.subplots(rows, cols, squeeze=False, figsize=(5 * cols + 1.5, 4.4 * rows + 1.2),
                             layout="constrained")
    try:
        image = None
        for ax, (zone, heatmap) in zip(axes.flat, heatmaps.items()):
            # Flip display scale (vmin <-> vmax) while keeping identical viridis color distribution
            display_heatmap = (vmin + vmax) - heatmap
            image = ax.imshow(
                display_heatmap, extent=(0, grid.cols * grid.res, grid.rows * grid.res, 0),
                origin="upper", cmap="viridis_r", vmin=vmin, vmax=vmax,
            )
            points = [(s["x"], s["y"]) for s in optimizer.samples if zone in s["rssi"]]
            if points:
                ax.scatter(*zip(*points), s=18, facecolors="white", edgecolors="#222", zorder=2)
            for spot in placements:
                is_best = spot.get("rank") == 1
                if is_best:
                    ax.scatter(
                        [spot["x_m"]], [spot["y_m"]],
                        marker="*", s=260, c="#ffbe0b", edgecolors="#111", linewidths=1.2, zorder=4,
                    )
                    ha_align = (
                        "right" if spot["x_m"] > grid.width_m * 0.72
                        else ("left" if spot["x_m"] < grid.width_m * 0.28 else "center")
                    )
                    ax.annotate(
                        f"#1 ({spot.get('mclp_coverage_pct', 0.0):.1f}% MCLP)",
                        (spot["x_m"], spot["y_m"]),
                        xytext=(0, 12),
                        textcoords="offset points",
                        ha=ha_align,
                        va="bottom",
                        fontsize=9,
                        fontweight="bold",
                        bbox={"boxstyle": "round,pad=0.25", "fc": "#ffd166", "ec": "#111", "lw": 1.2},
                        zorder=5,
                    )
                else:
                    ax.annotate(
                        f"#{spot['rank']}", (spot["x_m"], spot["y_m"]), ha="center", va="center",
                        fontsize=8,
                        bbox={"boxstyle": "circle,pad=0.22", "fc": "#e0e0e0", "ec": "#222"},
                        zorder=3,
                    )
            position = "Rover" if fixed_router else "Router"
            ax.set(title="Connected home router (2D Heatmap)" if fixed_router else zone,
                   xlabel=f"{position} x (m)", ylabel=f"{position} y (m)",
                   xlim=(0, grid.width_m), ylim=(grid.height_m, 0))
        for ax in list(axes.flat)[len(heatmaps):]:
            ax.remove()
        if image is not None:
            cbar = fig.colorbar(image, ax=fig.axes, label="Estimated RSSI (dBm)", shrink=0.85)
            cbar.ax.invert_yaxis()
        title = "Wi-Fi 2D Heatmap & Best MCLP Spot"
        if synthetic:
            title += " — synthetic data"
        best = placements[0] if placements else None
        best_line = (
            f"#1 Best MCLP: ({best['x_m']:.2f}, {best['y_m']:.2f}) m | "
            f"Cov={best.get('mclp_coverage_pct', 0.0):.1f}% | Mean={best.get('mean_dbm', 0.0):.1f} dBm\n"
            if best else ""
        )
        subtitle = best_line + "White dots: samples   •   Star #1: best MCLP probability placement"
        fig.suptitle(title + "\n" + subtitle)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=160, format="png")
    finally:
        plt.close(fig)
    return placements


def show_heatmap_window(
    image_path: Path,
    window_name: str = "Wi-Fi 2D Heatmap & Best MCLP",
    wait_ms: int = 0,
) -> bool:
    """Displays the rendered 2D heatmap PNG onscreen using OpenCV until closed or key pressed."""
    img = cv2.imread(str(image_path))
    if img is None:
        return False
    try:
        cv2.imshow(window_name, img)
        if wait_ms > 0:
            cv2.waitKey(wait_ms)
        else:
            while True:
                if cv2.waitKey(50) != -1:
                    break
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
            try:
                cv2.destroyWindow(window_name)
            except Exception:
                pass
        return True
    except Exception:
        return False


def generate_post_run_heatmap(
    csv_path: Path | str,
    output_path: Path | str = Path("snapshots/wifi_heatmap_latest.png"),
    width_m: float = 3.0,
    height_m: float = 2.8,
    placements: list[dict] | None = None,
    show: bool = True,
    wait_ms: int = 0,
    synthetic: bool = False,
) -> tuple[Path, list[dict]]:
    """Builds the 2D heatmap PNG from heatmap_log.csv, marks #1 MCLP spot, and shows it onscreen."""
    csv_p = Path(csv_path)
    out_p = Path(output_path)
    grid = SurveyGrid(width_m, height_m)
    optimizer = load_survey(csv_p, grid)
    ranked = export_heatmap(optimizer, out_p, synthetic=synthetic, placements=placements)
    if show:
        show_heatmap_window(out_p, wait_ms=wait_ms)
    return out_p, ranked


def export_trajectory(csv_path: Path, grid: SurveyGrid, output: Path, synthetic: bool) -> None:
    """Plot logged positions in time order and flag out-of-bound estimates."""
    with csv_path.open(newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        required = {"sample_id", "timestamp", "phase", "x_m", "y_m", "in_boundary"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("Trajectory requires sample_id, timestamp, phase, x_m, y_m and in_boundary")
        points = {}
        for row in reader:
            if row["phase"] not in {"surveying", "navigating_to_optimal"}:
                continue
            timestamp, x, y = (float(row[k]) for k in ("timestamp", "x_m", "y_m"))
            if not all(map(math.isfinite, (timestamp, x, y))):
                raise ValueError(f"Non-finite trajectory data on line {reader.line_num}")
            in_bound = (row["in_boundary"].lower() == "true" and
                        0 <= x <= grid.width_m and 0 <= y <= grid.height_m)
            points[(row["sample_id"], timestamp, x, y)] = (timestamp, x, y, row["phase"], in_bound)
    if not points:
        raise ValueError("No trajectory points found")

    ordered = sorted(points.values(), key=lambda point: point[0])
    xy = np.array([(p[1], p[2]) for p in ordered])
    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    try:
        ax.add_patch(plt.Rectangle((0, 0), grid.width_m, grid.height_m,
                                  fill=False, linestyle="--", edgecolor="#555",
                                  linewidth=1.5, label="Calibrated boundary"))
        ax.plot(xy[:, 0], xy[:, 1], color="#78909c", linewidth=0.8, alpha=0.65, zorder=1)
        for phase, label, color in (("surveying", "Surveying", "#1565c0"),
                                    ("navigating_to_optimal", "Navigating to candidate", "#00897b")):
            mask = [p[3] == phase and p[4] for p in ordered]
            if any(mask):
                ax.scatter(*xy[mask].T, s=15, color=color, label=label, zorder=2)
        outside = [not p[4] for p in ordered]
        if any(outside):
            ax.scatter(*xy[outside].T, s=20, color="#d84315", marker="x",
                       label="Outside boundary", zorder=3)
        ax.scatter(*xy[0], marker="o", s=85, facecolors="none", edgecolors="black", label="Start")
        ax.scatter(*xy[-1], marker="s", s=85, facecolors="none", edgecolors="black", label="Last logged position")
        ax.set(xlabel="Rover x (m)", ylabel="Rover y (m)", aspect="equal")
        ax.invert_yaxis()
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
        fig.suptitle("Logged rover trajectory" + (" — synthetic data" if synthetic else "")
                     + "\nPosition estimates; line connects successive records")
        fig.savefig(output, dpi=180, format="png")
    finally:
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Survey CSV exported by the host laptop")
    parser.add_argument("--output", type=Path, default=Path("wifi_heatmap.png"))
    parser.add_argument("--width", type=float, default=3.0, help="Calibrated room width in meters")
    parser.add_argument("--height", type=float, default=2.8, help="Calibrated room height in meters")
    parser.add_argument("--synthetic", action="store_true", help="Label the plot as synthetic data")
    parser.add_argument("--trajectory-output", type=Path, help="Optional trajectory PNG")
    parser.add_argument("--no-show", action="store_true", help="Save PNG without opening onscreen window")
    args = parser.parse_args()

    if any(not math.isfinite(dim) or dim < SurveyGrid.res for dim in (args.width, args.height)):
        parser.error("room dimensions must be finite and at least 0.10 m")
    if args.output.suffix.lower() != ".png" or args.output.resolve() == args.csv.resolve():
        parser.error("output must be a separate .png file")
    if args.trajectory_output and (args.trajectory_output.suffix.lower() != ".png" or
            args.trajectory_output.resolve() in {args.output.resolve(), args.csv.resolve()}):
        parser.error("trajectory output must be a separate .png file")

    try:
        grid = SurveyGrid(args.width, args.height)
        generate_post_run_heatmap(
            args.csv,
            output_path=args.output,
            width_m=args.width,
            height_m=args.height,
            show=not args.no_show,
            synthetic=args.synthetic,
        )
        if args.trajectory_output:
            export_trajectory(args.csv, grid, args.trajectory_output, args.synthetic)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
