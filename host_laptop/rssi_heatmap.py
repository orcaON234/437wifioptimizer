import numpy as np

class WifiHeatmapOptimizer:
    def __init__(self, mapper, idw_power: float = 2.0):
        self.mapper = mapper
        self.power = idw_power
        # List of dicts: {"x": float, "y": float, "rssi": {"couch": -52.0, "desk": -65.0, ...}}
        self.samples = []

    def add_measurement(self, x_m: float, y_m: float, rssi_by_zone: dict[str, float]):
        if rssi_by_zone:
            self.samples.append({"x": x_m, "y": y_m, "rssi": rssi_by_zone})

    def compute_idw_heatmaps(self) -> dict[str, np.ndarray]:
        """Generates a continuous 2D RSSI grid (rows x cols) per stationary usage zone."""
        if not self.samples:
            return {}

        zones = sorted({z for s in self.samples for z in s["rssi"].keys()})
        grid_y, grid_x = np.mgrid[0:self.mapper.rows, 0:self.mapper.cols]
        cell_x = (grid_x + 0.5) * self.mapper.res
        cell_y = (grid_y + 0.5) * self.mapper.res

        heatmaps = {}
        for zone in zones:
            pts_x, pts_y, vals = [], [], []
            for s in self.samples:
                if zone in s["rssi"]:
                    pts_x.append(s["x"])
                    pts_y.append(s["y"])
                    vals.append(s["rssi"][zone])

            pts_x = np.array(pts_x)[:, None, None]
            pts_y = np.array(pts_y)[:, None, None]
            vals = np.array(vals)[:, None, None]

            dist = np.hypot(cell_x[None, :, :] - pts_x, cell_y[None, :, :] - pts_y)
            # Avoid division by zero when grid center coincides with a sample point
            exact_hit = dist < 1e-4
            weights = np.where(exact_hit, 1e12, 1.0 / np.maximum(dist, 1e-4) ** self.power)
            heatmaps[zone] = np.sum(weights * vals, axis=0) / np.sum(weights, axis=0)

        return heatmaps

    def _build_feasibility_penalty(self) -> np.ndarray:
        """
        Implements Module 3 visual feasibility mask:
        - Occupied cells (inside furniture/walls) = -inf (infeasible)
        - Cells adjacent to walls/tables/consoles = 0.0 dB penalty (ideal router shelf/wall spots)
        - Open middle-of-floor walking lanes = -6.0 dB trip-hazard penalty
        """
        occ = self.mapper.occupancy_grid
        penalty = np.full(occ.shape, -6.0, dtype=np.float32)

        # Find free cells within ~30cm (3 grid cells) of a wall or furniture edge
        pad = np.pad(occ, 3, mode="constant", constant_values=1)  # room borders count as walls
        for r in range(occ.shape[0]):
            for c in range(occ.shape[1]):
                if occ[r, c] == 1:
                    penalty[r, c] = -np.inf
                elif np.any(pad[r:r + 7, c:c + 7] == 1):
                    penalty[r, c] = 0.0  # Near wall or table edge: practical placement
        return penalty

    def rank_top_locations(self, top_k: int = 3, min_separation_m: float = 0.75) -> list[dict]:
        """
        Scores every candidate (x, y) by maximizing the worst-case (minimum) zone RSSI
        plus mean coverage uniformity, adjusted by physical placement feasibility.
        """
        heatmaps = self.compute_idw_heatmaps()
        if not heatmaps:
            return []

        stack = np.stack(list(heatmaps.values()), axis=0)  # (num_zones, rows, cols)
        min_rssi = np.min(stack, axis=0)   # Bottleneck zone signal
        mean_rssi = np.mean(stack, axis=0) # Overall coverage
        feasibility = self._build_feasibility_penalty()

        # Combined objective: 70% worst-case dead-zone lift + 30% average signal + feasibility
        score_grid = 0.7 * min_rssi + 0.3 * mean_rssi + feasibility

        candidates = []
        flat_indices = np.argsort(score_grid.ravel())[::-1]
        for idx in flat_indices:
            r, c = np.unravel_index(idx, score_grid.shape)
            score = float(score_grid[r, c])
            if np.isneginf(score):
                break

            x_m, y_m = self.mapper.grid_to_meters(r, c)
            # Enforce spatial separation so top 3 spots aren't adjacent 10cm pixels
            if all(np.hypot(x_m - prev["x_m"], y_m - prev["y_m"]) >= min_separation_m for prev in candidates):
                candidates.append({
                    "rank": len(candidates) + 1,
                    "x_m": round(x_m, 2),
                    "y_m": round(y_m, 2),
                    "score": round(score, 2),
                    "worst_zone_dbm": round(float(min_rssi[r, c]), 1),
                    "mean_dbm": round(float(mean_rssi[r, c]), 1),
                    "zone_breakdown": {z: round(float(hm[r, c]), 1) for z, hm in heatmaps.items()},
                })
                if len(candidates) == top_k:
                    break
        return candidates