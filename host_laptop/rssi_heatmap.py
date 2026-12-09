import numpy as np


class WifiHeatmapOptimizer:
    def __init__(self, mapper, idw_power: float = 2.0):
        self.mapper = mapper
        self.power = idw_power
        self.samples = []

    def add_measurement(self, x_m: float, y_m: float, rssi_by_zone: dict[str, float]):
        if rssi_by_zone:
            self.samples.append({"x": x_m, "y": y_m, "rssi": rssi_by_zone})

    def compute_idw_heatmaps(self) -> dict[str, np.ndarray]:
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
            exact_hit = dist < 1e-4
            weights = np.where(exact_hit, 1e12, 1.0 / np.maximum(dist, 1e-4) ** self.power)
            heatmaps[zone] = np.sum(weights * vals, axis=0) / np.sum(weights, axis=0)

        return heatmaps

    def _build_feasibility_penalty(self) -> np.ndarray:
        occ = self.mapper.occupancy_grid
        penalty = np.full(occ.shape, -6.0, dtype=np.float32)

        pad = np.pad(occ, 3, mode="constant", constant_values=1)
        for r in range(occ.shape[0]):
            for c in range(occ.shape[1]):
                if occ[r, c] == 1:
                    penalty[r, c] = -np.inf
                elif np.any(pad[r:r + 7, c:c + 7] == 1):
                    penalty[r, c] = 0.0
        return penalty

    def compute_zone_coverage_probs(
        self,
        heatmaps: dict[str, np.ndarray],
        target_rssi_dbm: float = -65.0,
        steepness_db: float = 4.0,
        interference_db_by_zone: dict[str, float] | None = None,
    ) -> dict[str, np.ndarray]:
        """
        Graduated MCLP coverage probability C_z(r, c) in (0, 1) per zone using a
        logistic sigmoid centered at target_rssi_dbm (with optional interference penalty).
        """
        probs = {}
        tau = max(0.5, float(steepness_db))
        for zone, hm in heatmaps.items():
            interference = 0.0
            if interference_db_by_zone and zone in interference_db_by_zone:
                interference = float(interference_db_by_zone[zone])
            effective_rssi = hm - interference
            logit = np.clip((effective_rssi - target_rssi_dbm) / tau, -40.0, 40.0)
            probs[zone] = 1.0 / (1.0 + np.exp(-logit))
        return probs

    def solve_mclp_greedy(
        self,
        num_aps: int = 1,
        target_rssi_dbm: float = -65.0,
        steepness_db: float = 4.0,
        zone_weights: dict[str, float] | None = None,
        interference_db_by_zone: dict[str, float] | None = None,
        min_separation_m: float = 0.75,
    ) -> list[dict]:
        """
        Submodular Greedy Maximal Covering Location Problem (MCLP) solver.
        - Exact global optimum over the feasible grid for K=1 router.
        - (1 - 1/e)-approximate submodular greedy selection for K>=2 APs.
        """
        heatmaps = self.compute_idw_heatmaps()
        if not heatmaps:
            return []

        zones = list(heatmaps.keys())
        weights = np.array(
            [float(zone_weights.get(z, 1.0)) if zone_weights else 1.0 for z in zones],
            dtype=np.float64,
        )
        weight_sum = float(np.sum(weights)) or 1.0

        probs_map = self.compute_zone_coverage_probs(
            heatmaps,
            target_rssi_dbm=target_rssi_dbm,
            steepness_db=steepness_db,
            interference_db_by_zone=interference_db_by_zone,
        )
        prob_stack = np.stack([probs_map[z] for z in zones], axis=0)  # (Z, R, C)
        rssi_stack = np.stack([heatmaps[z] for z in zones], axis=0)
        min_rssi = np.min(rssi_stack, axis=0)
        mean_rssi = np.mean(rssi_stack, axis=0)
        feasibility = self._build_feasibility_penalty()  # 0 wall, -6 open floor, -inf blocked

        # Normalize feasibility onto a small bounded penalty [0, -0.15] in coverage space
        feas_norm = np.where(np.isfinite(feasibility), feasibility / 40.0, -np.inf)
        # Small signal-margin tie-breaker so spots with full coverage still prefer stronger margin
        margin_tiebreak = 0.02 * np.tanh((0.7 * min_rssi + 0.3 * mean_rssi - target_rssi_dbm) / 20.0)

        uncovered_prob = np.ones(len(zones), dtype=np.float64)
        selected = []

        for _ in range(num_aps):
            # Marginal gain if placing an AP at every (r, c):
            # new_covered_z(r,c) = 1 - uncovered_z * (1 - p_z(r,c))
            # gain_z(r,c) = uncovered_z * p_z(r,c)
            marginal_gain = np.tensordot(weights * uncovered_prob, prob_stack, axes=(0, 0)) / weight_sum
            score_grid = marginal_gain + margin_tiebreak + feas_norm

            best_cell = None
            best_score = -np.inf
            for idx in np.argsort(score_grid.ravel())[::-1]:
                r, c = np.unravel_index(idx, score_grid.shape)
                score = float(score_grid[r, c])
                if not np.isfinite(score):
                    break
                x_m, y_m = self.mapper.grid_to_meters(r, c)
                if all(np.hypot(x_m - prev["x_m"], y_m - prev["y_m"]) >= min_separation_m for prev in selected):
                    best_cell = (r, c, x_m, y_m, score, float(marginal_gain[r, c]))
                    best_score = score
                    break

            if best_cell is None or not np.isfinite(best_score):
                break

            r, c, x_m, y_m, score, gain = best_cell
            uncovered_prob *= (1.0 - prob_stack[:, r, c])
            joint_cov_pct = float(np.sum(weights * (1.0 - uncovered_prob)) / weight_sum * 100.0)
            selected.append({
                "rank": len(selected) + 1,
                "x_m": round(float(x_m), 2),
                "y_m": round(float(y_m), 2),
                "score": round(score, 4),
                "mclp_coverage_pct": round(joint_cov_pct, 1),
                "marginal_gain_pct": round(gain * 100.0, 1),
                "worst_zone_dbm": round(float(min_rssi[r, c]), 1),
                "mean_dbm": round(float(mean_rssi[r, c]), 1),
                "zone_breakdown": {z: round(float(hm[r, c]), 1) for z, hm in heatmaps.items()},
            })

        return selected

    def rank_top_locations(
        self,
        top_k: int = 3,
        min_separation_m: float = 0.75,
        target_rssi_dbm: float = -65.0,
        zone_weights: dict[str, float] | None = None,
        interference_db_by_zone: dict[str, float] | None = None,
    ) -> list[dict]:
        """
        Ranks top_k single-router candidate spots using the Graduated MCLP objective
        (coverage probability weighted by zone demand, feasibility, and signal margin).
        """
        heatmaps = self.compute_idw_heatmaps()
        if not heatmaps:
            return []

        zones = list(heatmaps.keys())
        weights = np.array(
            [float(zone_weights.get(z, 1.0)) if zone_weights else 1.0 for z in zones],
            dtype=np.float64,
        )
        weight_sum = float(np.sum(weights)) or 1.0

        probs_map = self.compute_zone_coverage_probs(
            heatmaps,
            target_rssi_dbm=target_rssi_dbm,
            interference_db_by_zone=interference_db_by_zone,
        )
        prob_stack = np.stack([probs_map[z] for z in zones], axis=0)
        rssi_stack = np.stack([heatmaps[z] for z in zones], axis=0)
        min_rssi = np.min(rssi_stack, axis=0)
        mean_rssi = np.mean(rssi_stack, axis=0)
        feasibility = self._build_feasibility_penalty()

        mclp_cov = np.tensordot(weights, prob_stack, axes=(0, 0)) / weight_sum
        feas_norm = np.where(np.isfinite(feasibility), feasibility / 40.0, -np.inf)
        margin_tiebreak = 0.02 * np.tanh((0.7 * min_rssi + 0.3 * mean_rssi - target_rssi_dbm) / 20.0)
        score_grid = mclp_cov + margin_tiebreak + feas_norm

        candidates = []
        for idx in np.argsort(score_grid.ravel())[::-1]:
            r, c = np.unravel_index(idx, score_grid.shape)
            score = float(score_grid[r, c])
            if not np.isfinite(score):
                continue

            x_m, y_m = self.mapper.grid_to_meters(r, c)
            if all(np.hypot(x_m - prev["x_m"], y_m - prev["y_m"]) >= min_separation_m for prev in candidates):
                candidates.append({
                    "rank": len(candidates) + 1,
                    "x_m": round(float(x_m), 2),
                    "y_m": round(float(y_m), 2),
                    "score": round(score, 4),
                    "mclp_coverage_pct": round(float(mclp_cov[r, c]) * 100.0, 1),
                    "worst_zone_dbm": round(float(min_rssi[r, c]), 1),
                    "mean_dbm": round(float(mean_rssi[r, c]), 1),
                    "zone_breakdown": {z: round(float(hm[r, c]), 1) for z, hm in heatmaps.items()},
                })
                if len(candidates) == top_k:
                    break
        return candidates
