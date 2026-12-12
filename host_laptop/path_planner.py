import heapq
import math
import numpy as np


class ShortestPathPlanner:
    def __init__(self, mapper):
        self.mapper = mapper
        diag = math.sqrt(2.0)
        self.neighbors = [
            (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, diag), (-1, 1, diag), (1, -1, diag), (1, 1, diag),
        ]

    def astar_meters(self, start_xy: tuple[float, float], goal_xy: tuple[float, float]) -> list[tuple[float, float]]:
        """Computes the shortest obstacle-free path in meters between start_xy and goal_xy."""
        start = self.mapper.meters_to_grid(*start_xy)
        goal = self.mapper.meters_to_grid(*goal_xy)
        grid = self.mapper.occupancy_grid

        if grid[start] == 1:
            start = self._nearest_free_cell(start)
            if start is None:
                return []

        if grid[goal] == 1:
            goal = self._nearest_free_cell(goal)
            if goal is None:
                return []

        open_heap = [(0.0, start)]
        came_from = {}
        g_score = {start: 0.0}

        while open_heap:
            _, current = heapq.heappop(open_heap)
            if current == goal:
                return self._reconstruct_and_simplify(came_from, current)

            for dr, dc, cost in self.neighbors:
                nr, nc = current[0] + dr, current[1] + dc
                if not (0 <= nr < self.mapper.rows and 0 <= nc < self.mapper.cols):
                    continue
                if grid[nr, nc] == 1:
                    continue
                if dr != 0 and dc != 0 and (grid[current[0], nc] == 1 or grid[nr, current[1]] == 1):
                    continue

                tentative_g = g_score[current] + cost
                neighbor = (nr, nc)
                if tentative_g < g_score.get(neighbor, float("inf")):
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    h = np.hypot(goal[0] - nr, goal[1] - nc)
                    heapq.heappush(open_heap, (tentative_g + h, neighbor))

        return []

    def _nearest_free_cell(self, cell: tuple[int, int]) -> tuple[int, int] | None:
        free_rows, free_cols = np.where(self.mapper.occupancy_grid == 0)
        if len(free_rows) == 0:
            return None
        dists = np.hypot(free_rows - cell[0], free_cols - cell[1])
        idx = int(np.argmin(dists))
        return int(free_rows[idx]), int(free_cols[idx])

    def _reconstruct_and_simplify(self, came_from: dict, current: tuple[int, int]) -> list[tuple[float, float]]:
        cells = [current]
        while current in came_from:
            current = came_from[current]
            cells.append(current)
        cells.reverse()

        if len(cells) <= 2:
            return [self.mapper.grid_to_meters(r, c) for r, c in cells]

        simplified = [cells[0]]
        for i in range(1, len(cells) - 1):
            dr1 = cells[i][0] - cells[i - 1][0]
            dc1 = cells[i][1] - cells[i - 1][1]
            dr2 = cells[i + 1][0] - cells[i][0]
            dc2 = cells[i + 1][1] - cells[i][1]
            if (dr1, dc1) != (dr2, dc2):
                simplified.append(cells[i])
        simplified.append(cells[-1])

        return [self.mapper.grid_to_meters(r, c) for r, c in simplified]

    def generate_survey_waypoints(self, spacing_m: float = 0.60) -> list[tuple[float, float]]:
        step = max(1, int(round(spacing_m / self.mapper.res)))
        waypoints = []
        reverse = False
        for r in range(step // 2, self.mapper.rows, step):
            cols = range(step // 2, self.mapper.cols, step)
            if reverse:
                cols = reversed(list(cols))
            for c in cols:
                if self.mapper.occupancy_grid[r, c] == 0:
                    waypoints.append(self.mapper.grid_to_meters(r, c))
            reverse = not reverse
        return waypoints

    def generate_corner_survey_waypoints(
        self,
        margin_m: float = 0.35,
        include_center: bool = True,
        start_xy: tuple[float, float] | None = None,
    ) -> list[tuple[float, float]]:
        """
        Generates a compact 4-corner (+ optional center) survey loop inset by margin_m
        from the floorplan boundary, starting at the corner closest to start_xy.
        """
        mx = min(margin_m, self.mapper.width_m * 0.25)
        my = min(margin_m, self.mapper.height_m * 0.25)
        corners = [
            (mx, my),
            (self.mapper.width_m - mx, my),
            (self.mapper.width_m - mx, self.mapper.height_m - my),
            (mx, self.mapper.height_m - my),
        ]
        if start_xy is not None:
            nearest_idx = min(
                range(len(corners)),
                key=lambda i: math.hypot(corners[i][0] - start_xy[0], corners[i][1] - start_xy[1]),
            )
            corners = corners[nearest_idx:] + corners[:nearest_idx]

        candidates = list(corners)
        if include_center:
            candidates.append((self.mapper.width_m * 0.5, self.mapper.height_m * 0.5))

        waypoints = []
        for x_m, y_m in candidates:
            cell = self.mapper.meters_to_grid(x_m, y_m)
            if self.mapper.occupancy_grid[cell] == 1:
                cell = self._nearest_free_cell(cell)
                if cell is None:
                    continue
            pt = self.mapper.grid_to_meters(*cell)
            if pt not in waypoints:
                waypoints.append(pt)
        return waypoints