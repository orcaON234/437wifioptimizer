from pathlib import Path
import cv2
import numpy as np


DEFAULT_TEMPLATE_PATH = Path(__file__).resolve().parent / "car_template.jpg"


class FloorplanMapper:
    def __init__(
        self,
        room_width_m: float,
        room_height_m: float,
        grid_res_m: float = 0.10,
        template_path: str | Path | None = None,
        car_length_m: float = 0.24,
        match_threshold: float = 0.40,
    ):
        self.width_m = room_width_m
        self.height_m = room_height_m
        self.res = grid_res_m
        self.cols = int(np.ceil(room_width_m / grid_res_m))
        self.rows = int(np.ceil(room_height_m / grid_res_m))

        self.occupancy_grid = np.zeros((self.rows, self.cols), dtype=np.uint8)
        self.semantic_grid = np.full((self.rows, self.cols), "free", dtype=object)

        self.clicked_corners_px = []
        self.H = None
        self.prev_xy = None
        self.last_heading = 0.0
        self.last_rover_px = None
        self.last_rover_bbox = None
        self.last_match_score = 0.0

        self.car_length_m = car_length_m
        self.match_threshold = match_threshold
        self.template_gray = None
        self._template_bank = []  # List of (rotated_gray_tpl, angle_rad)

        tpl_file = Path(template_path) if template_path is not None else DEFAULT_TEMPLATE_PATH
        if tpl_file.exists():
            tpl_bgr = cv2.imread(str(tpl_file), cv2.IMREAD_COLOR)
            if tpl_bgr is not None:
                self.set_template(tpl_bgr)

    def set_template(self, template_bgr: np.ndarray):
        """Sets the BGR kernel/template image used for similarity matching."""
        if template_bgr is None or template_bgr.size == 0:
            return
        if template_bgr.ndim == 3:
            self.template_gray = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY)
        else:
            self.template_gray = template_bgr.copy()
        self._rebuild_template_bank()

    def _estimate_car_px_width(self) -> float:
        """Estimates PiCar pixel width at room center using calibrated homography."""
        if self.H is None:
            return 64.0
        try:
            H_inv = np.linalg.inv(self.H)
            cx_m, cy_m = self.width_m * 0.5, self.height_m * 0.5
            pts = np.array(
                [
                    [[cx_m, cy_m]],
                    [[cx_m + self.car_length_m, cy_m]],
                    [[cx_m, cy_m + self.car_length_m]],
                ],
                dtype=np.float32,
            )
            px = cv2.perspectiveTransform(pts, H_inv).reshape(-1, 2)
            dx_px = float(np.hypot(px[1, 0] - px[0, 0], px[1, 1] - px[0, 1]))
            dy_px = float(np.hypot(px[2, 0] - px[0, 0], px[2, 1] - px[0, 1]))
            est = (dx_px + dy_px) * 0.5
            return float(np.clip(est, 28.0, 220.0))
        except Exception:
            return 64.0

    def _rebuild_template_bank(self):
        """Precomputes multi-scale and rotated templates for fast TM_CCOEFF_NORMED matching."""
        self._template_bank = []
        if self.template_gray is None or self.template_gray.size == 0:
            return

        th, tw = self.template_gray.shape[:2]
        aspect = th / max(1.0, float(tw))
        base_w = self._estimate_car_px_width()

        # Cover expected metric scale plus perspective variation across room depth
        scale_widths = sorted({
            int(np.clip(round(base_w * s), 24, 260))
            for s in (0.72, 1.0, 1.35)
        })
        angles_deg = range(0, 360, 30)

        for target_w in scale_widths:
            target_h = max(16, int(round(target_w * aspect)))
            resized = cv2.resize(self.template_gray, (target_w, target_h), interpolation=cv2.INTER_AREA)
            center = (target_w / 2.0, target_h / 2.0)

            for deg in angles_deg:
                if deg == 0:
                    rot_tpl = resized
                else:
                    M = cv2.getRotationMatrix2D(center, deg, 1.0)
                    cos_a = abs(M[0, 0])
                    sin_a = abs(M[0, 1])
                    new_w = max(16, int(round(target_h * sin_a + target_w * cos_a)))
                    new_h = max(16, int(round(target_h * cos_a + target_w * sin_a)))
                    M[0, 2] += (new_w / 2.0) - center[0]
                    M[1, 2] += (new_h / 2.0) - center[1]
                    rot_tpl = cv2.warpAffine(
                        resized,
                        M,
                        (new_w, new_h),
                        flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE,
                    )
                # Store template and approximate image-space heading (0 deg = +x)
                heading_rad = float(-np.deg2rad(deg))
                self._template_bank.append((rot_tpl, heading_rad))

    def set_corners_from_pixels(self, pts_px: list[tuple[float, float]]) -> bool:
        """
        Computes homography from 4 clicked/configured pixel points ordered:
        [Top-Left, Top-Right, Bottom-Right, Bottom-Left].
        """
        if len(pts_px) != 4:
            return False
        world_pts = np.array([
            [0.0, 0.0],
            [self.width_m, 0.0],
            [self.width_m, self.height_m],
            [0.0, self.height_m],
        ], dtype=np.float32)
        self.H, _ = cv2.findHomography(np.array(pts_px, dtype=np.float32), world_pts)
        if self.H is not None:
            self._rebuild_template_bank()
        return self.H is not None

    def calibrate_homography(self, frame: np.ndarray) -> bool:
        """Uses the 4 points clicked in the OpenCV preview window."""
        return self.set_corners_from_pixels(self.clicked_corners_px)

    def pixel_to_meters(self, px_pt: tuple[float, float]) -> tuple[float, float]:
        if self.H is None:
            raise RuntimeError("Click the 4 room corners in the preview window first.")
        pt = np.array([[[px_pt[0], px_pt[1]]]], dtype=np.float32)
        world_pt = cv2.perspectiveTransform(pt, self.H)[0][0]
        return float(world_pt[0]), float(world_pt[1])

    def is_in_boundary(self, x_m: float, y_m: float) -> bool:
        """Returns True iff metric coordinates (x_m, y_m) lie inside the calibrated room rectangle."""
        return 0.0 <= x_m <= self.width_m and 0.0 <= y_m <= self.height_m

    def _match_in_region(self, search_gray: np.ndarray, offset_x: int, offset_y: int) -> tuple | None:
        fh, fw = search_gray.shape[:2]
        best = None
        best_val = -1.0

        for tpl, angle_rad in self._template_bank:
            th, tw = tpl.shape[:2]
            if th > fh or tw > fw:
                continue
            res = cv2.matchTemplate(search_gray, tpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if np.isfinite(max_val) and max_val > best_val:
                best_val = float(max_val)
                x0 = offset_x + int(max_loc[0])
                y0 = offset_y + int(max_loc[1])
                best = (best_val, x0, y0, tw, th, angle_rad)

        return best

    def get_rover_poses(self, frame: np.ndarray) -> dict:
        """Tracks PiCar-X via normalized cross-correlation kernel similarity against car_template.jpg."""
        if self.H is None or not self._template_bank:
            self.last_rover_px = None
            self.last_rover_bbox = None
            self.last_match_score = 0.0
            return {}

        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        fh, fw = frame_gray.shape[:2]

        # Fast local search around previous lock, with automatic full-frame fallback
        match = None
        if self.last_rover_px is not None:
            pad = 160
            lx, ly = int(self.last_rover_px[0]), int(self.last_rover_px[1])
            rx0 = max(0, lx - pad)
            ry0 = max(0, ly - pad)
            rx1 = min(fw, lx + pad)
            ry1 = min(fh, ly + pad)
            local = self._match_in_region(frame_gray[ry0:ry1, rx0:rx1], rx0, ry0)
            if local is not None and local[0] >= self.match_threshold:
                match = local

        if match is None:
            match = self._match_in_region(frame_gray, 0, 0)

        if match is None or match[0] < self.match_threshold:
            self.last_rover_px = None
            self.last_rover_bbox = None
            self.last_match_score = float(match[0]) if match is not None else 0.0
            return {}

        score, x0, y0, tw, th, tpl_heading = match
        cx_px = x0 + tw / 2.0
        cy_px = y0 + th / 2.0

        self.last_match_score = score
        self.last_rover_px = (float(cx_px), float(cy_px))
        self.last_rover_bbox = (x0, y0, x0 + tw, y0 + th)

        x_m, y_m = self.pixel_to_meters((cx_px, cy_px))

        if self.prev_xy is None:
            self.prev_xy = (x_m, y_m)
            self.last_heading = tpl_heading
        else:
            dx, dy = x_m - self.prev_xy[0], y_m - self.prev_xy[1]
            if np.hypot(dx, dy) > 0.03:
                self.last_heading = float(np.arctan2(dy, dx))
                self.prev_xy = (x_m, y_m)

        return {"pi_car_1": (x_m, y_m, self.last_heading)}

    def meters_to_grid(self, x_m: float, y_m: float) -> tuple[int, int]:
        col = int(np.clip(np.floor(x_m / self.res), 0, self.cols - 1))
        row = int(np.clip(np.floor(y_m / self.res), 0, self.rows - 1))
        return row, col

    def grid_to_meters(self, row: int, col: int) -> tuple[float, float]:
        return (col + 0.5) * self.res, (row + 0.5) * self.res

    def register_obstacle_box(self, x_min: float, y_min: float, x_max: float, y_max: float, label: str = "obstacle", inflate_m: float = 0.15):
        r0, c0 = self.meters_to_grid(x_min - inflate_m, y_min - inflate_m)
        r1, c1 = self.meters_to_grid(x_max + inflate_m, y_max + inflate_m)
        self.occupancy_grid[r0:r1 + 1, c0:c1 + 1] = 1
        self.semantic_grid[r0:r1 + 1, c0:c1 + 1] = label
