from pathlib import Path
import cv2
import numpy as np


DEFAULT_CAR_TEMPLATES_DIR = Path(__file__).resolve().parent / "car_templates"
DEFAULT_SINGLE_TEMPLATE_PATH = Path(__file__).resolve().parent / "car_template.jpg"

# Canonical image-space headings (+x = 0, +y = +pi/2) for the 4 oblique views
VIEW_HEADINGS_RAD = {
    "car_right": 0.0,
    "car_down": float(np.pi / 2.0),
    "car_left": float(np.pi),
    "car_up": float(-np.pi / 2.0),
}


class FloorplanMapper:
    def __init__(
        self,
        room_width_m: float,
        room_height_m: float,
        grid_res_m: float = 0.10,
        template_path: str | Path | None = None,
        templates_dir: str | Path | None = None,
        car_length_m: float = 0.24,
        match_threshold: float = 0.35,
        use_color: bool | None = None,
        search_scale: float = 1.0,
        local_search_radius_px: int = 75,
        max_search_radius_px: int = 120,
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
        self.car_hint_px = None
        self.car_hint_set = False
        self.last_rover_px = None
        self.last_rover_bbox = None
        self.last_match_score = 0.0
        self.last_matched_view = ""
        self._missed_frames = 0

        self.car_length_m = car_length_m
        self.match_threshold = match_threshold
        self.search_scale = float(np.clip(search_scale, 0.25, 1.0))
        self.local_search_radius_px = max(30, int(local_search_radius_px))
        self.max_search_radius_px = max(self.local_search_radius_px, int(max_search_radius_px))
        # Default: grayscale+contrast-gate for multi-view car, color for single custom template
        self.use_color = (template_path is not None) if use_color is None else use_color
        self.template_img = None  # Primary/single template (for compatibility)
        self._base_views = []     # List of (view_name, img, base_heading_rad, is_multi_view)
        self._template_bank = []  # List of (rotated_tpl, tpl_std, heading_rad, view_name, center_y_frac)

        if template_path is not None:
            tpl_file = Path(template_path)
            if tpl_file.exists():
                tpl_bgr = cv2.imread(str(tpl_file), cv2.IMREAD_COLOR)
                if tpl_bgr is not None:
                    self.set_template(tpl_bgr)
            return

        tdir = Path(templates_dir) if templates_dir is not None else DEFAULT_CAR_TEMPLATES_DIR
        loaded_views = []
        if tdir.is_dir():
            for view_name, heading_rad in VIEW_HEADINGS_RAD.items():
                p = tdir / f"{view_name}.jpg"
                if p.exists():
                    im = cv2.imread(str(p), cv2.IMREAD_COLOR)
                    if im is not None:
                        loaded_views.append((view_name, im, heading_rad))

        if loaded_views:
            self.set_multi_view_templates(loaded_views)
        elif DEFAULT_SINGLE_TEMPLATE_PATH.exists():
            tpl_bgr = cv2.imread(str(DEFAULT_SINGLE_TEMPLATE_PATH), cv2.IMREAD_COLOR)
            if tpl_bgr is not None:
                self.set_template(tpl_bgr)

    def _prepare_img(self, img_bgr: np.ndarray) -> np.ndarray:
        if self.use_color and img_bgr.ndim == 3:
            return img_bgr.copy()
        if img_bgr.ndim == 3:
            return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        return img_bgr.copy()

    def set_template(self, template_bgr: np.ndarray):
        """Sets a single BGR/grayscale kernel image (swept across full 360 degrees)."""
        if template_bgr is None or template_bgr.size == 0:
            return
        prepared = self._prepare_img(template_bgr)
        self.template_img = prepared
        self._base_views = [("custom", prepared, 0.0, False)]
        self._rebuild_template_bank()

    def set_multi_view_templates(self, views: list[tuple[str, np.ndarray, float]]):
        """Sets multiple oblique directional templates [(name, bgr_img, heading_rad), ...]."""
        prepared_views = []
        for name, img, heading in views:
            if img is not None and img.size > 0:
                prepared_views.append((name, self._prepare_img(img), float(heading), True))
        if not prepared_views:
            return
        self.template_img = prepared_views[0][1]
        self._base_views = prepared_views
        self._rebuild_template_bank()

    def set_car_hint(self, px_pt: tuple[float, float], frame: np.ndarray | None = None):
        """
        Records the 5th calibration click marking the car's initial pixel position,
        seeding local tracking and extracting a live appearance kernel from the frame.
        """
        hx, hy = float(px_pt[0]), float(px_pt[1])
        self.car_hint_px = (hx, hy)
        self.car_hint_set = True
        self.last_rover_px = (hx, hy)
        self._missed_frames = 0

        if self.H is not None:
            self.prev_xy = self.pixel_to_meters((hx, hy))

        if frame is not None and frame.size > 0:
            fh, fw = frame.shape[:2]
            patch_size = int(np.clip(round(self._estimate_car_px_size() * 1.2), 28, 96))
            half = patch_size // 2
            x0 = max(0, int(round(hx)) - half)
            y0 = max(0, int(round(hy)) - half)
            x1 = min(fw, x0 + patch_size)
            y1 = min(fh, y0 + patch_size)
            if x1 - x0 >= 16 and y1 - y0 >= 16:
                live_crop = self._prepare_img(frame[y0:y1, x0:x1])
                self._base_views = [v for v in self._base_views if v[0] != "car_live"]
                self._base_views.insert(0, ("car_live", live_crop, self.last_heading, False))
                self._rebuild_template_bank()

    def reset_calibration(self):
        """Clears the 4 room corners and 5th car-hint calibration state."""
        self.clicked_corners_px.clear()
        self.H = None
        self.prev_xy = None
        self.last_heading = 0.0
        self.car_hint_px = None
        self.car_hint_set = False
        self.last_rover_px = None
        self.last_rover_bbox = None
        self.last_match_score = 0.0
        self.last_matched_view = ""
        self._missed_frames = 0
        self._base_views = [v for v in self._base_views if v[0] != "car_live"]
        self._rebuild_template_bank()

    def _estimate_car_px_size(self) -> float:
        """Estimates PiCar pixel size at room center using calibrated homography."""
        if self.H is None:
            return 48.0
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
            return float(np.clip(est, 24.0, 240.0))
        except Exception:
            return 48.0

    def _rotate_template(self, img: np.ndarray, deg: float) -> np.ndarray:
        if abs(deg) < 1e-3:
            return img
        h, w = img.shape[:2]
        center = (w / 2.0, h / 2.0)
        M = cv2.getRotationMatrix2D(center, deg, 1.0)
        cos_a = abs(M[0, 0])
        sin_a = abs(M[0, 1])
        new_w = max(16, int(round(h * sin_a + w * cos_a)))
        new_h = max(16, int(round(h * cos_a + w * sin_a)))
        M[0, 2] += (new_w / 2.0) - center[0]
        M[1, 2] += (new_h / 2.0) - center[1]
        return cv2.warpAffine(
            img,
            M,
            (new_w, new_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    def _rebuild_template_bank(self):
        """Precomputes multi-scale & multi-angle kernels for fast TM_CCOEFF_NORMED matching."""
        self._template_bank = []
        if not self._base_views:
            return

        base_px = self._estimate_car_px_size()
        scale_factors = (0.75, 1.0, 1.3)

        for view_name, base_img, base_heading, is_multi_view in self._base_views:
            th, tw = base_img.shape[:2]
            max_dim = max(1.0, float(max(tw, th)))

            if view_name == "car_live":
                # Live crop is already at exact camera pixel scale
                factors = (0.9, 1.0, 1.1)
                angle_offsets = (0, 90, 180, 270)
                center_y_frac = 0.50
            elif is_multi_view:
                factors = scale_factors
                angle_offsets = (-20, 0, 20)
                center_y_frac = 0.58
            else:
                factors = scale_factors
                angle_offsets = range(0, 360, 30)
                center_y_frac = 0.50

            seen_sizes = set()
            for factor in factors:
                ref_px = max_dim if view_name == "car_live" else base_px
                target_max = int(np.clip(round(ref_px * factor), 20, 260))
                scale = target_max / max_dim
                target_w = max(16, int(round(tw * scale)))
                target_h = max(16, int(round(th * scale)))
                if (target_w, target_h) in seen_sizes:
                    continue
                seen_sizes.add((target_w, target_h))

                resized = cv2.resize(base_img, (target_w, target_h), interpolation=cv2.INTER_AREA)
                for deg in angle_offsets:
                    rot_tpl = self._rotate_template(resized, float(deg))
                    tpl_std = float(np.std(rot_tpl))
                    heading_rad = float((base_heading - np.deg2rad(deg) + np.pi) % (2 * np.pi) - np.pi)
                    self._template_bank.append((rot_tpl, tpl_std, heading_rad, view_name, center_y_frac))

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

    def get_search_window(self, frame_shape: tuple[int, ...]) -> tuple[int, int, int, int] | None:
        """Returns the active local tracking ROI (x0, y0, x1, y1) around the last car position."""
        if self.last_rover_px is None:
            return None
        fh, fw = frame_shape[:2]
        pad = min(
            self.max_search_radius_px,
            self.local_search_radius_px + self._missed_frames * 15,
        )
        lx, ly = int(round(self.last_rover_px[0])), int(round(self.last_rover_px[1]))
        return max(0, lx - pad), max(0, ly - pad), min(fw, lx + pad), min(fh, ly + pad)

    def _match_in_region(
        self,
        search_img: np.ndarray,
        offset_x: int,
        offset_y: int,
        hint_px: tuple[float, float] | None = None,
    ) -> tuple | None:
        fh, fw = search_img.shape[:2]
        scale = self.search_scale if fw >= 320 else 1.0
        if scale < 1.0:
            sw = max(32, int(round(fw * scale)))
            sh = max(32, int(round(fh * scale)))
            scaled_search = cv2.resize(search_img, (sw, sh), interpolation=cv2.INTER_AREA)
        else:
            sw, sh = fw, fh
            scaled_search = search_img

        best = None
        best_val = -1.0
        best_raw_sim = 0.0

        for tpl, _full_std, angle_rad, view_name, cy_frac in self._template_bank:
            th, tw = tpl.shape[:2]
            if scale < 1.0:
                stw = max(12, int(round(tw * scale)))
                sth = max(12, int(round(th * scale)))
                if sth > sh or stw > sw:
                    continue
                stpl = cv2.resize(tpl, (stw, sth), interpolation=cv2.INTER_AREA)
                stpl_std = float(np.std(stpl))
            else:
                stw, sth = tw, th
                if sth > sh or stw > sw:
                    continue
                stpl = tpl
                stpl_std = _full_std

            res = cv2.matchTemplate(scaled_search, stpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if not np.isfinite(max_val):
                continue

            lx, ly = int(max_loc[0]), int(max_loc[1])
            patch = scaled_search[ly:ly + sth, lx:lx + stw]
            patch_std = float(np.std(patch)) if patch.size else 0.0
            contrast_gate = min(1.0, patch_std / max(1.0, 0.50 * stpl_std)) if stpl_std > 1.0 else 1.0
            raw_sim = float(max_val) * contrast_gate

            inv_scale = 1.0 / scale
            x0 = offset_x + int(round(lx * inv_scale))
            y0 = offset_y + int(round(ly * inv_scale))
            orig_w = int(round(stw * inv_scale))
            orig_h = int(round(sth * inv_scale))

            # Mild motion-continuity bias toward previous frame position
            rank_score = raw_sim
            if hint_px is not None:
                cand_cx = x0 + orig_w * 0.5
                cand_cy = y0 + orig_h * cy_frac
                dist = float(np.hypot(cand_cx - hint_px[0], cand_cy - hint_px[1]))
                rank_score -= 0.08 * min(1.0, dist / max(1.0, float(self.max_search_radius_px)))

            if rank_score > best_val:
                best_val = rank_score
                best_raw_sim = raw_sim
                best = (best_raw_sim, x0, y0, orig_w, orig_h, angle_rad, view_name, cy_frac)

        return best

    def get_rover_poses(self, frame: np.ndarray) -> dict:
        """
        Tracks PiCar-X locally around the 5th-click car hint (or last known pose)
        so distant background objects like couches/shoes cannot hijack tracking.
        """
        if self.H is None or not self._template_bank or not self.car_hint_set or self.last_rover_px is None:
            self.last_rover_bbox = None
            self.last_match_score = 0.0
            self.last_matched_view = ""
            return {}

        tpl_is_color = self.template_img is not None and self.template_img.ndim == 3
        if tpl_is_color and frame.ndim == 3:
            search_img = frame
        else:
            search_img = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame

        roi_box = self.get_search_window(search_img.shape)
        if roi_box is None:
            return {}
        rx0, ry0, rx1, ry1 = roi_box
        match = self._match_in_region(
            search_img[ry0:ry1, rx0:rx1],
            rx0,
            ry0,
            hint_px=self.last_rover_px,
        )

        if match is None or match[0] < self.match_threshold:
            # Keep last_rover_px as the anchor so tracking stays near the car during brief blur
            self._missed_frames = min(self._missed_frames + 1, 10)
            self.last_rover_bbox = None
            self.last_match_score = float(match[0]) if match is not None else 0.0
            self.last_matched_view = ""
            return {}

        score, x0, y0, tw, th, tpl_heading, view_name, cy_frac = match
        cx_px = x0 + tw * 0.5
        cy_px = y0 + th * cy_frac

        self._missed_frames = 0
        self.last_match_score = score
        self.last_matched_view = view_name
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
