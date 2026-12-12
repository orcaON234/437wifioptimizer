from pathlib import Path
import time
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


class RoverKalman2D:
    """Lightweight 4-state constant-velocity Kalman filter [x, y, vx, vy] in pixel space."""

    def __init__(self, process_noise: float = 12.0, meas_noise: float = 6.0):
        self.process_noise = process_noise
        self.meas_noise = meas_noise
        self.x = np.zeros(4, dtype=np.float64)
        self.P = np.eye(4, dtype=np.float64) * 50.0
        self.initialized = False

    def reset(self):
        self.x[:] = 0.0
        self.P = np.eye(4, dtype=np.float64) * 50.0
        self.initialized = False

    def initialize(self, x_px: float, y_px: float):
        self.x = np.array([float(x_px), float(y_px), 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([9.0, 9.0, 25.0, 25.0])
        self.initialized = True

    def predict(self, dt: float) -> tuple[float, float]:
        if not self.initialized:
            return 0.0, 0.0
        dt = float(np.clip(dt, 0.01, 0.5))
        # Damped velocity keeps predictions stable when rover dwells at survey points
        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 0.85, 0.0],
                [0.0, 0.0, 0.0, 0.85],
            ],
            dtype=np.float64,
        )
        Q = np.diag([
            self.process_noise * dt,
            self.process_noise * dt,
            self.process_noise * 4.0 * dt,
            self.process_noise * 4.0 * dt,
        ])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        return float(self.x[0]), float(self.x[1])

    def update(self, meas_x: float, meas_y: float) -> tuple[float, float]:
        if not self.initialized:
            self.initialize(meas_x, meas_y)
            return float(meas_x), float(meas_y)

        H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        R = np.eye(2, dtype=np.float64) * (self.meas_noise ** 2)
        z = np.array([float(meas_x), float(meas_y)], dtype=np.float64)

        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(4, dtype=np.float64)
        self.P = (I - K @ H) @ self.P
        return float(self.x[0]), float(self.x[1])


class FloorplanMapper:
    def __init__(
        self,
        room_width_m: float,
        room_height_m: float,
        grid_res_m: float = 0.10,
        template_path: str | Path | None = None,
        templates_dir: str | Path | None = None,
        car_length_m: float = 0.24,
        match_threshold: float = 0.38,
        use_color: bool | None = None,
        search_scale: float = 1.0,
        local_search_radius_px: int = 85,
        max_search_radius_px: int = 140,
        max_speed_m_s: float = 3.0,
        max_jump_px: float = 110.0,
        use_color_fusion: bool = True,
        color_source_weights: dict[str, float] | None = None,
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
        self.last_color_score = 0.0
        self.last_template_score = 0.0
        self.last_matched_view = ""
        self.last_jump_rejected = False
        self._missed_frames = 0
        self._last_frame_time = None

        self.kalman = RoverKalman2D()
        self.car_length_m = car_length_m
        self.match_threshold = match_threshold
        self.search_scale = float(np.clip(search_scale, 0.25, 1.0))
        self.local_search_radius_px = max(30, int(local_search_radius_px))
        self.max_search_radius_px = max(self.local_search_radius_px, int(max_search_radius_px))
        self.max_speed_m_s = float(max_speed_m_s)
        self.max_jump_px = float(max_jump_px)
        self.use_color_fusion = use_color_fusion

        # Weights controlling how much far oblique, close top-view, and click-5 contribute to green bounds
        self.color_source_weights = dict(color_source_weights or {
            "far": 0.50,
            "close": 0.15,
            "click5": 0.35,
        })
        self._color_ref_images = {}  # {"far": bgr, "close": bgr}

        # Forgiving default matte-green HSV range; refined from far + close + 5th click
        self.green_hsv_lower = np.array([32, 60, 55], dtype=np.uint8)
        self.green_hsv_upper = np.array([92, 255, 255], dtype=np.uint8)
        self.accent_hsv_ranges = []  # Learned [(lower, upper), ...] for 2nd roof color cue
        self._has_learned_roof_color = False

        # Template bank uses grayscale+contrast-gate for multi-view car, color for single template
        self.use_color = (template_path is not None) if use_color is None else use_color
        self.template_img = None
        self._base_views = []
        self._template_bank = []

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
            for ref_key, fname in (("far", "car_green_far.jpg"), ("close", "car_green_close.jpg")):
                ref_path = tdir / fname
                if ref_path.exists():
                    ref_im = cv2.imread(str(ref_path), cv2.IMREAD_COLOR)
                    if ref_im is not None:
                        self._color_ref_images[ref_key] = ref_im
                        loaded_views.append((f"car_{ref_key}", ref_im, 0.0))
            for view_name, heading_rad in VIEW_HEADINGS_RAD.items():
                p = tdir / f"{view_name}.jpg"
                if p.exists():
                    im = cv2.imread(str(p), cv2.IMREAD_COLOR)
                    if im is not None:
                        loaded_views.append((view_name, im, heading_rad))

        if self._color_ref_images:
            self._learn_roof_colors(None)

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

    @staticmethod
    def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
        order = np.argsort(values)
        vals = values[order]
        w = weights[order]
        cum = np.cumsum(w)
        total = float(cum[-1])
        if total <= 0:
            return float(np.percentile(vals, q * 100.0))
        return float(np.interp(q * total, cum, vals))

    def _extract_green_hsv(self, bgr_img: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if bgr_img is None or bgr_img.ndim != 3 or bgr_img.size == 0:
            return None
        hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        sel = (h >= 28) & (h <= 95) & (s >= 45) & (v >= 40)
        if np.count_nonzero(sel) < 12:
            return None
        return h[sel].astype(np.float64), s[sel].astype(np.float64), v[sel].astype(np.float64)

    def _learn_roof_colors(self, patch_bgr: np.ndarray | None, bg_ring_bgr: np.ndarray | None = None):
        """
        Learns green HSV bounds by weighted combination of far oblique ref,
        close top ref, and the live 5th-click crop (plus optional accent color).
        """
        sources = []
        for ref_key in ("far", "close"):
            ref_img = self._color_ref_images.get(ref_key)
            w = float(self.color_source_weights.get(ref_key, 0.0))
            if ref_img is not None and w > 0.0:
                extracted = self._extract_green_hsv(ref_img)
                if extracted is not None:
                    sources.append((w, extracted))

        if patch_bgr is not None and patch_bgr.ndim == 3 and patch_bgr.size > 0:
            w_live = float(self.color_source_weights.get("click5", 0.35))
            if w_live > 0.0:
                extracted = self._extract_green_hsv(patch_bgr)
                if extracted is not None:
                    sources.append((w_live, extracted))

        if sources:
            all_h, all_s, all_v, all_w = [], [], [], []
            for src_w, (gh, gs, gv) in sources:
                per_px_w = np.full(len(gh), src_w / float(len(gh)), dtype=np.float64)
                all_h.append(gh)
                all_s.append(gs)
                all_v.append(gv)
                all_w.append(per_px_w)

            ch = np.concatenate(all_h)
            cs = np.concatenate(all_s)
            cv_arr = np.concatenate(all_v)
            cw = np.concatenate(all_w)

            h_lo = int(max(25, self._weighted_quantile(ch, cw, 0.05) - 10))
            h_hi = int(min(96, self._weighted_quantile(ch, cw, 0.95) + 10))
            s_lo = int(max(45, self._weighted_quantile(cs, cw, 0.05) * 0.72))
            v_lo = int(max(40, self._weighted_quantile(cv_arr, cw, 0.05) * 0.65))
            self.green_hsv_lower = np.array([h_lo, s_lo, v_lo], dtype=np.uint8)
            self.green_hsv_upper = np.array([h_hi, 255, 255], dtype=np.uint8)
            self._has_learned_roof_color = True
        else:
            self._has_learned_roof_color = False

        # Learn rare, highly saturated accent color from 5th-click live patch
        self.accent_hsv_ranges = []
        if patch_bgr is None or patch_bgr.ndim != 3 or patch_bgr.size == 0:
            return
        hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        accent_sel = (((h <= 12) | (h >= 100)) & (s >= 115) & (v >= 55))
        if np.count_nonzero(accent_sel) >= 12:
            ah = h[accent_sel]
            med_h = float(np.median(ah))
            s_lo = int(max(100, np.percentile(s[accent_sel], 10) * 0.75))
            v_lo = int(max(50, np.percentile(v[accent_sel], 10) * 0.7))
            lo = int(med_h - 15)
            hi = int(med_h + 15)
            candidate_ranges = []
            if lo < 0:
                candidate_ranges.append((np.array([0, s_lo, v_lo], np.uint8), np.array([hi, 255, 255], np.uint8)))
                candidate_ranges.append((np.array([180 + lo, s_lo, v_lo], np.uint8), np.array([179, 255, 255], np.uint8)))
            elif hi > 179:
                candidate_ranges.append((np.array([lo, s_lo, v_lo], np.uint8), np.array([179, 255, 255], np.uint8)))
                candidate_ranges.append((np.array([0, s_lo, v_lo], np.uint8), np.array([hi - 180, 255, 255], np.uint8)))
            else:
                candidate_ranges.append((np.array([lo, s_lo, v_lo], np.uint8), np.array([hi, 255, 255], np.uint8)))

            if bg_ring_bgr is not None and bg_ring_bgr.ndim == 3 and bg_ring_bgr.size > 0:
                bg_hsv = cv2.cvtColor(bg_ring_bgr, cv2.COLOR_BGR2HSV)
                bg_hits = np.zeros(bg_hsv.shape[:2], dtype=np.uint8)
                for r_lo, r_hi in candidate_ranges:
                    bg_hits = cv2.bitwise_or(bg_hits, cv2.inRange(bg_hsv, r_lo, r_hi))
                if (np.count_nonzero(bg_hits) / float(bg_hits.size)) > 0.08:
                    candidate_ranges = []

            self.accent_hsv_ranges = candidate_ranges

    def _compute_roof_color_mask(self, bgr_roi: np.ndarray) -> np.ndarray:
        """Returns binary mask of green + optional accent roof pixels inside bgr_roi."""
        if bgr_roi.ndim != 3:
            return np.zeros(bgr_roi.shape[:2], dtype=np.uint8)
        hsv = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.green_hsv_lower, self.green_hsv_upper)
        for lo, hi in self.accent_hsv_ranges:
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lo, hi))
        kernel = np.ones((3, 3), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        return mask

    def set_car_hint(self, px_pt: tuple[float, float], frame: np.ndarray | None = None):
        """
        Records the 5th calibration click on the car, initializes the Kalman filter,
        learns the green + accent HSV roof signature, and extracts a live kernel.
        """
        hx, hy = float(px_pt[0]), float(px_pt[1])
        self.car_hint_px = (hx, hy)
        self.car_hint_set = True
        self.last_rover_px = (hx, hy)
        self._missed_frames = 0
        self._last_frame_time = time.monotonic()
        self.last_jump_rejected = False
        self.kalman.initialize(hx, hy)

        if self.H is not None:
            self.prev_xy = self.pixel_to_meters((hx, hy))

        if frame is not None and frame.size > 0:
            fh, fw = frame.shape[:2]
            patch_size = int(np.clip(round(self._estimate_car_px_size() * 1.25), 28, 96))
            half = patch_size // 2
            x0 = max(0, int(round(hx)) - half)
            y0 = max(0, int(round(hy)) - half)
            x1 = min(fw, x0 + patch_size)
            y1 = min(fh, y0 + patch_size)
            if x1 - x0 >= 16 and y1 - y0 >= 16:
                raw_crop = frame[y0:y1, x0:x1]
                bg_y0 = max(0, y0 - patch_size)
                bg_y1 = min(fh, y1 + patch_size)
                bg_x0 = max(0, x0 - patch_size)
                bg_x1 = min(fw, x1 + patch_size)
                self._learn_roof_colors(raw_crop, frame[bg_y0:bg_y1, bg_x0:bg_x1])
                live_crop = self._prepare_img(raw_crop)
                self._base_views = [v for v in self._base_views if v[0] != "car_live"]
                self._base_views.insert(0, ("car_live", live_crop, self.last_heading, False))
                self._rebuild_template_bank()

    def reset_calibration(self):
        """Clears the 4 room corners, 5th car-hint, learned colors, and Kalman state."""
        self.clicked_corners_px.clear()
        self.H = None
        self.prev_xy = None
        self.last_heading = 0.0
        self.car_hint_px = None
        self.car_hint_set = False
        self.last_rover_px = None
        self.last_rover_bbox = None
        self.last_match_score = 0.0
        self.last_color_score = 0.0
        self.last_template_score = 0.0
        self.last_matched_view = ""
        self.last_jump_rejected = False
        self._missed_frames = 0
        self._last_frame_time = None
        self.kalman.reset()
        self.green_hsv_lower = np.array([32, 60, 55], dtype=np.uint8)
        self.green_hsv_upper = np.array([92, 255, 255], dtype=np.uint8)
        self.accent_hsv_ranges = []
        self._has_learned_roof_color = False
        if self._color_ref_images:
            self._learn_roof_colors(None)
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
                factors = (0.9, 1.0, 1.1)
                angle_offsets = (0, 90, 180, 270)
                center_y_frac = 0.50
            elif view_name in ("car_far", "car_close"):
                factors = scale_factors
                angle_offsets = (0, 90, 180, 270)
                center_y_frac = 0.55 if view_name == "car_far" else 0.50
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

    @staticmethod
    def order_corners_clockwise(pts_px: list[tuple[float, float]]) -> list[tuple[float, float]]:
        """
        Orders 4 quadrilateral corners into canonical [Top-Left, Top-Right, Bottom-Right, Bottom-Left]
        so homography H never mirrors/inverts steering regardless of click order.
        """
        pts = [(float(x), float(y)) for x, y in pts_px]
        cx = sum(p[0] for p in pts) / 4.0
        cy = sum(p[1] for p in pts) / 4.0
        # Sort clockwise in image coords (+x right, +y down)
        cw = sorted(pts, key=lambda p: float(np.arctan2(p[1] - cy, p[0] - cx)))
        # Rotate so the Top-Left corner (smallest x + y) is first
        tl_idx = min(range(4), key=lambda i: cw[i][0] + cw[i][1])
        return cw[tl_idx:] + cw[:tl_idx]

    def set_corners_from_pixels(self, pts_px: list[tuple[float, float]]) -> bool:
        """
        Computes homography from 4 clicked/configured pixel points, automatically
        ordered [Top-Left, Top-Right, Bottom-Right, Bottom-Left].
        """
        if len(pts_px) != 4:
            return False
        ordered = self.order_corners_clockwise(pts_px)
        self.clicked_corners_px = list(ordered)
        world_pts = np.array([
            [0.0, 0.0],
            [self.width_m, 0.0],
            [self.width_m, self.height_m],
            [0.0, self.height_m],
        ], dtype=np.float32)
        self.H, _ = cv2.findHomography(np.array(ordered, dtype=np.float32), world_pts)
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
        """Returns the active local tracking ROI (x0, y0, x1, y1) around the Kalman/last car pose."""
        anchor = (self.kalman.x[0], self.kalman.x[1]) if self.kalman.initialized else self.last_rover_px
        if anchor is None:
            return None
        fh, fw = frame_shape[:2]
        pad = min(
            self.max_search_radius_px,
            self.local_search_radius_px + self._missed_frames * 15,
        )
        lx, ly = int(round(anchor[0])), int(round(anchor[1]))
        return max(0, lx - pad), max(0, ly - pad), min(fw, lx + pad), min(fh, ly + pad)

    def _passes_jump_gate(self, cand_cx: float, cand_cy: float, pred_px: tuple[float, float], dt: float) -> bool:
        """Rejects sudden impossible teleports onto distant background shoes or shadows."""
        px_dist = float(np.hypot(cand_cx - pred_px[0], cand_cy - pred_px[1]))
        allowed_px = self.max_jump_px + self._missed_frames * 15.0
        if px_dist > allowed_px:
            return False

        if self.H is not None:
            cx_m, cy_m = self.pixel_to_meters((cand_cx, cand_cy))
            px_m, py_m = self.pixel_to_meters(pred_px)
            m_dist = float(np.hypot(cx_m - px_m, cy_m - py_m))
            allowed_m = max(0.25, self.max_speed_m_s * max(dt, 0.05) * (1.25 + 0.4 * self._missed_frames))
            if m_dist > allowed_m:
                return False
        return True

    def _score_color_blobs(
        self,
        roof_mask: np.ndarray,
        offset_x: int,
        offset_y: int,
        pred_px: tuple[float, float],
        dt: float,
    ) -> tuple[list[tuple], bool]:
        """Generates shape-scored candidates directly from green+accent roof contours."""
        contours, _ = cv2.findContours(roof_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        jump_rejected = False
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < 30.0:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw < 6 or bh < 6:
                continue
            aspect = max(bw, bh) / max(1.0, float(min(bw, bh)))
            if aspect > 3.5:
                continue

            x0 = offset_x + bx
            y0 = offset_y + by
            cx_px = x0 + bw * 0.5
            cy_px = y0 + bh * 0.5
            if not self._passes_jump_gate(cx_px, cy_px, pred_px, dt):
                jump_rejected = True
                continue

            fill_ratio = float(np.clip(area / max(1.0, float(bw * bh)), 0.0, 1.0))
            size_factor = float(np.clip(area / 180.0, 0.35, 1.0))
            color_score = min(1.0, fill_ratio / 0.45)
            shape_score = min(1.0, fill_ratio * size_factor * 1.15)
            fused = 0.60 * color_score + 0.40 * shape_score
            candidates.append((fused, color_score, shape_score, x0, y0, bw, bh, self.last_heading, "color_shape", 0.50))
        return candidates, jump_rejected

    def _match_in_region(
        self,
        search_img: np.ndarray,
        roof_mask: np.ndarray | None,
        offset_x: int,
        offset_y: int,
        pred_px: tuple[float, float],
        dt: float,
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

        has_roof_color = roof_mask is not None and np.count_nonzero(roof_mask) >= 20
        best = None
        best_rank = -1.0
        jump_rejected_any = False

        # 1. Color + Shape candidates (resilient to motion blur & yaw turns)
        if self.use_color_fusion and has_roof_color:
            blob_cands, blob_jump_rejected = self._score_color_blobs(
                roof_mask, offset_x, offset_y, pred_px, dt
            )
            if blob_jump_rejected:
                jump_rejected_any = True
            for cand in blob_cands:
                fused, c_score, t_score, x0, y0, tw, th, ang, vname, cy_frac = cand
                cand_cx = x0 + tw * 0.5
                cand_cy = y0 + th * cy_frac
                dist = float(np.hypot(cand_cx - pred_px[0], cand_cy - pred_px[1]))
                rank = fused - 0.06 * min(1.0, dist / max(1.0, self.max_jump_px))
                if rank > best_rank:
                    best_rank = rank
                    best = cand

        # 2. Color + Template Fusion candidates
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
            tpl_score = float(np.clip(float(max_val) * contrast_gate, 0.0, 1.0))

            inv_scale = 1.0 / scale
            x0 = offset_x + int(round(lx * inv_scale))
            y0 = offset_y + int(round(ly * inv_scale))
            orig_w = int(round(stw * inv_scale))
            orig_h = int(round(sth * inv_scale))

            cand_cx = x0 + orig_w * 0.5
            cand_cy = y0 + orig_h * cy_frac
            if not self._passes_jump_gate(cand_cx, cand_cy, pred_px, dt):
                jump_rejected_any = True
                continue

            if self.use_color_fusion and roof_mask is not None and (self._has_learned_roof_color or has_roof_color):
                rx0 = max(0, x0 - offset_x)
                ry0 = max(0, y0 - offset_y)
                rx1 = min(roof_mask.shape[1], rx0 + orig_w)
                ry1 = min(roof_mask.shape[0], ry0 + orig_h)
                box_area = max(1, (rx1 - rx0) * (ry1 - ry0))
                green_px = float(np.count_nonzero(roof_mask[ry0:ry1, rx0:rx1]))
                color_frac = green_px / float(box_area)
                color_score = min(1.0, color_frac / 0.25)
                # Fuse color presence with template correlation; suppress colorless shoes/shadows
                if has_roof_color and color_frac < 0.03:
                    fused = 0.20 * tpl_score
                else:
                    fused = 0.55 * color_score + 0.45 * tpl_score
            else:
                color_score = 0.0
                fused = tpl_score

            dist = float(np.hypot(cand_cx - pred_px[0], cand_cy - pred_px[1]))
            rank = fused - 0.06 * min(1.0, dist / max(1.0, self.max_jump_px))

            if rank > best_rank:
                best_rank = rank
                best = (fused, color_score, tpl_score, x0, y0, orig_w, orig_h, angle_rad, view_name, cy_frac)

        self.last_jump_rejected = jump_rejected_any and (best is None or best[0] < self.match_threshold)
        return best

    def get_rover_poses(self, frame: np.ndarray, is_reversing: bool = False) -> dict:
        """
        Tracks PiCar-X using Color + Shape/Template Fusion inside a Kalman-predicted
        local ROI gated by maximum physical velocity.
        """
        if self.H is None or not self._template_bank or not self.car_hint_set or self.last_rover_px is None:
            self.last_rover_bbox = None
            self.last_match_score = 0.0
            self.last_color_score = 0.0
            self.last_template_score = 0.0
            self.last_matched_view = ""
            self.last_jump_rejected = False
            return {}

        now = time.monotonic()
        dt = 0.05 if self._last_frame_time is None else float(np.clip(now - self._last_frame_time, 0.02, 0.5))
        self._last_frame_time = now

        pred_px = self.kalman.predict(dt) if self.kalman.initialized else self.last_rover_px

        tpl_is_color = self.template_img is not None and self.template_img.ndim == 3
        if tpl_is_color and frame.ndim == 3:
            search_img = frame
        else:
            search_img = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame

        roi_box = self.get_search_window(search_img.shape)
        if roi_box is None:
            return {}
        rx0, ry0, rx1, ry1 = roi_box

        roof_mask = None
        if self.use_color_fusion and frame.ndim == 3:
            roof_mask = self._compute_roof_color_mask(frame[ry0:ry1, rx0:rx1])

        match = self._match_in_region(
            search_img[ry0:ry1, rx0:rx1],
            roof_mask,
            rx0,
            ry0,
            pred_px=pred_px,
            dt=dt,
        )

        if match is None or match[0] < self.match_threshold:
            self._missed_frames = min(self._missed_frames + 1, 10)
            self.last_rover_bbox = None
            self.last_match_score = float(match[0]) if match is not None else 0.0
            self.last_color_score = float(match[1]) if match is not None else 0.0
            self.last_template_score = float(match[2]) if match is not None else 0.0
            self.last_matched_view = ""
            return {}

        score, c_score, t_score, x0, y0, tw, th, tpl_heading, view_name, cy_frac = match
        raw_cx = x0 + tw * 0.5
        raw_cy = y0 + th * cy_frac

        filt_cx, filt_cy = self.kalman.update(raw_cx, raw_cy)

        self._missed_frames = 0
        self.last_match_score = score
        self.last_color_score = c_score
        self.last_template_score = t_score
        self.last_matched_view = view_name
        self.last_rover_px = (float(filt_cx), float(filt_cy))
        self.last_rover_bbox = (x0, y0, x0 + tw, y0 + th)

        x_m, y_m = self.pixel_to_meters((filt_cx, filt_cy))

        if self.prev_xy is None:
            self.prev_xy = (x_m, y_m)
            self.last_heading = tpl_heading
        else:
            dx, dy = x_m - self.prev_xy[0], y_m - self.prev_xy[1]
            if np.hypot(dx, dy) > 0.04:
                # If reversing, displacement points opposite to the car's front
                if is_reversing:
                    self.last_heading = float(np.arctan2(-dy, -dx))
                else:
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
