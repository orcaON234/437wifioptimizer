import cv2
import numpy as np

class FloorplanMapper:
    def __init__(self, room_width_m: float, room_height_m: float, grid_res_m: float = 0.10):
        self.width_m = room_width_m
        self.height_m = room_height_m
        self.res = grid_res_m
        self.cols = int(np.ceil(room_width_m / grid_res_m))
        self.rows = int(np.ceil(room_height_m / grid_res_m))

        self.occupancy_grid = np.zeros((self.rows, self.cols), dtype=np.uint8)
        self.semantic_grid = np.full((self.rows, self.cols), "free", dtype=object)

        self.clicked_corners_px = []
        self.H = None
        self.prev_xy = None  # Used to estimate heading from motion vector

        # Default HSV color bounds for a bright roof patch on PiCar-X (e.g., neon green/orange tape)
        self.hsv_lower = np.array([35, 100, 100])
        self.hsv_upper = np.array([85, 255, 255])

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

    def get_rover_poses(self, frame: np.ndarray) -> dict:
        """Tracks PiCar-X via top-down color/contour centroid and derives heading from movement."""
        if self.H is None:
            return {}

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.hsv_lower, self.hsv_upper)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return {}

        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < 150:
            return {}

        M = cv2.moments(largest)
        if M["m00"] == 0:
            return {}

        cx_px = M["m10"] / M["m00"]
        cy_px = M["m01"] / M["m00"]
        x_m, y_m = self.pixel_to_meters((cx_px, cy_px))

        heading = 0.0
        if self.prev_xy is not None:
            dx, dy = x_m - self.prev_xy[0], y_m - self.prev_xy[1]
            if np.hypot(dx, dy) > 0.03:  # Update heading once car moves >3cm
                heading = float(np.arctan2(dy, dx))
        self.prev_xy = (x_m, y_m)

        return {"pi_car_1": (x_m, y_m, heading)}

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