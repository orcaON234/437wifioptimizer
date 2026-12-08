import cv2
import numpy as np

class FloorplanMapper:
    def __init__(self, room_width_m: float, room_height_m: float, grid_res_m: float = 0.10):
        """
        room_width_m, room_height_m: Tape-measured room dimensions in meters.
        grid_res_m: Grid cell size (default 0.10m = 10cm, matching your accuracy target).
        """
        self.width_m = room_width_m
        self.height_m = room_height_m
        self.res = grid_res_m
        self.cols = int(np.ceil(room_width_m / grid_res_m))
        self.rows = int(np.ceil(room_height_m / grid_res_m))

        # Occupancy grid: 0 = free space, 1 = physical obstacle (couch, wall, TV, etc.)
        self.occupancy_grid = np.zeros((self.rows, self.cols), dtype=np.uint8)
        # Semantic labels per cell for visualization & feasibility penalties
        self.semantic_grid = np.full((self.rows, self.cols), "free", dtype=object)

        # ArUco setup (OpenCV 4.10 API)
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        parameters = cv2.aruco.DetectorParameters()
        self.detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)

        # Corner marker IDs -> real-world metric coordinates (meters)
        # Adjust IDs 0, 1, 2, 3 to match your printed floor markers
        self.corner_world_pts = {
            0: [0.0, 0.0],                   # Top-Left
            1: [room_width_m, 0.0],          # Top-Right
            2: [room_width_m, room_height_m],# Bottom-Right
            3: [0.0, room_height_m],         # Bottom-Left
        }
        self.rover_ids = {"pi_car_1": 10, "pi_car_2": 11}
        self.H = None  # 3x3 pixel-to-meter homography matrix

    def calibrate_homography(self, frame: np.ndarray) -> bool:
        """Computes pixel-to-meter homography from the 4 floor corner markers."""
        corners, ids, _ = self.detector.detectMarkers(frame)
        if ids is None:
            return False

        img_pts, world_pts = [], []
        for marker_corners, marker_id in zip(corners, ids.flatten()):
            if marker_id in self.corner_world_pts:
                center_px = marker_corners[0].mean(axis=0)
                img_pts.append(center_px)
                world_pts.append(self.corner_world_pts[marker_id])

        if len(img_pts) == 4:
            self.H, _ = cv2.findHomography(
                np.array(img_pts, dtype=np.float32),
                np.array(world_pts, dtype=np.float32),
            )
            return True
        return False

    def pixel_to_meters(self, px_pt: tuple[float, float]) -> tuple[float, float]:
        """Projects an overhead image pixel (u, v) to floor coordinates (x, y) in meters."""
        if self.H is None:
            raise RuntimeError("Homography not calibrated. Ensure all 4 corner markers are visible.")
        pt = np.array([[[px_pt[0], px_pt[1]]]], dtype=np.float32)
        world_pt = cv2.perspectiveTransform(pt, self.H)[0][0]
        return float(world_pt[0]), float(world_pt[1])

    def get_rover_poses(self, frame: np.ndarray) -> dict:
        """Returns {rover_name: (x_m, y_m, heading_rad)} for visible rovers."""
        if self.H is None:
            self.calibrate_homography(frame)
            if self.H is None:
                return {}

        corners, ids, _ = self.detector.detectMarkers(frame)
        poses = {}
        if ids is None:
            return poses

        id_to_name = {v: k for k, v in self.rover_ids.items()}
        for marker_corners, marker_id in zip(corners, ids.flatten()):
            if marker_id in id_to_name:
                pts = marker_corners[0]
                center_px = pts.mean(axis=0)
                # Top edge midpoint defines the front of the ArUco tag
                front_px = (pts[0] + pts[1]) / 2.0

                cx, cy = self.pixel_to_meters(center_px)
                fx, fy = self.pixel_to_meters(front_px)
                heading = float(np.arctan2(fy - cy, fx - cx))
                poses[id_to_name[marker_id]] = (cx, cy, heading)
        return poses

    def meters_to_grid(self, x_m: float, y_m: float) -> tuple[int, int]:
        col = int(np.clip(np.floor(x_m / self.res), 0, self.cols - 1))
        row = int(np.clip(np.floor(y_m / self.res), 0, self.rows - 1))
        return row, col

    def grid_to_meters(self, row: int, col: int) -> tuple[float, float]:
        return (col + 0.5) * self.res, (row + 0.5) * self.res

    def register_obstacle_box(self, x_min: float, y_min: float, x_max: float, y_max: float, label: str = "obstacle", inflate_m: float = 0.15):
        """
        Adds a detected obstacle (e.g., projected from Ocean's YOLO bounding boxes or manual walls)
        into the 2D occupancy grid, inflated by half the PiCar-X width (~15cm) for safe routing.
        """
        r0, c0 = self.meters_to_grid(x_min - inflate_m, y_min - inflate_m)
        r1, c1 = self.meters_to_grid(x_max + inflate_m, y_max + inflate_m)
        self.occupancy_grid[r0:r1 + 1, c0:c1 + 1] = 1
        self.semantic_grid[r0:r1 + 1, c0:c1 + 1] = label