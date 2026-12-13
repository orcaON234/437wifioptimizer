import asyncio
import csv
import json
import math
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "host_laptop"))
sys.path.insert(0, str(REPO_ROOT / "picar"))


def _install_stub_modules():
    """Use real cv2/websockets when available; provide minimal stubs for headless/minimal Python."""
    try:
        import cv2  # noqa: F401
    except ImportError:
        from PIL import Image

        cv2_stub = types.ModuleType("cv2")
        aruco_stub = types.SimpleNamespace(
            DICT_4X4_50=0,
            getPredefinedDictionary=lambda d: d,
            DetectorParameters=lambda: object(),
            ArucoDetector=lambda d, p: types.SimpleNamespace(
                detectMarkers=lambda frame: (None, None, None)
            ),
        )
        cv2_stub.aruco = aruco_stub
        cv2_stub.IMREAD_COLOR = 1
        cv2_stub.COLOR_BGR2GRAY = 6
        cv2_stub.COLOR_BGR2HSV = 40
        cv2_stub.INTER_AREA = 3
        cv2_stub.INTER_LINEAR = 1
        cv2_stub.INTER_CUBIC = 2
        cv2_stub.BORDER_REPLICATE = 1
        cv2_stub.TM_CCOEFF_NORMED = 5
        cv2_stub.MORPH_OPEN = 2
        cv2_stub.MORPH_CLOSE = 3
        cv2_stub.RETR_EXTERNAL = 0
        cv2_stub.CHAIN_APPROX_SIMPLE = 2
        cv2_stub.EVENT_LBUTTONDOWN = 1
        cv2_stub.FONT_HERSHEY_SIMPLEX = 0
        cv2_stub.findHomography = lambda src, dst: (np.eye(3, dtype=np.float32), None)
        cv2_stub.perspectiveTransform = lambda pt, H: pt
        cv2_stub.imread = lambda path, flags=1: np.asarray(Image.open(path).convert("RGB"))[:, :, ::-1].copy()

        def _cvt(img, code):
            if code == 40 and img.ndim == 3:
                return img.copy()
            return np.mean(img, axis=2).astype(np.uint8) if img.ndim == 3 else img

        cv2_stub.cvtColor = _cvt
        cv2_stub.inRange = lambda src, lo, hi: (
            np.all((src >= lo) & (src <= hi), axis=2).astype(np.uint8) * 255
        )
        cv2_stub.bitwise_or = lambda a, b: np.bitwise_or(a, b)
        cv2_stub.morphologyEx = lambda src, op, k: src
        cv2_stub.findContours = lambda mask, mode, method: ([], None)
        cv2_stub.contourArea = lambda cnt: 0.0
        cv2_stub.boundingRect = lambda cnt: (0, 0, 0, 0)
        cv2_stub.resize = lambda img, dsize, interpolation=0: np.asarray(
            Image.fromarray(img).resize(dsize)
        )
        cv2_stub.getRotationMatrix2D = lambda center, angle, scale: np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32
        )
        cv2_stub.warpAffine = lambda img, M, dsize, flags=0, borderMode=0: np.asarray(
            Image.fromarray(img).resize(dsize)
        )
        cv2_stub.minAreaRect = lambda pts: ((float(pts[:, 0].mean()), float(pts[:, 1].mean())), (50.0, 50.0), 0.0)
        cv2_stub.namedWindow = lambda name: None
        cv2_stub.setMouseCallback = lambda name, cb: None
        cv2_stub.polylines = lambda *a, **k: None
        cv2_stub.circle = lambda *a, **k: None
        cv2_stub.line = lambda *a, **k: None
        cv2_stub.rectangle = lambda *a, **k: None
        cv2_stub.putText = lambda *a, **k: None
        cv2_stub.imshow = lambda *a, **k: None
        cv2_stub.waitKey = lambda ms=1: 0
        cv2_stub.destroyAllWindows = lambda: None
        cv2_stub.matchTemplate = lambda img, tpl, method: np.zeros(
            (max(1, img.shape[0] - tpl.shape[0] + 1), max(1, img.shape[1] - tpl.shape[1] + 1)),
            dtype=np.float32,
        )
        cv2_stub.minMaxLoc = lambda res: (
            float(np.min(res)),
            float(np.max(res)),
            (0, 0),
            tuple(int(v) for v in np.unravel_index(int(np.argmax(res)), res.shape)[::-1]),
        )
        sys.modules["cv2"] = cv2_stub

    if "picarx" not in sys.modules:
        picarx_stub = types.ModuleType("picarx")

        class DummyPicarx:
            def __init__(self):
                self.ultrasonic = MagicMock()
                self.ultrasonic.read.return_value = 100.0
                self.stop = MagicMock()
                self.forward = MagicMock()
                self.backward = MagicMock()
                self.set_dir_servo_angle = MagicMock()

        picarx_stub.Picarx = DummyPicarx
        sys.modules["picarx"] = picarx_stub

    if "websockets" not in sys.modules:
        ws_stub = types.ModuleType("websockets")
        ws_stub.connect = MagicMock()
        sys.modules["websockets"] = ws_stub


_install_stub_modules()

from floorplan_mapper import FloorplanMapper, RoverKalman2D  # noqa: E402
from path_planner import ShortestPathPlanner  # noqa: E402
from rssi_heatmap import WifiHeatmapOptimizer  # noqa: E402
import plot_heatmap  # noqa: E402
import host_main  # noqa: E402
import test_cv_boundary  # noqa: E402
from picar_navigator import PiCarNavigator  # noqa: E402
import picar_main  # noqa: E402
import rssi_daemon  # noqa: E402


class TestFloorplanAndPathPlanner(unittest.TestCase):
    def test_grid_conversions_and_obstacle_inflation(self):
        mapper = FloorplanMapper(4.0, 3.0, grid_res_m=0.10)
        self.assertEqual((mapper.rows, mapper.cols), (30, 40))

        with self.assertRaises(RuntimeError):
            mapper.pixel_to_meters((100.0, 100.0))

        mapper.register_obstacle_box(1.0, 1.0, 1.2, 1.2, label="table", inflate_m=0.15)
        r, c = mapper.meters_to_grid(1.1, 1.1)
        self.assertEqual(mapper.occupancy_grid[r, c], 1)
        self.assertEqual(mapper.semantic_grid[r, c], "table")

        self.assertTrue(mapper.is_in_boundary(0.0, 0.0))
        self.assertTrue(mapper.is_in_boundary(4.0, 3.0))
        self.assertFalse(mapper.is_in_boundary(-0.05, 1.5))
        self.assertFalse(mapper.is_in_boundary(2.0, 3.05))

    def test_template_matching_car_recognition(self):
        mapper = FloorplanMapper(
            3.0,
            2.8,
            grid_res_m=0.10,
            match_threshold=0.50,
            search_scale=1.0,
            use_color_fusion=False,
        )
        self.assertEqual(mapper.max_speed_m_s, 3.0)
        self.assertEqual(len(mapper._base_views), 6)
        self.assertEqual(
            {v[0] for v in mapper._base_views},
            {"car_far", "car_close", "car_right", "car_down", "car_left", "car_up"},
        )
        with patch.object(sys.modules["cv2"], "perspectiveTransform", side_effect=lambda pts, H: pts * 200.0):
            self.assertTrue(mapper.set_corners_from_pixels([(0, 0), (600, 0), (600, 560), (0, 560)]))
        self.assertEqual(len(mapper._template_bank), 60)  # (4*3*3) + (2*3*4) = 60

        # High-contrast synthetic textured frame with a distant distractor (like a couch cushion)
        frame = np.zeros((560, 600, 3), dtype=np.uint8)
        frame[80:260:2, 100:280] = 255
        frame[300:480:2, 420:580] = 255  # Far distractor region

        # Before 5th click (car_hint_set=False), must NOT lock onto random background objects
        self.assertEqual(mapper.get_rover_poses(frame), {})

        # 5th click on the car around (150, 140) adds live hint and locks local ROI
        with patch.object(sys.modules["cv2"], "perspectiveTransform", side_effect=lambda pts, H: np.array([[[0.75, 0.70]]], dtype=np.float32)):
            mapper.set_car_hint((150.0, 140.0), frame)
        self.assertTrue(mapper.car_hint_set)
        self.assertEqual(mapper._base_views[0][0], "car_live")

        # Blank frame below threshold -> returns empty pose while preserving hint anchor
        self.assertEqual(mapper.get_rover_poses(np.zeros_like(frame)), {})
        self.assertIsNone(mapper.last_rover_bbox)
        self.assertIsNotNone(mapper.last_rover_px)

        # Match inside local ROI -> detects rover; far distractor outside ROI is ignored
        def fake_match(img, tpl, method):
            res = np.zeros(
                (max(1, img.shape[0] - tpl.shape[0] + 1), max(1, img.shape[1] - tpl.shape[1] + 1)),
                dtype=np.float32,
            )
            if res.shape[0] > 40 and res.shape[1] > 40:
                res[40, 40] = 0.85
            return res

        with patch.object(sys.modules["cv2"], "matchTemplate", side_effect=fake_match):
            with patch.object(sys.modules["cv2"], "perspectiveTransform", side_effect=lambda pts, H: np.array([[[0.75, 0.70]]], dtype=np.float32)):
                poses = mapper.get_rover_poses(frame)
        self.assertIn("pi_car_1", poses)
        self.assertIsNotNone(mapper.last_rover_bbox)
        self.assertAlmostEqual(mapper.last_match_score, 0.85, places=2)
        self.assertIn(mapper.last_matched_view, {"car_live", "car_far", "car_close", "car_right", "car_down", "car_left", "car_up"})

        # Reset clears both 4 corners and 5th car hint
        mapper.reset_calibration()
        self.assertFalse(mapper.car_hint_set)
        self.assertIsNone(mapper.H)
        self.assertEqual(mapper.get_rover_poses(frame), {})

    def test_color_template_fusion_kalman_and_jump_gate(self):
        # 1. Verify Kalman filter smooths and predicts steady motion
        kf = RoverKalman2D()
        kf.initialize(100.0, 100.0)
        for step in range(1, 5):
            kf.predict(0.1)
            fx, fy = kf.update(100.0 + step * 5.0, 100.0)
        px, _ = kf.predict(0.1)
        self.assertGreater(px, fx)  # Positive vx momentum predicted

        # 2. Verify Color+Shape/Template fusion, weighted green learning, & Jump Gate using real OpenCV
        mapper = FloorplanMapper(
            3.0,
            2.8,
            match_threshold=0.38,
            max_jump_px=45.0,
            max_speed_m_s=3.0,
            color_source_weights={"far": 0.50, "close": 0.15, "click5": 0.35},
        )
        mapper.set_corners_from_pixels([(0, 0), (600, 0), (600, 560), (0, 560)])

        def make_room(car_x, car_y, draw_car=True, draw_shoe=True):
            # Warm wood-brown floor (BGR: 65, 110, 155)
            img = np.full((560, 600, 3), (65, 110, 155), dtype=np.uint8)
            if draw_shoe:
                # High-contrast black/white sneaker distractor nearby (no green!)
                img[190:225, 240:275] = (240, 240, 240)
                img[200:215, 245:270] = (20, 20, 20)
            if draw_car:
                # Flat matte green + bright blue accent roof plate
                img[car_y - 16:car_y + 16, car_x - 16:car_x + 16] = (75, 205, 80)
                img[car_y - 16:car_y - 6, car_x - 14:car_x + 14] = (220, 90, 30)
            return img

        f0 = make_room(200, 200)
        mapper.set_car_hint((200.0, 200.0), f0)
        self.assertTrue(mapper._has_learned_roof_color)
        self.assertGreater(len(mapper.accent_hsv_ranges), 0)

        # Car moves 10px -> color+shape fusion tracks car, ignores nearby shoe
        f1 = make_room(210, 205)
        poses = mapper.get_rover_poses(f1)
        self.assertIn("pi_car_1", poses)
        self.assertGreater(mapper.last_color_score, 0.5)
        self.assertLess(abs(mapper.last_rover_px[0] - 210.0), 15.0)

        # Car temporarily disappears & far-away green blip appears > max_jump_px away -> Jump Gate blocks teleport
        f_jump = make_room(210, 205, draw_car=False, draw_shoe=True)
        f_jump[260:290, 270:300] = (75, 205, 80)  # > 75px jump away
        poses_jump = mapper.get_rover_poses(f_jump)
        self.assertEqual(poses_jump, {})
        self.assertTrue(mapper.last_jump_rejected)

    def test_green_square_crop_and_cv_boundary_tester(self):
        # Verify crop_green_square_kernel isolates the green patch from wood background
        raw = np.full((200, 200, 3), (60, 100, 150), dtype=np.uint8)  # brown BGR
        raw[50:110, 60:120] = (70, 210, 90)  # green square BGR
        cropped = test_cv_boundary.crop_green_square_kernel(raw, pad_px=6)
        self.assertEqual(cropped.shape[:2], (72, 72))

        tester = test_cv_boundary.CvBoundaryTester(
            room_width_m=3.0,
            room_height_m=2.8,
            mode="square",
        )
        tester.mapper.search_scale = 1.0
        self.assertEqual(tester.mapper.template_img.shape, (332, 332, 3))
        tester.mapper.set_corners_from_pixels([(0, 0), (300, 0), (300, 280), (0, 280)])

        frame = np.zeros((320, 340, 3), dtype=np.uint8)
        frame[40:300, 40:320] = (70, 210, 90)  # Contrast across valid test regions
        tester.mapper.set_car_hint((150.0, 150.0))

        def match_at(x, y):
            def _fn(img, tpl, method):
                res = np.zeros(
                    (max(1, img.shape[0] - tpl.shape[0] + 1), max(1, img.shape[1] - tpl.shape[1] + 1)),
                    dtype=np.float32,
                )
                sx, sy = min(res.shape[1] - 1, x), min(res.shape[0] - 1, y)
                res[sy, sx] = 0.82
                return res
            return _fn

        # Inside [0..3.0] x [0..2.8]
        with patch.object(sys.modules["cv2"], "matchTemplate", side_effect=match_at(50, 50)):
            with patch.object(sys.modules["cv2"], "perspectiveTransform", side_effect=lambda pt, H: np.array([[[1.2, 1.1]]], dtype=np.float32)):
                quit_req, in_bound = tester.process_and_render(frame)
        self.assertFalse(quit_req)
        self.assertIs(in_bound, True)

        # Outside boundary (re-seeded near boundary edge)
        tester.mapper.set_car_hint((280.0, 260.0))
        with patch.object(sys.modules["cv2"], "matchTemplate", side_effect=match_at(60, 60)):
            with patch.object(sys.modules["cv2"], "perspectiveTransform", side_effect=lambda pt, H: np.array([[[3.25, 2.95]]], dtype=np.float32)):
                quit_req, in_bound = tester.process_and_render(frame)
        self.assertFalse(quit_req)
        self.assertIs(in_bound, False)

    def test_astar_routes_around_obstacle_and_prevents_corner_cutting(self):
        mapper = FloorplanMapper(2.0, 2.0, grid_res_m=0.20)
        planner = ShortestPathPlanner(mapper)

        # Vertical wall across center leaving top gap open
        mapper.occupancy_grid[2:, 5] = 1

        path = planner.astar_meters((0.3, 1.5), (1.7, 1.5))
        self.assertTrue(len(path) >= 3)
        for x, y in path:
            r, c = mapper.meters_to_grid(x, y)
            self.assertEqual(mapper.occupancy_grid[r, c], 0)

    def test_astar_goal_inside_obstacle_falls_back_and_blocked_returns_empty(self):
        mapper = FloorplanMapper(1.0, 1.0, grid_res_m=0.20)
        planner = ShortestPathPlanner(mapper)

        mapper.occupancy_grid[2, 2] = 1
        fallback_path = planner.astar_meters((0.1, 0.1), (0.5, 0.5))
        self.assertTrue(len(fallback_path) >= 1)

        # Completely blocked grid -> no valid path
        mapper.occupancy_grid[:, :] = 1
        self.assertEqual(planner.astar_meters((0.1, 0.1), (0.9, 0.9)), [])

    def test_survey_waypoints_skip_obstacles_and_serpentine(self):
        mapper = FloorplanMapper(1.8, 1.8, grid_res_m=0.10)
        mapper.occupancy_grid[:, :3] = 1
        planner = ShortestPathPlanner(mapper)
        wps = planner.generate_survey_waypoints(spacing_m=0.60)
        self.assertTrue(len(wps) > 0)
        for x, y in wps:
            r, c = mapper.meters_to_grid(x, y)
            self.assertEqual(mapper.occupancy_grid[r, c], 0)

    def test_corner_survey_waypoints_four_corners_plus_center(self):
        mapper = FloorplanMapper(3.0, 2.8, grid_res_m=0.10)
        # Default margin_m=0.35 keeps corners 0.35 m inset from boundary walls
        planner = ShortestPathPlanner(mapper)
        default_wps = planner.generate_corner_survey_waypoints(include_center=False)
        expected = [(0.35, 0.35), (2.65, 0.35), (2.65, 2.45), (0.35, 2.45)]
        self.assertEqual(len(default_wps), len(expected))
        for (ax, ay), (ex, ey) in zip(default_wps, expected):
            self.assertAlmostEqual(ax, ex, places=6)
            self.assertAlmostEqual(ay, ey, places=6)

        # Block bottom-right corner with furniture
        mapper.register_obstacle_box(2.4, 2.2, 3.0, 2.8, label="couch", inflate_m=0.0)
        wps = planner.generate_corner_survey_waypoints(margin_m=0.35, include_center=True)
        self.assertEqual(len(wps), 5)
        for x, y in wps:
            r, c = mapper.meters_to_grid(x, y)
            self.assertEqual(mapper.occupancy_grid[r, c], 0)

        # Ordering from start_xy starts at nearest corner (top-right-ish edge)
        wps_near_tr = planner.generate_corner_survey_waypoints(
            margin_m=0.35, include_center=True, start_xy=(2.9, 0.4)
        )
        self.assertEqual(len(wps_near_tr), 5)
        self.assertGreater(wps_near_tr[0][0], 2.0)
        self.assertLess(wps_near_tr[0][1], 1.0)

    def test_order_corners_clockwise_and_reverse_heading(self):
        # Counter-clockwise user clicks: TL -> BL -> BR -> TR
        ccw = [(100.0, 80.0), (90.0, 380.0), (420.0, 390.0), (410.0, 90.0)]
        ordered = FloorplanMapper.order_corners_clockwise(ccw)
        # Expected clockwise: TL, TR, BR, BL
        self.assertEqual(ordered, [(100.0, 80.0), (410.0, 90.0), (420.0, 390.0), (90.0, 380.0)])

        mapper = FloorplanMapper(3.0, 2.8, grid_res_m=0.10)
        mapper.set_corners_from_pixels([(0.0, 0.0), (0.0, 280.0), (300.0, 280.0), (300.0, 0.0)])
        mapper.set_car_hint((150.0, 140.0))
        # Verify forward mapping is un-mirrored: pixel (300, 0) maps to (3.0, 0.0)
        pt = np.array([[[300.0, 0.0]]], dtype=np.float32)
        import cv2
        world = cv2.perspectiveTransform(pt, mapper.H)[0][0]
        self.assertAlmostEqual(float(world[0]), 3.0, places=3)
        self.assertAlmostEqual(float(world[1]), 0.0, places=3)

        # Verify is_reversing keeps forward orientation instead of flipping 180 deg
        frame = np.zeros((280, 300, 3), dtype=np.uint8)
        frame[120:160, 130:170] = (60, 200, 70)
        mapper.prev_xy = (1.5, 1.4)
        mapper.last_heading = 0.0
        if not mapper._template_bank:
            mapper._template_bank = [("dummy", 1.0, 0.0, 0.0, np.zeros((16, 16, 3), dtype=np.uint8), 0.5, False)]
        with patch.object(
            mapper,
            "_match_in_region",
            return_value=(0.9, 0.9, 0.9, 80, 120, 40, 40, 0.0, "top", 0.5),
        ):
            poses_rev = mapper.get_rover_poses(frame, is_reversing=True)
        # Moving -X while reversing must preserve forward heading near 0, not ~pi
        self.assertLess(abs(poses_rev["pi_car_1"][2]), math.pi / 4)

        # Verify HostOrchestrator._plan_leg trims redundant start cell & has 30s timeout
        with tempfile.TemporaryDirectory() as tmpdir:
            orch = host_main.HostOrchestrator(heatmap_log_path=str(Path(tmpdir) / "test.csv"))
            self.assertEqual(orch.waypoint_timeout_s, 30.0)
            orch.mapper = FloorplanMapper(3.0, 2.8, grid_res_m=0.10)
            orch.planner = ShortestPathPlanner(orch.mapper)
            leg = orch._plan_leg((0.35, 0.35), (2.5, 0.35))
            self.assertTrue(len(leg) >= 1)
            self.assertGreater(math.hypot(leg[0][0] - 0.35, leg[0][1] - 0.35), 0.12)


class TestWifiHeatmapOptimizer(unittest.TestCase):
    def test_empty_samples_and_empty_dict_ignored(self):
        mapper = FloorplanMapper(2.0, 2.0, grid_res_m=0.20)
        opt = WifiHeatmapOptimizer(mapper)
        opt.add_measurement(0.5, 0.5, {})
        self.assertEqual(opt.compute_idw_heatmaps(), {})
        self.assertEqual(opt.rank_top_locations(), [])

    def test_exact_hit_feasibility_and_separation(self):
        mapper = FloorplanMapper(3.0, 3.0, grid_res_m=0.25)
        # Put a couch in the middle
        mapper.register_obstacle_box(1.2, 1.2, 1.6, 1.6, label="couch", inflate_m=0.0)
        opt = WifiHeatmapOptimizer(mapper)

        # Sample right on cell center (0.125, 0.125) near wall -> strong signal
        opt.add_measurement(0.125, 0.125, {"couch": -42.0, "desk": -48.0})
        # Open floor sample with slightly weaker signal
        opt.add_measurement(1.5, 0.8, {"couch": -55.0, "desk": -58.0})
        # Far corner weak signal
        opt.add_measurement(2.875, 2.875, {"couch": -75.0, "desk": -78.0})

        heatmaps = opt.compute_idw_heatmaps()
        self.assertIn("couch", heatmaps)
        self.assertFalse(np.isnan(heatmaps["couch"]).any())
        self.assertAlmostEqual(float(heatmaps["couch"][0, 0]), -42.0, places=2)

        top = opt.rank_top_locations(top_k=3, min_separation_m=0.75)
        self.assertEqual(len(top), 3)
        self.assertEqual(top[0]["rank"], 1)
        # Top ranked cell must not be occupied
        r0, c0 = mapper.meters_to_grid(top[0]["x_m"], top[0]["y_m"])
        self.assertEqual(mapper.occupancy_grid[r0, c0], 0)
        # Spatial separation respected
        for i in range(len(top)):
            for j in range(i + 1, len(top)):
                d = math.hypot(top[i]["x_m"] - top[j]["x_m"], top[i]["y_m"] - top[j]["y_m"])
                self.assertGreaterEqual(d, 0.75 - 1e-6)

    def test_mclp_zone_weights_interference_and_multi_ap_submodularity(self):
        mapper = FloorplanMapper(4.0, 2.0, grid_res_m=0.25)
        opt = WifiHeatmapOptimizer(mapper)

        # Left side favors desk, right side favors couch
        opt.add_measurement(0.25, 0.25, {"desk": -48.0, "couch": -82.0})
        opt.add_measurement(3.75, 0.25, {"desk": -82.0, "couch": -48.0})

        # Heavy weight on desk -> optimal spot near left wall
        desk_heavy = opt.rank_top_locations(top_k=1, zone_weights={"desk": 3.0, "couch": 0.5})
        self.assertLess(desk_heavy[0]["x_m"], 1.5)

        # Heavy interference on desk -> shifts toward couch
        interfered = opt.rank_top_locations(
            top_k=1,
            zone_weights={"desk": 1.0, "couch": 1.0},
            interference_db_by_zone={"desk": 25.0, "couch": 0.0},
        )
        self.assertGreater(interfered[0]["x_m"], 2.5)

        # 2-AP Submodular Greedy MCLP increases joint coverage significantly over 1 AP
        two_aps = opt.solve_mclp_greedy(num_aps=2, min_separation_m=1.0)
        self.assertEqual(len(two_aps), 2)
        self.assertGreater(two_aps[1]["mclp_coverage_pct"], two_aps[0]["mclp_coverage_pct"])
        self.assertGreater(two_aps[1]["mclp_coverage_pct"], 75.0)


class TestPiCarNavigatorAndRssiDaemon(unittest.TestCase):
    def test_navigator_goal_ultrasonic_forward_and_reverse(self):
        nav = PiCarNavigator(drive_speed=35, goal_tolerance_m=0.12)

        # Goal reached resets drive_dir
        self.assertTrue(nav.step_toward_waypoint((1.0, 1.0, 0.0), (1.05, 1.02)))
        nav.px.stop.assert_called()
        nav.px.set_dir_servo_angle.assert_called_with(0)
        self.assertEqual(nav.last_drive_dir, 0)

        # Ultrasonic obstacle < 20 cm stops rover
        nav.px.stop.reset_mock()
        nav.px.ultrasonic.read.return_value = 12.0
        self.assertFalse(nav.step_toward_waypoint((0.0, 0.0, 0.0), (1.0, 0.0)))
        nav.px.stop.assert_called_once()
        self.assertEqual(nav.last_drive_dir, 0)

        # Clear path ahead inside safe room -> forward
        nav.px.ultrasonic.read.return_value = 120.0
        self.assertFalse(nav.step_toward_waypoint((1.5, 1.4, 0.0), (2.4, 1.6)))
        nav.px.forward.assert_called_with(35)
        self.assertEqual(nav.last_drive_dir, 1)

        # Target behind (> 115 deg) inside safe room pauses 0.35s then reverses
        nav._last_dir_switch -= 1.0
        self.assertFalse(nav.step_toward_waypoint((1.5, 1.4, 0.0), (0.5, 1.45)))
        nav.px.stop.assert_called()
        nav._pause_until = 0.0
        self.assertFalse(nav.step_toward_waypoint((1.5, 1.4, 0.0), (0.5, 1.45)))
        nav.px.backward.assert_called_with(35)
        self.assertEqual(nav.last_drive_dir, -1)

        # Hysteresis: when already reversing, stays in reverse at 90 deg (> 85 deg)
        nav.px.backward.reset_mock()
        self.assertFalse(nav.step_toward_waypoint((1.5, 1.4, 0.0), (1.5, 2.2)))
        nav.px.backward.assert_called_with(35)
        self.assertEqual(nav.last_drive_dir, -1)

        # Default navigator tolerance increased +0.10m (0.25 -> 0.35 m) for easier tgt detection
        default_nav = PiCarNavigator()
        self.assertAlmostEqual(default_nav.tol, 0.35, places=6)
        self.assertTrue(default_nav.step_toward_waypoint((1.0, 1.0, 0.0), (1.30, 1.0)))

        # Boundary guardrail: heading into left edge reverses back into room instead of crossing boundary
        nav._last_dir_switch -= 1.0
        nav._pause_until = 0.0
        nav.px.backward.reset_mock()
        self.assertFalse(nav.step_toward_waypoint((0.10, 1.4, math.pi), (-0.30, 1.4)))
        nav.px.backward.assert_called_with(35)
        self.assertEqual(nav.last_drive_dir, -1)

    def test_poll_iw_stations_parsing_and_error(self):
        sample_iw = (
            "Station aa:bb:cc:11:22:33 (on wlan1)\n"
            "\tsignal:  \t-54 [-56, -58] dBm\n"
            "Station DE:AD:BE:EF:00:01 (on wlan1)\n"
            "\tsignal avg:\t-67 dBm\n"
        )
        with patch("subprocess.check_output", return_value=sample_iw):
            readings = rssi_daemon.poll_iw_stations("wlan1")
        self.assertEqual(readings["living_room_couch"], -54.0)
        self.assertEqual(readings["de:ad:be:ef:00:01"], -67.0)

        with patch("subprocess.check_output", side_effect=subprocess.CalledProcessError(1, "iw")):
            self.assertEqual(rssi_daemon.poll_iw_stations("wlan1"), {})


class TestAndroidPythonProtocolIntegration(unittest.TestCase):
    def test_phone_app_pc_payload_feeds_heatmap_optimizer(self):
        """Simulates receiving Android PcWebSocketClient frames & Option A RSSI telemetry."""
        mapper = FloorplanMapper(3.0, 3.0, grid_res_m=0.25)
        opt = WifiHeatmapOptimizer(mapper)

        # Simulate Android phone sending binary JPEG + Option A JSON packets
        fake_jpeg = b"\xff\xd8\xff\xe0MOCK_JPEG\xff\xd9"
        phone_packets = [
            fake_jpeg,
            json.dumps({
                "type": "rssi_telemetry",
                "timestamp": 1733700000.0,
                "source": "phone_app",
                "zone": "living_room_couch",
                "ssid": "PiCarHotspot",
                "bssid": "aa:bb:cc:11:22:33",
                "rssi_dbm": {"living_room_couch": -51},
            }),
            json.dumps({
                "type": "rssi_telemetry",
                "timestamp": 1733700001.0,
                "source": "phone_app",
                "zone": "tv_stand",
                "ssid": "PiCarHotspot",
                "bssid": "aa:bb:cc:44:55:66",
                "rssi_dbm": {"tv_stand": -62},
            }),
        ]

        received_frames = 0
        for pkt in phone_packets:
            if isinstance(pkt, (bytes, bytearray)):
                self.assertTrue(pkt.startswith(b"\xff\xd8") and pkt.endswith(b"\xff\xd9"))
                received_frames += 1
            else:
                msg = json.loads(pkt)
                if msg.get("type") == "rssi_telemetry":
                    opt.add_measurement(0.5, 0.5, msg["rssi_dbm"])

        self.assertEqual(received_frames, 1)
        ranked = opt.rank_top_locations(top_k=1)
        self.assertEqual(len(ranked), 1)
        self.assertIn("living_room_couch", ranked[0]["zone_breakdown"])
        self.assertIn("tv_stand", ranked[0]["zone_breakdown"])

    def test_picar_server_handles_android_manual_drive_and_mode(self):
        """Verifies picar_main.PiCarServer handles Android manual_drive JSON."""
        server = picar_main.PiCarServer()

        class FakeWebSocket:
            def __init__(self, messages):
                self._messages = list(messages)

            def __aiter__(self):
                return self

            async def __anext__(self):
                if not self._messages:
                    raise StopAsyncIteration
                return self._messages.pop(0)

        # In websockets, ConnectionClosed is caught; provide dummy exception class if stubbed
        if not hasattr(sys.modules["websockets"], "ConnectionClosed"):
            sys.modules["websockets"].ConnectionClosed = Exception

        ws = FakeWebSocket([
            json.dumps({"type": "manual_drive", "action": "forward", "speed": 40}),
            json.dumps({"type": "manual_drive", "action": "left", "speed": 150}),
            json.dumps({"type": "manual_drive", "action": "center"}),
            json.dumps({"type": "set_mode", "mode": "auto"}),
            json.dumps({"type": "manual_drive", "action": "forward", "speed": 35}),  # Ignored in auto
            json.dumps({"type": "emergency_stop"}),
        ])
        coro = server.ws_handler(ws)
        try:
            while True:
                coro.send(None)
        except StopIteration:
            pass

        server.nav.px.forward.assert_any_call(40)
        server.nav.px.forward.assert_any_call(100)  # Clamped from 150
        server.nav.px.set_dir_servo_angle.assert_any_call(-15)
        server.nav.px.set_dir_servo_angle.assert_any_call(0)
        self.assertEqual(server.mode, "manual")
        server.nav.px.stop.assert_called()

    def test_host_orchestrator_drives_to_optimal_spot_stops_and_terminates(self):
        """Verifies single CSV heatmap trace, top_placements var, optimal drive, and stop/terminate."""
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = str(Path(tmpdir) / "heatmap_log.csv")
            orch = host_main.HostOrchestrator(heatmap_log_path=csv_path)
            orch.mapper = FloorplanMapper(2.0, 2.0, grid_res_m=0.20)
            orch.optimizer = WifiHeatmapOptimizer(orch.mapper)
            orch.planner = ShortestPathPlanner(orch.mapper)

            sent_payloads = []

            class FakePicarWs:
                async def send(self, raw):
                    sent_payloads.append(json.loads(raw))

            orch.picar_ws = FakePicarWs()
            orch.phase = "surveying"
            orch.latest_ultrasonic_cm = 42.5
            orch.latest_poses = {"pi_car_1": (0.3, 0.3, 0.15)}
            orch._update_boundary_state(orch.latest_poses["pi_car_1"])
            self.assertTrue(orch.in_boundary)
            orch._ingest_rssi({"desk": -70.0, "couch": -70.0})

            # Leaving boundary flips in_boundary to False and skips polluting optimizer
            orch.latest_poses = {"pi_car_1": (-0.25, 0.3, 0.15)}
            orch._update_boundary_state(orch.latest_poses["pi_car_1"])
            self.assertFalse(orch.in_boundary)
            orch._ingest_rssi({"desk": -90.0, "couch": -90.0})
            self.assertEqual(len(orch.optimizer.samples), 1)

            # Re-entering boundary flips in_boundary back to True
            orch.latest_poses = {"pi_car_1": (1.7, 1.7, 0.25)}
            orch._update_boundary_state(orch.latest_poses["pi_car_1"])
            self.assertTrue(orch.in_boundary)
            orch._ingest_rssi({"desk": -46.0, "couch": -48.0})
            self.assertEqual(len(orch.optimizer.samples), 2)

            def run_coro(coro):
                try:
                    while True:
                        coro.send(None)
                except StopIteration:
                    pass

            # Complete survey -> MCLP populates top_placements and routes to optimal spot
            orch.survey_waypoints = []
            orch.active_path = []
            run_coro(orch.step_navigation_tick())

            self.assertEqual(orch.phase, "navigating_to_optimal")
            self.assertEqual(len(orch.top_placements), 3)
            self.assertIsNotNone(orch.optimal_spot)
            self.assertGreater(orch.optimal_spot["x_m"], 1.0)
            self.assertTrue(len(orch.active_path) >= 1)
            self.assertFalse(orch.should_terminate)

            # Verify single CSV file traced all ongoing samples with full MCLP fields
            with open(csv_path, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 6)
            self.assertEqual({r["zone"] for r in rows}, {"desk", "couch"})
            self.assertEqual(rows[2]["in_boundary"], "False")
            self.assertEqual(rows[2]["feasibility_label"], "out_of_boundary")
            self.assertEqual(rows[-1]["in_boundary"], "True")
            self.assertEqual(rows[-1]["ultrasonic_cm"], "42.5")
            self.assertGreater(float(rows[-1]["mclp_zone_cov_prob"]), 0.9)

            # Simulate reaching the optimal spot (active_path emptied by waypoint_reached)
            orch.active_path = []
            with (
                patch.object(plot_heatmap.cv2, "imshow") as mock_imshow,
                patch.object(plot_heatmap.cv2, "waitKey", return_value=27),
                patch.object(plot_heatmap.cv2, "destroyWindow"),
            ):
                run_coro(orch.step_navigation_tick())

            self.assertEqual(orch.phase, "completed")
            self.assertTrue(orch.should_terminate)
            self.assertIsNotNone(orch.last_heatmap_path)
            self.assertTrue(Path(orch.last_heatmap_path).is_file())
            mock_imshow.assert_called_once()
            msg_types = [p.get("type") for p in sent_payloads]
            self.assertIn("emergency_stop", msg_types)
            self.assertIn("set_mode", msg_types)

    def test_post_run_heatmap_single_zone_marks_best_mclp(self):
        """Verifies plot_heatmap renders a 2D PNG, marks #1 MCLP spot even for single-zone logs, and displays onscreen."""
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "heatmap_log.csv"
            out_png = Path(tmpdir) / "heatmap.png"
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["sample_id", "timestamp", "phase", "x_m", "y_m", "heading_rad", "in_boundary", "zone", "rssi_dbm"])
                w.writerow([1, 100.0, "surveying", 0.4, 0.4, 0.0, "True", "home_router", -42.0])
                w.writerow([2, 101.0, "surveying", 2.5, 2.3, 0.0, "True", "home_router", -68.0])

            with (
                patch.object(plot_heatmap.cv2, "imshow") as mock_imshow,
                patch.object(plot_heatmap.cv2, "waitKey", return_value=32),
                patch.object(plot_heatmap.cv2, "destroyWindow"),
            ):
                saved_path, placements = plot_heatmap.generate_post_run_heatmap(
                    csv_path=csv_path,
                    output_path=out_png,
                    width_m=3.0,
                    height_m=2.8,
                    show=True,
                )

            self.assertTrue(saved_path.is_file())
            self.assertGreater(saved_path.stat().st_size, 1000)
            self.assertGreaterEqual(len(placements), 1)
            self.assertEqual(placements[0]["rank"], 1)
            mock_imshow.assert_called_once()

    def test_emergency_stop_pauses_survey_and_g_resumes(self):
        """Verifies Emergency Stop pauses survey for manual recovery and G resumes remaining waypoints."""
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = str(Path(tmpdir) / "heatmap_log.csv")
            orch = host_main.HostOrchestrator(heatmap_log_path=csv_path)
            orch.mapper = FloorplanMapper(3.0, 2.8, grid_res_m=0.10)
            orch.planner = ShortestPathPlanner(orch.mapper)
            orch.latest_poses = {"pi_car_1": (0.4, 0.4, 0.0)}

            sent_payloads = []

            class FakePicarWs:
                async def send(self, raw):
                    sent_payloads.append(json.loads(raw))

            orch.picar_ws = FakePicarWs()

            def run_coro(coro):
                try:
                    while True:
                        coro.send(None)
                except StopIteration:
                    pass

            # Start survey and simulate completing the first corner
            run_coro(orch._start_survey(mode="corners"))
            initial_count = len(orch.survey_waypoints)
            self.assertEqual(initial_count, 5)
            orch.survey_waypoints.pop(0)
            orch.optimizer.add_measurement(0.4, 0.4, {"home_router": -45.0})
            remaining = list(orch.survey_waypoints)

            # Emergency stop pauses survey & sets manual stop on PiCar without wiping progress
            run_coro(orch._pause_survey())
            self.assertEqual(orch.phase, "paused")
            self.assertEqual(orch.paused_from_phase, "surveying")
            self.assertEqual(orch.survey_waypoints, remaining)
            self.assertEqual(len(orch.optimizer.samples), 1)
            self.assertEqual(sent_payloads[-1]["type"], "emergency_stop")

            # Pressing Space/emergency_stop again while paused keeps paused_from_phase intact
            run_coro(orch._pause_survey())
            self.assertEqual(orch.phase, "paused")
            self.assertEqual(orch.paused_from_phase, "surveying")

            # Manual repositioning back in bounds, then G (_resume_or_start_survey) resumes remaining survey
            orch.latest_poses = {"pi_car_1": (1.2, 0.5, 0.0)}
            run_coro(orch._resume_or_start_survey(mode="corners"))
            self.assertEqual(orch.phase, "surveying")
            self.assertIsNone(orch.paused_from_phase)
            self.assertEqual(orch.survey_waypoints, remaining)
            self.assertEqual(len(orch.optimizer.samples), 1)
            self.assertEqual(sent_payloads[-1], {"type": "set_mode", "mode": "auto"})

            # Next navigation tick replans toward remaining[0] from new pose
            run_coro(orch.step_navigation_tick())
            self.assertTrue(len(orch.active_path) >= 1)
            self.assertEqual(orch.active_path[-1], remaining[0])


if __name__ == "__main__":
    unittest.main()
