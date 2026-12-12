import argparse
import asyncio
from pathlib import Path
import cv2
import numpy as np
import websockets

from floorplan_mapper import FloorplanMapper

DEFAULT_SQUARE_TEMPLATE = Path(__file__).resolve().parent / "green_square_template.jpg"
WINDOW_NAME = "CV Boundary Test (Green Square)"


def crop_green_square_kernel(image_bgr: np.ndarray, pad_px: int = 10) -> np.ndarray:
    """
    Finds, deskews, and crops the green square object from a raw camera/photo frame
    before using it as the similarity matching kernel.
    """
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Input image for green square crop is empty.")

    bgr = image_bgr.astype(np.int16)
    # Green dominance: G channel well above max(R, B)
    green_mask = (bgr[:, :, 1] - np.maximum(bgr[:, :, 2], bgr[:, :, 0])) > 25
    ys, xs = np.where(green_mask)
    if len(xs) < 100:
        raise ValueError("Could not locate green square pixels in source image.")

    # Estimate square tilt using minimum-area bounding rectangle
    pts = np.column_stack((xs, ys)).astype(np.float32)
    rect = cv2.minAreaRect(pts)
    angle = rect[2]
    if angle < -45.0:
        angle += 90.0
    elif angle > 45.0:
        angle -= 90.0

    cx, cy = rect[0]
    h, w = image_bgr.shape[:2]
    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    deskewed = cv2.warpAffine(image_bgr, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    dbgr = deskewed.astype(np.int16)
    dmask = (dbgr[:, :, 1] - np.maximum(dbgr[:, :, 2], dbgr[:, :, 0])) > 25
    dys, dxs = np.where(dmask)
    if len(dxs) < 100:
        dys, dxs = ys, xs
        deskewed = image_bgr

    x0 = max(0, int(dxs.min()) - pad_px)
    y0 = max(0, int(dys.min()) - pad_px)
    x1 = min(w, int(dxs.max()) + 1 + pad_px)
    y1 = min(h, int(dys.max()) + 1 + pad_px)
    return deskewed[y0:y1, x0:x1].copy()


class CvBoundaryTester:
    def __init__(
        self,
        room_width_m: float = 3.0,
        room_height_m: float = 2.8,
        object_size_m: float = 0.24,
        match_threshold: float = 0.40,
        mode: str = "car",
        template_path: Path = DEFAULT_SQUARE_TEMPLATE,
        raw_image_path: str | None = None,
    ):
        use_tpl = None if (mode == "car" and raw_image_path is None) else (
            template_path if raw_image_path is None else None
        )
        self.mapper = FloorplanMapper(
            room_width_m,
            room_height_m,
            grid_res_m=0.10,
            template_path=use_tpl,
            car_length_m=object_size_m,
            match_threshold=match_threshold,
            use_color=(mode == "square"),
        )
        if raw_image_path is not None:
            raw = cv2.imread(raw_image_path, cv2.IMREAD_COLOR)
            cropped = crop_green_square_kernel(raw)
            cv2.imwrite(str(template_path), cropped)
            self.mapper.set_template(cropped)
            print(f"Cropped green square kernel ({cropped.shape[1]}x{cropped.shape[0]}) -> {template_path}")

        self.latest_frame = None
        self.last_status = None
        self.window_ready = False

    def _on_mouse_click(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if len(self.mapper.clicked_corners_px) < 4:
            self.mapper.clicked_corners_px.append((float(x), float(y)))
            print(f"Corner {len(self.mapper.clicked_corners_px)}/4 set at ({x}, {y})")
            if len(self.mapper.clicked_corners_px) == 4 and self.latest_frame is not None:
                ok = self.mapper.calibrate_homography(self.latest_frame)
                print(
                    f"Boundary homography calibration: {'SUCCESS — now click 5th point on the car!' if ok else 'FAILED'}"
                )
        elif not self.mapper.car_hint_set:
            self.mapper.set_car_hint((float(x), float(y)), self.latest_frame)
            print(f"5/5 Object hint set at ({x}, {y}) — local tracking active!")

    def process_and_render(self, frame: np.ndarray) -> tuple[bool, bool | None]:
        """Runs CV recognition + boundary check on one frame and renders overlay. Returns (quit, in_bound)."""
        self.latest_frame = frame
        if not self.window_ready:
            cv2.namedWindow(WINDOW_NAME)
            cv2.setMouseCallback(WINDOW_NAME, self._on_mouse_click)
            self.window_ready = True

        poses = self.mapper.get_rover_poses(frame)
        pose = poses.get("pi_car_1")

        in_bound = None
        if pose is not None:
            in_bound = self.mapper.is_in_boundary(pose[0], pose[1])
            state_label = "IN_BOUNDARY" if in_bound else "OUT_OF_BOUNDARY"
        elif self.mapper.H is None:
            state_label = "CALIBRATE_4_CORNERS"
        elif not self.mapper.car_hint_set:
            state_label = "CLICK_5TH_POINT_ON_OBJECT"
        else:
            state_label = "NOT_DETECTED"

        if state_label != self.last_status:
            coords = f"({pose[0]:.2f}, {pose[1]:.2f}) m" if pose is not None else "--"
            print(f"[CV TEST] {state_label} | pos={coords} | sim={self.mapper.last_match_score:.2f}")
            self.last_status = state_label

        vis = frame.copy()
        if len(self.mapper.clicked_corners_px) == 4:
            poly = np.array(self.mapper.clicked_corners_px, dtype=np.int32)
            cv2.polylines(vis, [poly], True, (0, 255, 255), 2)
        for idx, (cx, cy) in enumerate(self.mapper.clicked_corners_px):
            cv2.circle(vis, (int(cx), int(cy)), 6, (0, 0, 255), -1)
            cv2.putText(vis, f"C{idx}", (int(cx) + 8, int(cy)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        roi_box = self.mapper.get_search_window(vis.shape)
        if roi_box is not None and self.mapper.car_hint_set:
            cv2.rectangle(vis, (roi_box[0], roi_box[1]), (roi_box[2], roi_box[3]), (255, 255, 0), 1)

        if self.mapper.last_rover_bbox is not None:
            x0, y0, x1, y1 = self.mapper.last_rover_bbox
            box_color = (0, 255, 0) if in_bound else (0, 0, 255)
            view_tag = f" ({self.mapper.last_matched_view})" if self.mapper.last_matched_view else ""
            cv2.rectangle(vis, (x0, y0), (x1, y1), box_color, 2)
            cv2.putText(
                vis,
                f"sim={self.mapper.last_match_score:.2f}{view_tag}",
                (x0, max(15, y0 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                box_color,
                2,
            )
        if self.mapper.last_rover_px is not None:
            rx, ry = int(self.mapper.last_rover_px[0]), int(self.mapper.last_rover_px[1])
            dot_color = (0, 255, 0) if in_bound else (0, 0, 255)
            cv2.circle(vis, (rx, ry), 6, dot_color, -1)
            cv2.line(vis, (rx - 10, ry), (rx + 10, ry), dot_color, 2)
            cv2.line(vis, (rx, ry - 10), (rx, ry + 10), dot_color, 2)

        jump_tag = " [JUMP_REJ]" if self.mapper.last_jump_rejected else ""
        if in_bound is True:
            banner_color = (0, 220, 0)
            banner = (
                f"IN BOUNDARY | ({pose[0]:.2f}, {pose[1]:.2f}) m | "
                f"sim={self.mapper.last_match_score:.2f} (C:{self.mapper.last_color_score:.2f} T:{self.mapper.last_template_score:.2f})"
            )
        elif in_bound is False:
            banner_color = (0, 0, 255)
            banner = (
                f"OUT OF BOUNDARY | ({pose[0]:.2f}, {pose[1]:.2f}) m | "
                f"sim={self.mapper.last_match_score:.2f} (C:{self.mapper.last_color_score:.2f} T:{self.mapper.last_template_score:.2f})"
            )
        elif self.mapper.H is None:
            banner_color = (0, 200, 255)
            banner = f"Click 4 boundary corners ({len(self.mapper.clicked_corners_px)}/4), then 5th point on object"
        elif not self.mapper.car_hint_set:
            banner_color = (0, 200, 255)
            banner = "Corners OK — Click 5th point directly on the car/object!"
        else:
            banner_color = (0, 140, 255)
            banner = f"OBJECT NOT DETECTED | max sim={self.mapper.last_match_score:.2f}{jump_tag}"

        cv2.putText(vis, banner, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, banner_color, 2)
        cv2.imshow(WINDOW_NAME, vis)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q")):
            return True, in_bound
        if key in (ord("r"), ord("R")):
            self.mapper.reset_calibration()
            print("Reset all 5 points — click 4 corners then 5th point on object.")
        elif key in (ord("h"), ord("H")):
            self.mapper.car_hint_set = False
            self.mapper.last_rover_px = None
            self.mapper.last_rover_bbox = None
            print("Object hint cleared — click directly on object to re-lock.")
        elif key in (ord("t"), ord("T")):
            roi = cv2.selectROI(WINDOW_NAME, frame, fromCenter=False, showCrosshair=True)
            rx, ry, rw, rh = [int(v) for v in roi]
            if rw >= 16 and rh >= 16:
                self.mapper.set_template(frame[ry:ry + rh, rx:rx + rw])
                print(f"Updated kernel from live ROI: {rw}x{rh}")
        return False, in_bound


async def run_phone_ws(tester: CvBoundaryTester, host: str, port: int):
    latest = {"frame": None}
    stop_event = asyncio.Event()

    async def handler(ws):
        print("Phone camera connected.")
        try:
            async for msg in ws:
                if isinstance(msg, bytes):
                    arr = np.frombuffer(msg, np.uint8)
                    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if frame is not None:
                        latest["frame"] = frame
        except websockets.ConnectionClosed:
            print("Phone camera disconnected.")

    async def ui_loop():
        while not stop_event.is_set():
            if latest["frame"] is not None:
                quit_req, _ = tester.process_and_render(latest["frame"])
                if quit_req:
                    stop_event.set()
                    break
            await asyncio.sleep(0.03)
        cv2.destroyAllWindows()

    async with websockets.serve(handler, host, port, max_size=2**22):
        print(f"CV Boundary Test listening for phone camera on ws://{host}:{port}")
        await ui_loop()


def run_webcam(tester: CvBoundaryTester, cam_id: int):
    cap = cv2.VideoCapture(cam_id)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {cam_id}")
    print(f"CV Boundary Test reading from webcam #{cam_id} (press q to quit, r to reset corners, t to re-crop)")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            quit_req, _ = tester.process_and_render(frame)
            if quit_req:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Live camera CV recognition + boundary test.")
    parser.add_argument("--mode", choices=["car", "square"], default="car", help="Use 4-view car templates or green square")
    parser.add_argument("--source", choices=["phone", "webcam"], default="phone", help="Camera source (phone WS or webcam)")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--cam-id", type=int, default=0)
    parser.add_argument("--width-m", type=float, default=3.0)
    parser.add_argument("--height-m", type=float, default=2.8)
    parser.add_argument("--size-m", type=float, default=0.24, help="Physical object size in meters (0.24 car, 0.12 square)")
    parser.add_argument("--threshold", type=float, default=0.40, help="Minimum template similarity score")
    parser.add_argument("--raw-image", default=None, help="Optional raw photo to crop green square kernel from")
    args = parser.parse_args()

    tester = CvBoundaryTester(
        room_width_m=args.width_m,
        room_height_m=args.height_m,
        object_size_m=args.size_m,
        match_threshold=args.threshold,
        mode=args.mode,
        raw_image_path=args.raw_image,
    )
    if args.source == "webcam":
        run_webcam(tester, args.cam_id)
    else:
        asyncio.run(run_phone_ws(tester, args.host, args.port))


if __name__ == "__main__":
    main()
