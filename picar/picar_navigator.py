import math
from picarx import Picarx


class PiCarNavigator:
    def __init__(
        self,
        drive_speed: int = 35,
        goal_tolerance_m: float = 0.25,
        room_width_m: float = 3.0,
        room_height_m: float = 2.8,
        boundary_margin_m: float = 0.20,
    ):
        self.px = Picarx()
        self.speed = drive_speed
        self.tol = goal_tolerance_m
        self.room_width_m = room_width_m
        self.room_height_m = room_height_m
        self.boundary_margin_m = boundary_margin_m
        self.last_drive_dir = 0  # 1 = forward, -1 = backward, 0 = stopped
        self.px.set_dir_servo_angle(0)

    @staticmethod
    def _wrap_angle(angle_rad: float) -> float:
        return (angle_rad + math.pi) % (2 * math.pi) - math.pi

    def _in_safe_box(self, x: float, y: float) -> bool:
        m = self.boundary_margin_m
        return (m <= x <= self.room_width_m - m) and (m <= y <= self.room_height_m - m)

    def _dist_outside_box(self, x: float, y: float) -> float:
        m = self.boundary_margin_m
        dx = max(0.0, m - x, x - (self.room_width_m - m))
        dy = max(0.0, m - y, y - (self.room_height_m - m))
        return math.hypot(dx, dy)

    def step_toward_waypoint(
        self,
        current_pose: tuple[float, float, float],
        target_xy: tuple[float, float],
        ultrasonic_cm: float | None = None,
    ) -> bool:
        """
        Executes one control tick toward target_xy using Ackermann steering on PiCar-X.
        Reverses instead of U-turning when the target is behind the car, and stays inside room bounds.
        """
        cx, cy, heading = current_pose
        tx, ty = target_xy
        dist = math.hypot(tx - cx, ty - cy)

        if dist <= self.tol:
            self.stop()
            return True

        if ultrasonic_cm is None:
            ultrasonic_cm = self.px.ultrasonic.read()

        if 0 < ultrasonic_cm < 20:
            self.last_drive_dir = 0
            self.px.stop()
            return False

        desired_heading = math.atan2(ty - cy, tx - cx)
        heading_error = self._wrap_angle(desired_heading - heading)

        # 1. Choose forward vs. reverse with hysteresis so it reverses instead of U-turning
        if self.last_drive_dir == -1:
            use_reverse = abs(heading_error) > math.radians(80)
        else:
            use_reverse = abs(heading_error) > math.radians(100)

        drive_dir = -1 if use_reverse else 1

        # 2. Boundary guardrail: if the chosen direction moves outside (or further outside) the safe box, flip direction
        lookahead_m = 0.25
        move_heading = heading if drive_dir == 1 else heading + math.pi
        next_x = cx + lookahead_m * math.cos(move_heading)
        next_y = cy + lookahead_m * math.sin(move_heading)

        cur_out = self._dist_outside_box(cx, cy)
        next_out = self._dist_outside_box(next_x, next_y)

        if not self._in_safe_box(next_x, next_y) and next_out >= cur_out:
            # Test the opposite direction; if it brings the car back inside, use it
            alt_dir = -drive_dir
            alt_heading = heading if alt_dir == 1 else heading + math.pi
            alt_x = cx + lookahead_m * math.cos(alt_heading)
            alt_y = cy + lookahead_m * math.sin(alt_heading)
            if self._dist_outside_box(alt_x, alt_y) < next_out:
                drive_dir = alt_dir
                # Aim back toward the room center while recovering from the edge
                tx, ty = self.room_width_m * 0.5, self.room_height_m * 0.5
                desired_heading = math.atan2(ty - cy, tx - cx)
                heading_error = self._wrap_angle(desired_heading - heading)
            else:
                self.stop()
                return False

        # 3. Compute steering angle for the chosen direction (OpenCV Y-down coordinates)
        if drive_dir == -1:
            rev_error = self._wrap_angle(desired_heading - (heading + math.pi))
            steer_deg = max(-30, min(30, -math.degrees(rev_error) * 0.85))
            self.last_drive_dir = -1
            self.px.set_dir_servo_angle(steer_deg)
            self.px.backward(self.speed)
        else:
            steer_deg = max(-30, min(30, math.degrees(heading_error) * 0.85))
            self.last_drive_dir = 1
            self.px.set_dir_servo_angle(steer_deg)
            self.px.forward(self.speed)

        return False

    def stop(self):
        self.last_drive_dir = 0
        self.px.stop()
        self.px.set_dir_servo_angle(0)