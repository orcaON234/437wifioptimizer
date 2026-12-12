import math
from picarx import Picarx


class PiCarNavigator:
    def __init__(self, drive_speed: int = 35, goal_tolerance_m: float = 0.12):
        self.px = Picarx()
        self.speed = drive_speed
        self.tol = goal_tolerance_m
        self.last_drive_dir = 0  # 1 = forward, -1 = backward, 0 = stopped
        self.px.set_dir_servo_angle(0)

    @staticmethod
    def _wrap_angle(angle_rad: float) -> float:
        return (angle_rad + math.pi) % (2 * math.pi) - math.pi

    def step_toward_waypoint(
        self,
        current_pose: tuple[float, float, float],
        target_xy: tuple[float, float],
        ultrasonic_cm: float | None = None,
    ) -> bool:
        """
        Executes one control tick toward target_xy using Ackermann steering on PiCar-X.
        Returns True once the rover reaches target_xy within goal_tolerance_m.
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

        steer_deg = max(-30, min(30, -math.degrees(heading_error) * 0.85))

        # Only reverse for nearby targets sharply behind the car; otherwise turn forward
        if abs(heading_error) > math.radians(130) and dist < 0.70:
            self.last_drive_dir = -1
            self.px.set_dir_servo_angle(-steer_deg)
            self.px.backward(self.speed)
        else:
            self.last_drive_dir = 1
            self.px.set_dir_servo_angle(steer_deg)
            self.px.forward(self.speed)
        return False

    def stop(self):
        self.last_drive_dir = 0
        self.px.stop()
        self.px.set_dir_servo_angle(0)