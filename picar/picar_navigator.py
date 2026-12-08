import math
import time
from picarx import Picarx

class PiCarNavigator:
    def __init__(self, drive_speed: int = 35, goal_tolerance_m: float = 0.12):
        self.px = Picarx()
        self.speed = drive_speed
        self.tol = goal_tolerance_m

    @staticmethod
    def _wrap_angle(angle_rad: float) -> float:
        return (angle_rad + math.pi) % (2 * math.pi) - math.pi

    def step_toward_waypoint(self, current_pose: tuple[float, float, float], target_xy: tuple[float, float]) -> bool:
        """
        Executes one control tick toward target_xy using Ackermann steering on PiCar-X.
        Returns True once the rover reaches target_xy within goal_tolerance_m.
        """
        cx, cy, heading = current_pose
        tx, ty = target_xy
        dist = math.hypot(tx - cx, ty - cy)

        if dist <= self.tol:
            self.px.stop()
            self.px.set_dir_servo_angle(0)
            return True

        # Local ultrasonic safety check (in cm)
        ultrasonic_cm = self.px.ultrasonic.read()
        if 0 < ultrasonic_cm < 20:
            self.px.stop()
            return False

        desired_heading = math.atan2(ty - cy, tx - cx)
        heading_error = self._wrap_angle(desired_heading - heading)

        # Proportional steering clamped to PiCar-X servo limits (-30 to +30 deg)
        steer_deg = max(-30, min(30, math.degrees(heading_error) * 0.85))
        self.px.set_dir_servo_angle(steer_deg)

        # If target is sharply behind the car, reverse briefly to align Ackermann turn
        if abs(heading_error) > math.radians(105):
            self.px.backward(self.speed)
        else:
            self.px.forward(self.speed)
        return False

    def stop(self):
        self.px.stop()
        self.px.set_dir_servo_angle(0)