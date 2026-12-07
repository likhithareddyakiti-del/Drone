"""Pixel -> ground-position maths for a nadir (straight-down) camera."""
import math


def metres_per_pixel(altitude_m: float, hfov_rad: float, image_width: int) -> float:
    return 2.0 * altitude_m * math.tan(hfov_rad / 2.0) / image_width


def pixel_to_world(px: float, py: float, img_w: int, img_h: int, drone_x: float, drone_y: float,
                   altitude_m: float, hfov_rad: float):
    """Webots ENU, camera rotated to look down (image-up = +x, image-right = -y)."""
    mpp = metres_per_pixel(altitude_m, hfov_rad, img_w)
    return drone_x + (img_h / 2 - py) * mpp, drone_y + (img_w / 2 - px) * mpp
