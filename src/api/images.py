# SPDX-License-Identifier: AGPL-3.0-only
"""Upload decoding, EXIF location and transparent severity rules."""
import io
import math

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


class InvalidImage(ValueError):
    pass


def valid_coordinates(lat, lon):
    return math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180


def exif_location(gps):
    def degrees(values, reference, positive, negative):
        if isinstance(reference, bytes):
            reference = reference.decode("ascii")
        if reference not in (positive, negative) or len(values) != 3:
            raise ValueError("Invalid GPS reference")
        d, m, s = map(float, values)
        if not all(math.isfinite(v) for v in (d, m, s)) or d < 0 or not 0 <= m < 60 or not 0 <= s < 60:
            raise ValueError("Invalid GPS coordinates")
        return (d + m / 60 + s / 3600) * (-1 if reference == negative else 1)
    try:
        lat = degrees(gps[2], gps[1], "N", "S")
        lon = degrees(gps[4], gps[3], "E", "W")
        if valid_coordinates(lat, lon):
            return {"latitude": lat, "longitude": lon, "source": "exif"}
    except (KeyError, TypeError, ValueError, OverflowError, ZeroDivisionError):
        pass
    return None


def decode_upload(payload, media_type, max_pixels):
    formats = {"image/jpeg": "JPEG", "image/png": "PNG"}
    try:
        with Image.open(io.BytesIO(payload)) as image:
            if image.format != formats[media_type]:
                raise InvalidImage("Image contents do not match declared media type")
            if image.width * image.height > max_pixels:
                raise InvalidImage("Image dimensions exceed pixel limit")
            if getattr(image, "n_frames", 1) != 1:
                raise InvalidImage("Animated images are unsupported")
            try:
                location = exif_location(image.getexif().get_ifd(34853))
            except (OSError, SyntaxError, ValueError, TypeError, KeyError):
                location = None
            image = ImageOps.exif_transpose(image).convert("RGB")
            return np.ascontiguousarray(np.asarray(image)[:, :, ::-1]), location
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, SyntaxError, ValueError, TypeError, OverflowError) as error:
        if isinstance(error, InvalidImage):
            raise
        raise InvalidImage("Invalid or unreadable image") from error


def severity_for(code, area_fraction, rules):
    thresholds = rules[code]
    if area_fraction >= thresholds["high"]:
        return "high"
    if area_fraction >= thresholds["medium"]:
        return "medium"
    return "low"
