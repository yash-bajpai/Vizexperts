"""cadcheck - verify a real assembly photo against its CAD render.

Given a CAD render that is already pose-aligned to a photo, a per-pixel part
mask (stencil) and a JSON that names each stencil value, cadcheck decides for
every fastener / part whether it is PRESENT, MISSING or UNCERTAIN in the photo.
"""

__version__ = "0.2.0"
