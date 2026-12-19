"""
Per-track motion and time-to-collision, from the IDs ByteTrack assigns.

All values are in the image plane (pixels and seconds). Without camera calibration
this is an estimate of closing speed on screen, not of real-world distance.
"""

import math
from itertools import combinations

FORGET_AFTER = 1.0  # seconds a track may be missing before its motion is dropped


def update_motion(history: dict, track: dict, now: float, alpha: float = 0.7) -> dict:
    """Fill vx, vy, ax, ay, heading and hits on `track` from its previous sighting."""
    x, y, w, h = track['bbox']
    cx, cy = x + w / 2, y + h / 2
    prev = history.get(track['track_id'])
    vx = vy = ax = ay = 0.0
    hits = 1
    if prev and 0 < now - prev['t'] <= FORGET_AFTER:
        dt = now - prev['t']
        hits = prev['hits'] + 1
        vx, vy = (cx - prev['cx']) / dt, (cy - prev['cy']) / dt
        if prev['hits'] > 1:  # smooth out box jitter once a velocity exists
            vx = alpha * vx + (1 - alpha) * prev['vx']
            vy = alpha * vy + (1 - alpha) * prev['vy']
            ax, ay = (vx - prev['vx']) / dt, (vy - prev['vy']) / dt
    history[track['track_id']] = {'t': now, 'cx': cx, 'cy': cy, 'vx': vx, 'vy': vy, 'hits': hits}
    track.update(vx=vx, vy=vy, ax=ax, ay=ay, heading=math.atan2(vy, vx), hits=hits)
    return track


def time_to_collision(tracks: list, horizon: float = 5.0, min_hits: int = 3):
    """
    Seconds until the first pair of tracks would touch if both keep their velocity,
    or None if no pair does within `horizon`. Each box is treated as a circle.
    """
    soonest = None
    moving = [t for t in tracks if t.get('hits', 0) >= min_hits]
    for a, b in combinations(moving, 2):
        ax_, ay_, aw, ah = a['bbox']
        bx_, by_, bw, bh = b['bbox']
        dx = (bx_ + bw / 2) - (ax_ + aw / 2)
        dy = (by_ + bh / 2) - (ay_ + ah / 2)
        dvx, dvy = b['vx'] - a['vx'], b['vy'] - a['vy']
        reach = (min(aw, ah) + min(bw, bh)) / 2
        quad = dvx * dvx + dvy * dvy
        half = dx * dvx + dy * dvy  # negative while the gap is closing
        gap = dx * dx + dy * dy - reach * reach
        # boxes that already overlap are usually occlusion, so they are not reported
        if gap <= 0 or half >= 0:
            continue
        disc = half * half - quad * gap
        if disc < 0:
            continue
        t = (-half - math.sqrt(disc)) / quad
        if t <= horizon and (soonest is None or t < soonest):
            soonest = t
    return soonest
