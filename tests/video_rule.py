"""
The video rule of the smoke map on scripted evidence: no networks, no video file.

``judge`` feeds the app's own code (the tracker's counters, ``HelperVehicles.confirm``,
``MapSource.free_regions``, ``UnownedSmoke``) with what a run would have collected, and says
what came out.  A video is

    {"fps": 30.0, "sample_rate": 5, "stride": 1,        stride 2: the map runs on frames 0, 2, 4, ...
     "vehicles": [2, 0, 0],                             vehicle boxes on every sampled frame
     "every_frame": true,                               smoke_map_unowned_every_frame, if not the shipped one
     "regions": [[[x0, y0, x1, y1, strength]], [], []], regions no box owns, on every sampled frame
     "tracks": [{"id": 0, "rows": [[step, strength or null]]},
                {"id": "h0", "same_as": [0],            a vehicle with helper boxes, and its own tracks;
                 "rows": [[step, strength or null, 1 if a helper box else 0]]}]}
"""
from collections import Counter

import numpy as np

from mlcore import pipeline as P
from mlcore.config import MLConfig
from mlcore.smoke_helpers import HelperVehicles, _Vehicle
from mlcore.smoke_map_source import MapSource
from mlcore.tracking import Track, mean_strength, persistent_tracks, track_is_persistent

A_CAR = {'bbox': {'x': 0, 'y': 0, 'w': 8, 'h': 8}, 'confidence': 0.9, 'vehicle_type': 'car'}


def map_run(video):
    """The gate of a run on the smoke map that makes a map of as many frames as *video*'s."""
    return P._SmokeGate(P.SMOKE_STATUS_MAP, '', video.get('stride', 1))


class ScriptedRegions(MapSource):
    """A map source whose regions are given as boxes, one patch each."""

    script = ()

    def _regions(self, raw, working):
        self._grid = np.zeros((2, 2), np.float32)
        return [{'x0': np.array([float(x0)]), 'y0': np.array([float(y0)]), 'x1': np.array([float(x1)]),
                 'y1': np.array([float(y1)]), 'cy': (y0 + y1) / 2, 'values': np.array([strength]),
                 'tops': np.array([[x0, x1, y0]], np.float32)} for x0, y0, x1, y1, strength in self.script[raw]]


def _track(track_id, rows):
    track = Track(track_id)
    for step, strength, *_helper in rows:
        track.add(step, step, None if strength is None else (0.5, strength))
    return track


def _helper_vehicles(tracks):
    """``HelperVehicles`` after the scan, its joined vehicles given instead of worked out from boxes."""
    helpers, vehicles = HelperVehicles(None), []
    for joint, track in enumerate(tracks):
        seen = {step: (step, None if strength is None else (0.5, strength)) for step, strength, _h in track['rows']}
        vehicles.append(_Vehicle({joint}, set(track['same_as']), seen, set(track['same_as'])))
        helpers._rows[joint] = [{'smoke': None if strength is None else {}} for _s, strength, h in track['rows'] if h]
        helpers._vehicle_types.update({own: Counter(car=1) for own in track['same_as']})
    helpers._vehicles = lambda _tracks: vehicles
    return helpers


def collected(video, cfg):
    """``UnownedSmoke`` after the scan of *video*."""
    source = ScriptedRegions(cfg, None, video.get('stride', 1))
    source.script = video['regions']
    corners = [box for frame in video['regions'] for box in frame]
    picture = np.zeros((int(max((b[3] for b in corners), default=8)) + 1,
                        int(max((b[2] for b in corners), default=8)) + 1, 3), np.uint8)
    unowned = P._unowned_smoke(cfg, map_run(video), video.get('fps'))
    for step, boxes in enumerate(video['vehicles']):
        detections = [A_CAR] * boxes
        source.analyze(step, picture, detections, 0, index=step)
        found = (source.free_regions(step, picture, step)
                 if source.free_on_every_frame or not detections else None)
        if found is not None:
            unowned.add(step, step, step / 3, found, picture)
    return unowned


def judge(video, p, p_u):
    """What the rule makes of *video* when a vehicle needs the strength *p* and smoke without one *p_u*."""
    cfg = MLConfig(frame_sample_rate=video.get('sample_rate', 5), smoke_map_min_strength=p,
                   smoke_map_unowned_every_frame=video.get('every_frame', True),
                   smoke_map_unowned_min_strength=p_u).validate()
    rule = P._persistence_rule(cfg, map_run(video))

    def value(track, rule, helper_hit=True):
        if not helper_hit or not track_is_persistent(track, *rule._replace(min_strength=0.0)):
            return None
        return mean_strength(track.strengths, rule.strength_frames)

    own = [t for t in video['tracks'] if 'same_as' not in t]
    helped = [t for t in video['tracks'] if 'same_as' in t]
    tracks = [_track(t['id'], t['rows']) for t in own]
    values = {t.track_id: value(t, rule) for t in tracks}
    values.update({t['id']: value(_track(-1, t['rows']), rule, any(s is not None and h for _q, s, h in t['rows']))
                   for t in helped})
    confirmed = persistent_tracks(tracks, *rule)
    with_helpers = {joint for t in _helper_vehicles(helped).confirm(tracks, confirmed, rule) for joint in t.joints}
    alarms = [t.track_id for t in confirmed] + [t['id'] for joint, t in enumerate(helped) if joint in with_helpers]

    unowned = collected(video, cfg)
    rows = unowned.rows()
    return {'c': unowned.rule.strength_frames // cfg.smoke_map_strength_frames, 'vehicles': values, 'alarms': alarms,
            'chains': [value(chain.track, unowned.rule) for chain in unowned.chains],
            'rows': [{'q': row.step, 'box': list(best.box), 'strength': best.strength, 'regions': len(row.regions)}
                     for row in rows for best in [max(row.regions, key=lambda region: region.strength)]],
            'strength': unowned.strength(), 'pictures': [row.step for row in rows if unowned.picture(row) is not None]}
