from dataclasses import dataclass
from itertools import count, product

import numpy as np


PALM = (0, 5, 9, 13, 17)
MAX_GAP_SECONDS = 0.32


@dataclass
class HandTrack:
    id: int
    label: str
    timestamp: float
    raw: np.ndarray
    filtered: np.ndarray
    velocity: np.ndarray

    @classmethod
    def start(cls, track_id, label, timestamp, points):
        return cls(track_id, label, timestamp, points, points, np.zeros_like(points))

    def match_cost(self, label, points, palm_size, timestamp):
        elapsed = timestamp - self.timestamp
        # Predict only the palm translation. Fingers can flex during a crossing.
        motion = self.velocity[PALM, :2].mean(axis=0) * min(elapsed, 0.10)
        predicted = self.raw[PALM, :2] + motion
        distance = np.linalg.norm(points[PALM, :2] - predicted, axis=1).mean()
        label_cost = 0.35 if label and self.label and label != self.label else 0.0
        return distance / palm_size + label_cost + elapsed

    def update(self, label, timestamp, points, palm_size):
        elapsed = timestamp - self.timestamp
        velocity = (points - self.raw) / elapsed
        velocity_weight = filter_weight(elapsed, 3.5)
        self.velocity += velocity_weight * (velocity - self.velocity)

        # Follow palm translation and finger articulation independently.
        palm_velocity = self.velocity[PALM, :].mean(axis=0)
        local_velocity = self.velocity - palm_velocity
        palm_speed = np.linalg.norm(palm_velocity[:2]) / palm_size
        joint_speed = np.linalg.norm(local_velocity[:, :2], axis=1, keepdims=True) / palm_size
        previous_center = self.filtered[PALM, :].mean(axis=0)
        center = points[PALM, :].mean(axis=0)
        palm_weight = filter_weight(elapsed, 1.6 + 6.0 * palm_speed)
        joint_weight = filter_weight(elapsed, 1.8 + 6.0 * joint_speed)
        filtered_center = previous_center + palm_weight * (center - previous_center)
        previous_joints = self.filtered - previous_center
        joints = previous_joints + joint_weight * (points - center - previous_joints)
        self.filtered = filtered_center + joints - joints[PALM, :].mean(axis=0)
        self.raw = points
        self.timestamp = timestamp
        self.label = label


def filter_weight(elapsed, cutoff):
    rate = 2 * np.pi * cutoff * elapsed
    return rate / (1 + rate)


class HandSmoother:
    def __init__(self):
        self.tracks = []
        self.visible_tracks = []
        self._ids = count(1)
        self.frame_size = None

    def _match(self, detections, timestamp):
        # At most two hands. Minimize the joint cost so a locally close match
        # cannot steal the only plausible track from the other hand.
        choices = []
        for label, points, palm_size in detections:
            costs = [(None, 2.1)]
            for track in self.tracks:
                costs.append((track, track.match_cost(label, points, palm_size, timestamp)))
            choices.append(costs)

        best_cost = float("inf")
        matches = []
        for assignment in product(*choices):
            ids = [track.id for track, _ in assignment if track is not None]
            if len(set(ids)) != len(ids):
                continue
            cost = sum(value for _, value in assignment)
            if cost < best_cost:
                best_cost = cost
                matches = [track for track, _ in assignment]
        return matches

    def update(self, result, timestamp_ms, frame_shape):
        height, width = frame_shape[:2]
        if self.frame_size != (width, height):
            self.tracks.clear()
            self.frame_size = (width, height)

        timestamp = timestamp_ms / 1000
        self.tracks = [track for track in self.tracks
                       if 0 < timestamp - track.timestamp <= MAX_GAP_SECONDS]
        detections = []
        for landmarks, handedness in zip(result.hand_landmarks, result.handedness, strict=True):
            points = np.array([(point.x * width, point.y * height, point.z * width)
                               for point in landmarks])
            label = handedness[0].category_name if handedness else ""
            palm_size = max(12.0, np.linalg.norm(points[0, :2] - points[9, :2]),
                            np.linalg.norm(points[5, :2] - points[17, :2]))
            detections.append((label, points, palm_size))

        matched = self._match(detections, timestamp)
        self.visible_tracks = []
        for track, (label, points, palm_size) in zip(matched, detections, strict=True):
            if track is None:
                track = HandTrack.start(next(self._ids), label, timestamp, points)
            else:
                track.update(label, timestamp, points, palm_size)
            self.visible_tracks.append(track)

        # Keep unseen tracks briefly for reassociation, never draw ghost hands.
        hidden = [track for track in self.tracks if track.timestamp < timestamp]
        self.tracks = (self.visible_tracks + hidden)[:2]
        return [track.filtered for track in self.visible_tracks]
