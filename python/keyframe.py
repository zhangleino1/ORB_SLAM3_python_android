import numpy as np

class KeyFrame:
    def __init__(self, frame):
        self.pose = frame.pose
        self.keypoints = frame.undistorted_keypoints
        self.descriptors = frame.descriptors
        self.map_points = [None] * len(self.keypoints)
        self.connections = {}  # Covisibility graph

    def add_map_point(self, map_point, feature_index):
        self.map_points[feature_index] = map_point

    def get_map_points(self):
        return self.map_points

    def add_connection(self, other_keyframe, weight):
        self.connections[other_keyframe] = weight
