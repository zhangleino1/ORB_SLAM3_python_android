import numpy as np

class MapPoint:
    def __init__(self, position, descriptor, normal_vector):
        self.position = position
        self.descriptor = descriptor
        self.normal_vector = normal_vector
        self.observations = {}  # key: keyframe, value: feature index

    def add_observation(self, keyframe, feature_index):
        self.observations[keyframe] = feature_index

    def get_position(self):
        return self.position

    def get_descriptor(self):
        return self.descriptor

    def get_normal_vector(self):
        return self.normal_vector
