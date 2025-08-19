class Map:
    def __init__(self):
        self.keyframes = set()
        self.mappoints = set()

    def add_keyframe(self, keyframe):
        self.keyframes.add(keyframe)

    def add_mappoint(self, mappoint):
        self.mappoints.add(mappoint)

    def get_all_keyframes(self):
        return list(self.keyframes)

    def get_all_mappoints(self):
        return list(self.mappoints)
