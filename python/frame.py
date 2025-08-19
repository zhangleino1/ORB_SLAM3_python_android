import numpy as np

class Frame:
    def __init__(self, image, timestamp, orb_extractor, vocab, camera, dist_coef, bf, th_depth):
        self.image = image
        self.timestamp = timestamp
        self.orb_extractor = orb_extractor
        self.vocab = vocab
        self.camera = camera
        self.dist_coef = dist_coef
        self.bf = bf
        self.th_depth = th_depth

        self.keypoints = None
        self.descriptors = None
        self.map_points = None
        self.bow_vec = None
        self.feat_vec = None
        self.pose = np.eye(4)
        self.is_keyframe = False

        self.extract_orb()
        self.compute_bow()

    def extract_orb(self):
        self.keypoints, self.descriptors = self.orb_extractor(self.image)

    def compute_bow(self):
        # Placeholder for Bag of Words computation
        pass
