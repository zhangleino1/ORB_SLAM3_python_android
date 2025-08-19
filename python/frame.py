import numpy as np
import cv2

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
        self.undistorted_keypoints = None
        self.descriptors = None
        self.map_points = []
        self.bow_vec = None
        self.feat_vec = None
        self.pose = np.eye(4)
        self.is_keyframe = False

        self.extract_orb()
        self.undistort_keypoints()
        self.compute_bow()

    def extract_orb(self):
        self.keypoints, self.descriptors = self.orb_extractor(self.image)
        if self.keypoints:
            self.map_points = [None] * len(self.keypoints)

    def undistort_keypoints(self):
        if self.keypoints is None or self.camera is None or self.dist_coef is None:
            return

        points = np.array([kp.pt for kp in self.keypoints], dtype=np.float32).reshape(-1, 1, 2)

        K = np.eye(3)
        K[0, 0] = self.camera.fx
        K[1, 1] = self.camera.fy
        K[0, 2] = self.camera.cx
        K[1, 2] = self.camera.cy

        undistorted_points = cv2.undistortPoints(points, K, self.dist_coef, P=K)

        self.undistorted_keypoints = []
        for i, kp in enumerate(self.keypoints):
            pt = undistorted_points[i, 0]
            undistorted_kp = cv2.KeyPoint(x=pt[0], y=pt[1],
                                          _size=kp.size, _angle=kp.angle,
                                          _response=kp.response, _octave=kp.octave,
                                          _class_id=kp.class_id)
            self.undistorted_keypoints.append(undistorted_kp)

    def compute_bow(self):
        # Placeholder for Bag of Words computation
        pass
