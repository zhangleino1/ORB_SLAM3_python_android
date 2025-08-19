import cv2
import numpy as np
import unittest
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from python.orb_extractor import ORBExtractor

class TestORBExtractor(unittest.TestCase):
    def test_orb_extractor(self):
        # Load test image
        image = cv2.imread("images/result.jpg", cv2.IMREAD_GRAYSCALE)
        self.assertIsNotNone(image, "Failed to load test image")

        # ORB extractor parameters from EuRoC.yaml
        n_features = 1000
        scale_factor = 1.2
        n_levels = 8
        ini_th_fast = 20
        min_th_fast = 7

        # Create instance of our ORBExtractor
        orb_extractor = ORBExtractor(
            n_features=n_features,
            scale_factor=scale_factor,
            n_levels=n_levels,
            ini_th_fast=ini_th_fast,
            min_th_fast=min_th_fast
        )

        # Extract features using our implementation
        keypoints, descriptors = orb_extractor(image)

        # Check that we have some keypoints and descriptors
        self.assertGreater(len(keypoints), 0, "ORB extractor did not find any keypoints")
        self.assertIsNotNone(descriptors, "ORB extractor did not return any descriptors")
        self.assertEqual(descriptors.shape, (len(keypoints), 32), "Descriptors have incorrect shape")

        # Create instance of OpenCV's ORB extractor
        orb_cv = cv2.ORB_create(
            nfeatures=n_features,
            scaleFactor=scale_factor,
            nlevels=n_levels,
            edgeThreshold=orb_extractor.edge_threshold,
            firstLevel=0,
            WTA_K=2,
            scoreType=cv2.ORB_HARRIS_SCORE,
            patchSize=orb_extractor.patch_size,
            fastThreshold=ini_th_fast
        )

        # Extract features using OpenCV's implementation
        keypoints_cv, descriptors_cv = orb_cv.detectAndCompute(image, None)

        # Check that OpenCV's extractor also found some keypoints
        self.assertGreater(len(keypoints_cv), 0, "OpenCV ORB extractor did not find any keypoints")

        # Compare the number of keypoints (should be roughly similar)
        self.assertAlmostEqual(len(keypoints), len(keypoints_cv), delta=500,
                               msg="Number of keypoints is significantly different from OpenCV's implementation")

if __name__ == '__main__':
    unittest.main()
