import numpy as np
import cv2
from python.map import Map
from python.map_point import MapPoint
from python.keyframe import KeyFrame
from python.imu import IMUPreintegrator

class Tracking:
    def __init__(self, system, vocab, frame_drawer, map_drawer, atlas, kf_db, settings_path, sensor, settings):
        self.system = system
        self.vocab = vocab
        self.frame_drawer = frame_drawer
        self.map_drawer = map_drawer
        self.atlas = atlas
        self.kf_db = kf_db
        self.settings_path = settings_path
        self.sensor = sensor
        self.settings = settings

        self.state = "NOT_INITIALIZED"
        self.last_frame = None

        self.map = Map()
        self.imu_params = None
        self.imu_preintegrator = None

        # For initialization
        self.initial_frames = []
        self.min_features_for_initialization = 100
        self.min_inliers_for_initialization = 100

    def set_imu_params(self, imu_params):
        self.imu_params = imu_params
        # Assuming zero initial bias for simplicity
        self.imu_preintegrator = IMUPreintegrator(np.zeros((3, 1)), np.zeros((3, 1)))

    def grab_image_monocular(self, frame):
        if self.state == "NOT_INITIALIZED":
            self.monocular_initialization(frame)
        else:
            self.track(frame)

    def grab_image_monocular_inertial(self, frame, imu_data):
        if self.imu_preintegrator:
            for imu_measurement in imu_data:
                self.imu_preintegrator.integrate_measurement(imu_measurement)

        # For now, just call the normal tracking.
        # A real implementation would use the pre-integrated IMU data
        # to predict the pose and for optimization.
        self.grab_image_monocular(frame)


    def track(self, frame):
        # Match features between the last frame and the current frame
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        matches = matcher.knnMatch(self.last_frame.descriptors, frame.descriptors, k=2)

        good_matches = []
        if matches:
            for m, n in (match for match in matches if len(match) == 2):
                if m.distance < 0.7 * n.distance:
                    good_matches.append(m)

        # Build the list of 3D points and 2D points for PnP
        points_3d = []
        points_2d = []
        matches_for_pnp = [] # store the corresponding good_matches

        for match in good_matches:
            map_point = self.last_frame.map_points[match.queryIdx]
            if map_point is not None:
                points_3d.append(map_point.get_position())
                points_2d.append(frame.undistorted_keypoints[match.trainIdx].pt)
                matches_for_pnp.append(match)

        if len(points_3d) < 10: # Need at least a few points for PnP
            print("Not enough map points to track. Relocalization needed.")
            self.last_frame = frame
            return

        points_3d = np.array(points_3d, dtype=np.float32)
        points_2d = np.array(points_2d, dtype=np.float32)

        # Get camera matrix for PnP
        K = np.eye(3)
        K[0, 0] = self.system.camera.fx
        K[1, 1] = self.system.camera.fy
        K[0, 2] = self.system.camera.cx
        K[1, 2] = self.system.camera.cy

        # solvePnPRansac
        success, rvec, tvec, inliers = cv2.solvePnPRansac(points_3d, points_2d, K, self.system.dist_coef)

        if not success:
            print("PnP failed.")
            self.last_frame = frame
            return

        # Convert rotation vector to rotation matrix
        R, _ = cv2.Rodrigues(rvec)

        # Create transformation matrix
        T = np.hstack((R, tvec))
        T = np.vstack((T, [0, 0, 0, 1]))

        frame.pose = T
        print(f"Tracking successful! Found pose for new frame with {len(inliers)} inliers.")

        # Associate map points with the new frame for the inlier matches
        if inliers is not None:
            for i in inliers.flatten():
                match = matches_for_pnp[i]
                map_point = self.last_frame.map_points[match.queryIdx]
                if map_point:
                    frame.map_points[match.trainIdx] = map_point

        # Check if a new keyframe is needed
        if self.is_keyframe_needed():
            # TODO: Create a new keyframe and pass it to the local mapping thread
            pass

        # Update last frame
        self.last_frame = frame

    def is_keyframe_needed(self):
        # Placeholder for keyframe selection logic
        # A simple criteria: if the number of matches drops below a threshold
        # This is a very basic and not very robust criterion.

        # A better criteria would be based on camera motion and number of tracked points.
        # For now, let's just return False so we don't create keyframes yet.
        return False

    def monocular_initialization(self, frame):
        if len(frame.keypoints) < self.min_features_for_initialization:
            print("Not enough features for initialization.")
            return

        self.initial_frames.append(frame)

        if len(self.initial_frames) < 2:
            return

        # We have two frames, try to initialize
        frame1 = self.initial_frames[0]
        frame2 = self.initial_frames[1]

        # Match features
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        matches = matcher.knnMatch(frame1.descriptors, frame2.descriptors, k=2)

        # Ratio test
        good_matches = []
        if matches is not None:
            for m, n in matches:
                if m.distance < 0.7 * n.distance:
                    good_matches.append(m)

        if len(good_matches) < self.min_inliers_for_initialization:
            # Not enough matches, discard the first frame and wait for the next one
            self.initial_frames.pop(0)
            print("Not enough good matches for initialization.")
            return

        # We have enough matches, try to find Fundamental matrix
        pts1 = np.float32([frame1.undistorted_keypoints[m.queryIdx].pt for m in good_matches])
        pts2 = np.float32([frame2.undistorted_keypoints[m.trainIdx].pt for m in good_matches])

        F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_LMEDS)

        inliers = np.sum(mask)

        if inliers < self.min_inliers_for_initialization:
            self.initial_frames.pop(0)
            print("Not enough inliers after Fundamental matrix estimation.")
            return

        # Reconstruct the initial map
        success, T1, T2, points_3d = self._reconstruct_initial_map(frame1, frame2, good_matches, mask)

        if not success:
            self.initial_frames.pop(0)
            print("Initial map reconstruction failed.")
            return

        print(f"Initialized with {len(points_3d)} 3D points!")
        self.state = "OK"
        self.last_frame = frame2

    def _reconstruct_initial_map(self, frame1, frame2, good_matches, F_mask):
        # Get camera matrix
        K = np.eye(3)
        K[0, 0] = self.system.camera.fx
        K[1, 1] = self.system.camera.fy
        K[0, 2] = self.system.camera.cx
        K[1, 2] = self.system.camera.cy

        # Get inlier points from the mask returned by findFundamentalMat
        inlier_matches = [m for i, m in enumerate(good_matches) if F_mask.ravel()[i]]
        pts1 = np.float32([frame1.undistorted_keypoints[m.queryIdx].pt for m in inlier_matches])
        pts2 = np.float32([frame2.undistorted_keypoints[m.trainIdx].pt for m in inlier_matches])

        # Decompose the essential matrix
        E, E_mask = cv2.findEssentialMat(pts1, pts2, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)

        if E is None:
            return False, None, None, None

        # The recoverPose function checks 4 possible solutions and returns the correct one
        points, R, t, pose_mask = cv2.recoverPose(E, pts1, pts2, K)

        # The first camera is at the origin
        T1 = np.eye(4)

        # The second camera pose
        T2 = np.hstack((R, t))
        T2 = np.vstack((T2, [0, 0, 0, 1]))

        # Triangulate points
        proj_mat1 = K @ T1[:3, :]
        proj_mat2 = K @ T2[:3, :]

        points_4d_hom = cv2.triangulatePoints(proj_mat1, proj_mat2, pts1.T, pts2.T)
        points_3d = points_4d_hom / points_4d_hom[3]
        points_3d = points_3d[:3, :].T

        # Create initial KeyFrames
        kf1 = KeyFrame(frame1)
        kf2 = KeyFrame(frame2)

        # Create MapPoints and associate them with the initial frames
        for i in range(len(inlier_matches)):
            p3d = points_3d[i]
            match = inlier_matches[i]

            # The descriptor for the map point can be one of the two, or an average
            # For simplicity, let's use the descriptor from the first frame
            desc = frame1.descriptors[match.queryIdx]

            # Normal vector is not computed yet, so pass None
            mp = MapPoint(p3d, desc, None)

            # Add observations to the map point
            mp.add_observation(kf1, match.queryIdx)
            mp.add_observation(kf2, match.trainIdx)

            # Add map points to the keyframes
            kf1.add_map_point(mp, match.queryIdx)
            kf2.add_map_point(mp, match.trainIdx)

            # Also add map points to the original frames for tracking continuity
            frame1.map_points[match.queryIdx] = mp
            frame2.map_points[match.trainIdx] = mp

            self.map.add_mappoint(mp)

        # Add keyframes to the map
        self.map.add_keyframe(kf1)
        self.map.add_keyframe(kf2)

        # Update covisibility graph (simplified)
        kf1.add_connection(kf2, len(points_3d))
        kf2.add_connection(kf1, len(points_3d))

        frame1.pose = T1
        frame2.pose = T2

        return True, T1, T2, points_3d

    def track(self):
        # Placeholder for the main tracking loop
        pass
