import yaml
import numpy as np
from python.orb_extractor import ORBExtractor
from python.frame import Frame
from python.tracking import Tracking
from python.camera_models import Pinhole, KannalaBrandt8

class System:
    def __init__(self, vocab_path, settings_path, sensor):
        self.vocab_path = vocab_path
        self.settings_path = settings_path
        self.sensor = sensor

        with open(settings_path, 'r') as f:
            self.settings = yaml.safe_load(f)

        # Load camera parameters
        cam_params = [
            self.settings['Camera1.fx'],
            self.settings['Camera1.fy'],
            self.settings['Camera1.cx'],
            self.settings['Camera1.cy']
        ]

        if self.settings['Camera.type'] == 'PinHole':
            self.camera = Pinhole(cam_params)
        elif self.settings['Camera.type'] == 'KannalaBrandt8':
            # This will need adjustment for other camera types.
            kb_params = cam_params + [
                self.settings['Camera1.k0'],
                self.settings['Camera1.k1'],
                self.settings['Camera1.k2'],
                self.settings['Camera1.k3']
            ]
            self.camera = KannalaBrandt8(kb_params)
        else:
            raise ValueError(f"Unsupported camera type: {self.settings['Camera.type']}")

        # Load distortion coefficients
        self.dist_coef = np.array([
            self.settings['Camera1.k1'],
            self.settings['Camera1.k2'],
            self.settings['Camera1.p1'],
            self.settings['Camera1.p2']
        ])

        self.orb_extractor = ORBExtractor(
            n_features=self.settings['ORBextractor']['nFeatures'],
            scale_factor=self.settings['ORBextractor']['scaleFactor'],
            n_levels=self.settings['ORBextractor']['nLevels'],
            ini_th_fast=self.settings['ORBextractor']['iniThFAST'],
            min_th_fast=self.settings['ORBextractor']['minThFAST']
        )

        self.tracker = Tracking(self, None, None, None, None, None, self.settings_path, self.sensor, self.settings)

        if self.sensor in ["monocular-inertial", "stereo-inertial", "rgbd-inertial"]:
            imu_settings = {
                "T_b_c1": np.array(self.settings['IMU.T_b_c1']['data']).reshape((4, 4)),
                "noise_gyro": self.settings['IMU.NoiseGyro'],
                "noise_acc": self.settings['IMU.NoiseAcc'],
                "gyro_walk": self.settings['IMU.GyroWalk'],
                "acc_walk": self.settings['IMU.AccWalk'],
                "frequency": self.settings['IMU.Frequency']
            }
            self.tracker.set_imu_params(imu_settings)

    def track_monocular(self, image, timestamp):
        frame = Frame(image, timestamp, self.orb_extractor, None, self.camera, self.dist_coef, None, None)
        self.tracker.grab_image_monocular(frame)

    def track_monocular_inertial(self, image, timestamp, imu_data):
        frame = Frame(image, timestamp, self.orb_extractor, None, self.camera, self.dist_coef, None, None)
        self.tracker.grab_image_monocular_inertial(frame, imu_data)

    def track_stereo(self, image_left, image_right, timestamp):
        pass

    def track_rgbd(self, image, depth_image, timestamp):
        pass
