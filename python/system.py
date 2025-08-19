import yaml
from python.orb_extractor import ORBExtractor
from python.frame import Frame
from python.tracking import Tracking

class System:
    def __init__(self, vocab_path, settings_path, sensor):
        self.vocab_path = vocab_path
        self.settings_path = settings_path
        self.sensor = sensor

        with open(settings_path, 'r') as f:
            self.settings = yaml.safe_load(f)

        self.orb_extractor = ORBExtractor(
            n_features=self.settings['ORBextractor']['nFeatures'],
            scale_factor=self.settings['ORBextractor']['scaleFactor'],
            n_levels=self.settings['ORBextractor']['nLevels'],
            ini_th_fast=self.settings['ORBextractor']['iniThFAST'],
            min_th_fast=self.settings['ORBextractor']['minThFAST']
        )

        self.tracker = Tracking(self, None, None, None, None, None, self.settings_path, self.sensor, self.settings)

    def track_monocular(self, image, timestamp):
        frame = Frame(image, timestamp, self.orb_extractor, None, None, None, None, None)
        self.tracker.grab_image_monocular(frame)

    def track_stereo(self, image_left, image_right, timestamp):
        pass

    def track_rgbd(self, image, depth_image, timestamp):
        pass
