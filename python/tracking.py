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

    def grab_image_monocular(self, image, timestamp):
        # Placeholder for monocular tracking
        pass

    def track(self):
        # Placeholder for the main tracking loop
        pass
