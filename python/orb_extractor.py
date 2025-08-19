import cv2
import numpy as np

class ExtractorNode:
    def __init__(self):
        self.ul = (0, 0)
        self.ur = (0, 0)
        self.bl = (0, 0)
        self.br = (0, 0)
        self.v_keys = []
        self.b_no_more = False

    def divide_node(self, n1, n2, n3, n4):
        half_x = int(np.ceil((self.ur[0] - self.ul[0]) / 2))
        half_y = int(np.ceil((self.bl[1] - self.ul[1]) / 2))

        n1.ul = self.ul
        n1.ur = (self.ul[0] + half_x, self.ul[1])
        n1.bl = (self.ul[0], self.ul[1] + half_y)
        n1.br = (self.ul[0] + half_x, self.ul[1] + half_y)

        n2.ul = n1.ur
        n2.ur = self.ur
        n2.bl = n1.br
        n2.br = (self.ur[0], self.ul[1] + half_y)

        n3.ul = n1.bl
        n3.ur = n1.br
        n3.bl = self.bl
        n3.br = (n1.br[0], self.bl[1])

        n4.ul = n3.ur
        n4.ur = n2.br
        n4.bl = n3.br
        n4.br = self.br

        for kp in self.v_keys:
            if kp.pt[0] < n1.ur[0]:
                if kp.pt[1] < n1.br[1]:
                    n1.v_keys.append(kp)
                else:
                    n3.v_keys.append(kp)
            elif kp.pt[1] < n1.br[1]:
                n2.v_keys.append(kp)
            else:
                n4.v_keys.append(kp)

        if len(n1.v_keys) == 1:
            n1.b_no_more = True
        if len(n2.v_keys) == 1:
            n2.b_no_more = True
        if len(n3.v_keys) == 1:
            n3.b_no_more = True
        if len(n4.v_keys) == 1:
            n4.b_no_more = True


class ORBExtractor:
    def __init__(self, n_features, scale_factor, n_levels, ini_th_fast, min_th_fast):
        self.n_features = n_features
        self.scale_factor = scale_factor
        self.n_levels = n_levels
        self.ini_th_fast = ini_th_fast
        self.min_th_fast = min_th_fast

        self.mv_scale_factor = [self.scale_factor**i for i in range(self.n_levels)]
        self.mv_level_sigma2 = [f**2 for f in self.mv_scale_factor]
        self.mv_inv_scale_factor = [1.0/f for f in self.mv_scale_factor]
        self.mv_inv_level_sigma2 = [1.0/s2 for s2 in self.mv_level_sigma2]

        self.mv_image_pyramid = []
        self.mn_features_per_level = []

        factor = 1.0 / self.scale_factor
        n_desired_features_per_scale = self.n_features * (1 - factor) / (1 - factor**self.n_levels)

        sum_features = 0
        for level in range(self.n_levels - 1):
            self.mn_features_per_level.append(round(n_desired_features_per_scale))
            sum_features += self.mn_features_per_level[level]
            n_desired_features_per_scale *= factor

        self.mn_features_per_level.append(max(self.n_features - sum_features, 0))

        self.patch_size = 31
        self.half_patch_size = 15
        self.edge_threshold = 19

        self.umax = [0] * (self.half_patch_size + 1)
        v_max = int(np.floor(self.half_patch_size * np.sqrt(2.0) / 2 + 1))
        v_min = int(np.ceil(self.half_patch_size * np.sqrt(2.0) / 2))
        hp2 = self.half_patch_size**2
        for v in range(v_max + 1):
            self.umax[v] = int(round(np.sqrt(hp2 - v**2)))

        for v in range(self.half_patch_size, v_min - 1, -1):
            v0 = 0
            while self.umax[v0] == self.umax[v0 + 1]:
                v0 += 1
            self.umax[v] = v0
            v0 += 1

    def ic_angle(self, image, pt):
        m_01 = 0
        m_10 = 0

        center = (int(round(pt[1])), int(round(pt[0])))

        # Treat the center line differently, v=0
        for u in range(-self.half_patch_size, self.half_patch_size + 1):
            m_10 += u * int(image[center[0], center[1] + u])

        # Go line by line in the circular patch
        for v in range(1, self.half_patch_size + 1):
            v_sum = 0
            d = self.umax[v]
            for u in range(-d, d + 1):
                val_plus = int(image[center[0] + v, center[1] + u])
                val_minus = int(image[center[0] - v, center[1] + u])
                v_sum += val_plus - val_minus
                m_10 += u * (val_plus + val_minus)
            m_01 += v * v_sum

        return np.rad2deg(np.arctan2(m_01, m_10))

    def compute_orientation(self, image, keypoints):
        for kp in keypoints:
            kp.angle = self.ic_angle(image, kp.pt)

    def compute_pyramid(self, image):
        for level in range(self.n_levels):
            scale = self.mv_inv_scale_factor[level]
            sz = (round(image.shape[1] * scale), round(image.shape[0] * scale))

            if level != 0:
                resized = cv2.resize(self.mv_image_pyramid[level-1][self.edge_threshold:-self.edge_threshold, self.edge_threshold:-self.edge_threshold], sz, interpolation=cv2.INTER_LINEAR)
            else:
                resized = image

            padded_image = cv2.copyMakeBorder(resized, self.edge_threshold, self.edge_threshold, self.edge_threshold, self.edge_threshold, cv2.BORDER_REFLECT_101)
            self.mv_image_pyramid.append(padded_image)

    def distribute_oct_tree(self, to_distribute_keys, min_x, max_x, min_y, max_y, n_features, level):
        n_ini = round((max_x - min_x) / (max_y - min_y))
        h_x = (max_x - min_x) / n_ini

        l_nodes = []
        vp_ini_nodes = []

        for i in range(n_ini):
            ni = ExtractorNode()
            ni.ul = (h_x * i, 0)
            ni.ur = (h_x * (i + 1), 0)
            ni.bl = (h_x * i, max_y - min_y)
            ni.br = (h_x * (i + 1), max_y - min_y)
            l_nodes.append(ni)
            vp_ini_nodes.append(ni)

        for kp in to_distribute_keys:
            vp_ini_nodes[int((kp.pt[0] - min_x) / h_x)].v_keys.append(kp)

        lit = iter(l_nodes)
        while True:
            try:
                node = next(lit)
                if len(node.v_keys) == 1:
                    node.b_no_more = True
                elif not node.v_keys:
                    l_nodes.remove(node)
            except StopIteration:
                break

        b_finish = False
        while not b_finish:
            prev_size = len(l_nodes)

            lit = iter(l_nodes)
            n_to_expand = 0

            v_size_and_pointer_to_node = []

            while True:
                try:
                    node = next(lit)
                    if node.b_no_more:
                        continue

                    n1, n2, n3, n4 = ExtractorNode(), ExtractorNode(), ExtractorNode(), ExtractorNode()
                    node.divide_node(n1, n2, n3, n4)

                    if n1.v_keys:
                        l_nodes.insert(0, n1)
                        if len(n1.v_keys) > 1:
                            n_to_expand += 1
                            v_size_and_pointer_to_node.append((len(n1.v_keys), n1))

                    if n2.v_keys:
                        l_nodes.insert(0, n2)
                        if len(n2.v_keys) > 1:
                            n_to_expand += 1
                            v_size_and_pointer_to_node.append((len(n2.v_keys), n2))

                    if n3.v_keys:
                        l_nodes.insert(0, n3)
                        if len(n3.v_keys) > 1:
                            n_to_expand += 1
                            v_size_and_pointer_to_node.append((len(n3.v_keys), n3))

                    if n4.v_keys:
                        l_nodes.insert(0, n4)
                        if len(n4.v_keys) > 1:
                            n_to_expand += 1
                            v_size_and_pointer_to_node.append((len(n4.v_keys), n4))

                    l_nodes.remove(node)

                except StopIteration:
                    break

            if len(l_nodes) >= n_features or len(l_nodes) == prev_size:
                b_finish = True
            elif (len(l_nodes) + n_to_expand * 3) > n_features:
                while not b_finish:
                    prev_size = len(l_nodes)
                    v_prev_size_and_pointer_to_node = v_size_and_pointer_to_node
                    v_size_and_pointer_to_node.clear()

                    v_prev_size_and_pointer_to_node.sort(key=lambda x: (x[0], x[1].ul[0]))

                    for j in range(len(v_prev_size_and_pointer_to_node) - 1, -1, -1):
                        n1, n2, n3, n4 = ExtractorNode(), ExtractorNode(), ExtractorNode(), ExtractorNode()
                        v_prev_size_and_pointer_to_node[j][1].divide_node(n1, n2, n3, n4)

                        if n1.v_keys:
                            l_nodes.insert(0, n1)
                            if len(n1.v_keys) > 1:
                                v_size_and_pointer_to_node.append((len(n1.v_keys), n1))

                        if n2.v_keys:
                            l_nodes.insert(0, n2)
                            if len(n2.v_keys) > 1:
                                v_size_and_pointer_to_node.append((len(n2.v_keys), n2))

                        if n3.v_keys:
                            l_nodes.insert(0, n3)
                            if len(n3.v_keys) > 1:
                                v_size_and_pointer_to_node.append((len(n3.v_keys), n3))

                        if n4.v_keys:
                            l_nodes.insert(0, n4)
                            if len(n4.v_keys) > 1:
                                v_size_and_pointer_to_node.append((len(n4.v_keys), n4))

                        l_nodes.remove(v_prev_size_and_pointer_to_node[j][1])

                        if len(l_nodes) >= n_features:
                            break

                    if len(l_nodes) >= n_features or len(l_nodes) == prev_size:
                        b_finish = True


        v_result_keys = []
        for node in l_nodes:
            v_node_keys = node.v_keys
            p_kp = v_node_keys[0]
            max_response = p_kp.response

            for k in range(1, len(v_node_keys)):
                if v_node_keys[k].response > max_response:
                    p_kp = v_node_keys[k]
                    max_response = v_node_keys[k].response

            v_result_keys.append(p_kp)

        return v_result_keys

    def compute_keypoints_oct_tree(self, all_keypoints):
        for level in range(self.n_levels):
            min_border_x = self.edge_threshold - 3
            min_border_y = min_border_x
            max_border_x = self.mv_image_pyramid[level].shape[1] - self.edge_threshold + 3
            max_border_y = self.mv_image_pyramid[level].shape[0] - self.edge_threshold + 3

            width = max_border_x - min_border_x
            height = max_border_y - min_border_y

            n_cols = round(width / 35)
            n_rows = round(height / 35)
            w_cell = np.ceil(width / n_cols)
            h_cell = np.ceil(height / n_rows)

            v_to_distribute_keys = []

            for i in range(n_rows):
                ini_y = min_border_y + i * h_cell
                max_y = ini_y + h_cell + 6

                if ini_y >= max_border_y - 3:
                    continue
                if max_y > max_border_y:
                    max_y = max_border_y

                for j in range(n_cols):
                    ini_x = min_border_x + j * w_cell
                    max_x = ini_x + w_cell + 6

                    if ini_x >= max_border_x - 6:
                        continue
                    if max_x > max_border_x:
                        max_x = max_border_x

                    cell_image = self.mv_image_pyramid[level][int(ini_y):int(max_y), int(ini_x):int(max_x)]

                    v_keys_cell = cv2.FastFeatureDetector_create(self.ini_th_fast, True).detect(cell_image)

                    if not v_keys_cell:
                        v_keys_cell = cv2.FastFeatureDetector_create(self.min_th_fast, True).detect(cell_image)

                    if v_keys_cell:
                        for pt in v_keys_cell:
                            pt.pt = (pt.pt[0] + ini_x, pt.pt[1] + ini_y)
                            v_to_distribute_keys.append(pt)

            keypoints = self.distribute_oct_tree(v_to_distribute_keys, min_border_x, max_border_x,
                                                 min_border_y, max_border_y, self.mn_features_per_level[level], level)

            scaled_patch_size = self.patch_size * self.mv_scale_factor[level]

            for kp in keypoints:
                kp.octave = level
                kp.size = scaled_patch_size

            all_keypoints.append(keypoints)

    def __call__(self, image, mask=None):
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        self.compute_pyramid(image)

        all_keypoints = []
        self.compute_keypoints_oct_tree(all_keypoints)

        descriptors = None
        n_keypoints = sum(len(kps) for kps in all_keypoints)
        if n_keypoints == 0:
            return all_keypoints, None

        descriptors = np.zeros((n_keypoints, 32), dtype=np.uint8)

        offset = 0
        for level in range(self.n_levels):
            keypoints = all_keypoints[level]
            n_keypoints_level = len(keypoints)

            if n_keypoints_level == 0:
                continue

            working_mat = self.mv_image_pyramid[level].copy()
            working_mat = cv2.GaussianBlur(working_mat, (7, 7), 2, 2, cv2.BORDER_REFLECT_101)

            self.compute_orientation(working_mat, keypoints)

            desc = np.zeros((n_keypoints_level, 32), dtype=np.uint8)
            self.compute_descriptors(working_mat, keypoints, desc)

            for i in range(n_keypoints_level):
                if level != 0:
                    keypoints[i].pt = (keypoints[i].pt[0] * self.mv_scale_factor[level],
                                       keypoints[i].pt[1] * self.mv_scale_factor[level])

                descriptors[offset + i] = desc[i]

            offset += n_keypoints_level

        flat_keypoints = [kp for level_kps in all_keypoints for kp in level_kps]

        return flat_keypoints, descriptors

    def compute_descriptors(self, image, keypoints, descriptors):
        for i, kp in enumerate(keypoints):
            self.compute_orb_descriptor(kp, image, descriptors[i])

    def compute_orb_descriptor(self, kp, image, desc):
        angle = np.deg2rad(kp.angle)
        a = np.cos(angle)
        b = np.sin(angle)

        center = (int(round(kp.pt[1])), int(round(kp.pt[0])))

        pattern = self.get_bit_pattern()

        for i in range(32):
            t0 = self.get_value(image, center, pattern[i*16], a, b)
            t1 = self.get_value(image, center, pattern[i*16+1], a, b)
            val = t0 < t1

            t0 = self.get_value(image, center, pattern[i*16+2], a, b)
            t1 = self.get_value(image, center, pattern[i*16+3], a, b)
            val |= (t0 < t1) << 1

            t0 = self.get_value(image, center, pattern[i*16+4], a, b)
            t1 = self.get_value(image, center, pattern[i*16+5], a, b)
            val |= (t0 < t1) << 2

            t0 = self.get_value(image, center, pattern[i*16+6], a, b)
            t1 = self.get_value(image, center, pattern[i*16+7], a, b)
            val |= (t0 < t1) << 3

            t0 = self.get_value(image, center, pattern[i*16+8], a, b)
            t1 = self.get_value(image, center, pattern[i*16+9], a, b)
            val |= (t0 < t1) << 4

            t0 = self.get_value(image, center, pattern[i*16+10], a, b)
            t1 = self.get_value(image, center, pattern[i*16+11], a, b)
            val |= (t0 < t1) << 5

            t0 = self.get_value(image, center, pattern[i*16+12], a, b)
            t1 = self.get_value(image, center, pattern[i*16+13], a, b)
            val |= (t0 < t1) << 6

            t0 = self.get_value(image, center, pattern[i*16+14], a, b)
            t1 = self.get_value(image, center, pattern[i*16+15], a, b)
            val |= (t0 < t1) << 7

            desc[i] = val

    def get_value(self, image, center, p, a, b):
        return image[center[0] + int(round(p[0]*b + p[1]*a)), center[1] + int(round(p[0]*a - p[1]*b))]

    def get_bit_pattern(self):
        return np.array([
            [8,-3], [9,5], [4,2], [7,-12], [-11,9], [-8,2], [7,-12], [12,-13],
            [2,-13], [2,12], [1,-7], [1,6], [-2,-10], [-2,-4], [-13,-13], [-11,-8],
            [-13,-3], [-12,-9], [10,4], [11,9], [-13,-8], [-8,-9], [-11,7], [-9,12],
            [7,7], [12,6], [-4,-5], [-3,0], [-13,2], [-12,-3], [-9,0], [-7,5],
            [12,-6], [12,-1], [-3,6], [-2,12], [-6,-13], [-4,-8], [11,-13], [12,-8],
            [4,7], [5,1], [5,-3], [10,-3], [3,-7], [6,12], [-8,-7], [-6,-2],
            [-2,11], [-1,-10], [-13,12], [-8,10], [-7,3], [-5,-3], [-4,2], [-3,7],
            [-10,-12], [-6,11], [5,-12], [6,-7], [5,-6], [7,-1], [1,0], [4,-5],
            [9,11], [11,-13], [4,7], [4,12], [2,-1], [4,4], [-4,-12], [-2,7],
            [-8,-5], [-7,-10], [4,11], [9,12], [0,-8], [1,-13], [-13,-2], [-8,2],
            [-3,-2], [-2,3], [-6,9], [-4,-9], [8,12], [10,7], [0,9], [1,3],
            [7,-5], [11,-10], [-13,-6], [-11,0], [10,7], [12,1], [-6,-3], [-6,12],
            [10,-9], [12,-4], [-13,8], [-8,-12], [-13,0], [-8,-4], [3,3], [7,8],
            [5,7], [10,-7], [-1,7], [1,-12], [3,-10], [5,6], [2,-4], [3,-10],
            [-13,0], [-13,5], [-13,-7], [-12,12], [-13,3], [-11,8], [-7,12], [-4,7],
            [6,-10], [12,8], [-9,-1], [-7,-6], [-2,-5], [0,12], [-12,5], [-7,5],
            [3,-10], [8,-13], [-7,-7], [-4,5], [-3,-2], [-1,-7], [2,9], [5,-11],
            [-11,-13], [-5,-13], [-1,6], [0,-1], [5,-3], [5,2], [-4,-13], [-4,12],
            [-9,-6], [-9,6], [-12,-10], [-8,-4], [10,2], [12,-3], [7,12], [12,12],
            [-7,-13], [-6,5], [-4,9], [-3,4], [7,-1], [12,2], [-7,6], [-5,1],
            [-13,11], [-12,5], [-3,7], [-2,-6], [7,-8], [12,-7], [-13,-7], [-11,-12],
            [1,-3], [12,12], [2,-6], [3,0], [-4,3], [-2,-13], [-1,-13], [1,9],
            [7,1], [8,-6], [1,-1], [3,12], [9,1], [12,6], [-1,-9], [-1,3],
            [-13,-13], [-10,5], [7,7], [10,12], [12,-5], [12,9], [6,3], [7,11],
            [5,-13], [6,10], [2,-12], [2,3], [3,8], [4,-6], [2,6], [12,-13],
            [9,-12], [10,3], [-8,4], [-7,9], [-11,12], [-4,-6], [1,12], [2,-8],
            [6,-9], [7,-4], [2,3], [3,-2], [6,3], [11,0], [3,-3], [8,-8],
            [7,8], [9,3], [-11,-5], [-6,-4], [-10,11], [-5,10], [-5,-8], [-3,12],
            [-10,5], [-9,0], [8,-1], [12,-6], [4,-6], [6,-11], [-10,12], [-8,7],
            [4,-2], [6,7], [-2,0], [-2,12], [-5,-8], [-5,2], [7,-6], [10,12],
            [-9,-13], [-8,-8], [-5,-13], [-5,-2], [8,-8], [9,-13], [-9,-11], [-9,0],
            [1,-8], [1,-2], [7,-4], [9,1], [-2,1], [-1,-4], [11,-6], [12,-11],
            [-12,-9], [-6,4], [3,7], [7,12], [5,5], [10,8], [0,-4], [2,8],
            [-9,12], [-5,-13], [0,7], [2,12], [-1,2], [1,7], [5,11], [7,-9],
            [3,5], [6,-8], [-13,-4], [-8,9], [-5,9], [-3,-3], [-4,-7], [-3,-12],
            [6,5], [8,0], [-7,6], [-6,12], [-13,6], [-5,-2], [1,-10], [3,10],
            [4,1], [8,-4], [-2,-2], [2,-13], [2,-12], [12,12], [-2,-13], [0,-6],
            [4,1], [9,3], [-6,-10], [-3,-5], [-3,-13], [-1,1], [7,5], [12,-11],
            [4,-2], [5,-7], [-13,9], [-9,-5], [7,1], [8,6], [7,-8], [7,6],
            [-7,-4], [-7,1], [-8,11], [-7,-8], [-13,6], [-12,-8], [2,4], [3,9],
            [10,-5], [12,3], [-6,-5], [-6,7], [8,-3], [9,-8], [2,-12], [2,8],
            [-11,-2], [-10,3], [-12,-13], [-7,-9], [-11,0], [-10,-5], [5,-3], [11,8],
            [-2,-13], [-1,12], [-1,-8], [0,9], [-13,-11], [-12,-5], [-10,-2], [-10,11],
            [-3,9], [-2,-13], [2,-3], [3,2], [-9,-13], [-4,0], [-4,6], [-3,-10],
            [-4,12], [-2,-7], [-6,-11], [-4,9], [6,-3], [6,11], [-13,11], [-5,5],
            [11,11], [12,6], [7,-5], [12,-2], [-1,12], [0,7], [-4,-8], [-3,-2],
            [-7,1], [-6,7], [-13,-12], [-8,-13], [-7,-2], [-6,-8], [-8,5], [-6,-9],
            [-5,-1], [-4,5], [-13,7], [-8,10], [1,5], [5,-13], [1,0], [10,-13],
            [9,12], [10,-1], [5,-8], [10,-9], [-1,11], [1,-13], [-9,-3], [-6,2],
            [-1,-10], [1,12], [-13,1], [-8,-10], [8,-11], [10,-6], [2,-13], [3,-6],
            [7,-13], [12,-9], [-10,-10], [-5,-7], [-10,-8], [-8,-13], [4,-6], [8,5],
            [3,12], [8,-13], [-4,2], [-3,-3], [5,-13], [10,-12], [4,-13], [5,-1],
            [-9,9], [-4,3], [0,3], [3,-9], [-12,1], [-6,1], [3,2], [4,-8],
            [-10,-10], [-10,9], [8,-13], [12,12], [-8,-12], [-6,-5], [2,2], [3,7],
            [10,6], [11,-8], [6,8], [8,-12], [-7,10], [-6,5], [-3,-9], [-3,9],
            [-1,-13], [-1,5], [-3,-7], [-3,4], [-8,-2], [-8,3], [4,2], [12,12],
            [2,-5], [3,11], [6,-9], [11,-13], [3,-1], [7,12], [11,-1], [12,4],
            [-3,0], [-3,6], [4,-11], [4,12], [2,-4], [2,1], [-10,-6], [-8,1],
            [-13,7], [-11,1], [-13,12], [-11,-13], [6,0], [11,-13], [0,-1], [1,4],
            [-13,3], [-9,-2], [-9,8], [-6,-3], [-13,-6], [-8,-2], [5,-9], [8,10],
            [2,7], [3,-9], [-1,-6], [-1,-1], [9,5], [11,-2], [11,-3], [12,-8],
            [3,0], [3,5], [-1,4], [0,10], [3,-6], [4,5], [-13,0], [-10,5],
            [5,8], [12,11], [8,9], [9,-6], [7,-4], [8,-12], [-10,4], [-10,9],
            [7,3], [12,4], [9,-7], [10,-2], [7,0], [12,-2], [-1,-6], [0,-11],
            [-13,-12], [-8,-13], [-7,-2], [-6,-8], [-8,5], [-6,-9],
        ], dtype=np.int32).reshape((-1, 2))
