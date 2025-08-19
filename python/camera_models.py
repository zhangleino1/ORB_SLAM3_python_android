import numpy as np

class GeometricCamera:
    def __init__(self, parameters):
        self.parameters = parameters

class Pinhole(GeometricCamera):
    def __init__(self, parameters):
        super().__init__(parameters)
        assert len(self.parameters) == 4, "Pinhole camera model requires 4 parameters"
        self.fx = self.parameters[0]
        self.fy = self.parameters[1]
        self.cx = self.parameters[2]
        self.cy = self.parameters[3]

    def project(self, p3d):
        x = p3d[0] / p3d[2]
        y = p3d[1] / p3d[2]
        return np.array([self.fx * x + self.cx, self.fy * y + self.cy])

    def unproject(self, p2d):
        x = (p2d[0] - self.cx) / self.fx
        y = (p2d[1] - self.cy) / self.fy
        return np.array([x, y, 1.0])

class KannalaBrandt8(GeometricCamera):
    def __init__(self, parameters, precision=1e-6):
        super().__init__(parameters)
        assert len(self.parameters) == 8, "KannalaBrandt8 camera model requires 8 parameters"
        self.fx = self.parameters[0]
        self.fy = self.parameters[1]
        self.cx = self.parameters[2]
        self.cy = self.parameters[3]
        self.k0 = self.parameters[4]
        self.k1 = self.parameters[5]
        self.k2 = self.parameters[6]
        self.k3 = self.parameters[7]
        self.precision = precision

    def project(self, p3d):
        r = np.sqrt(p3d[0]**2 + p3d[1]**2)
        theta = np.arctan2(r, p3d[2])

        theta2 = theta**2
        theta4 = theta2**2
        theta6 = theta4 * theta2
        theta8 = theta4**2

        r_dist = theta * (1 + self.k0*theta2 + self.k1*theta4 + self.k2*theta6 + self.k3*theta8)

        u = self.fx * r_dist * p3d[0]/r + self.cx
        v = self.fy * r_dist * p3d[1]/r + self.cy

        return np.array([u, v])

    def unproject(self, p2d):
        u_dist = (p2d[0] - self.cx) / self.fx
        v_dist = (p2d[1] - self.cy) / self.fy

        r_dist = np.sqrt(u_dist**2 + v_dist**2)

        theta = r_dist
        for _ in range(10):
            theta2 = theta**2
            theta4 = theta2**2
            theta6 = theta4 * theta2
            theta8 = theta4**2
            f_theta = theta * (1 + self.k0*theta2 + self.k1*theta4 + self.k2*theta6 + self.k3*theta8) - r_dist
            f_prime_theta = 1 + 3*self.k0*theta2 + 5*self.k1*theta4 + 7*self.k2*theta6 + 9*self.k3*theta8
            theta = theta - f_theta / f_prime_theta

        x = np.sin(theta) * u_dist / r_dist
        y = np.sin(theta) * v_dist / r_dist
        z = np.cos(theta)

        return np.array([x, y, z])
