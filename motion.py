"""Continuous trajectories and camera used by the Cycles scene and the title composite."""
import numpy as np

FPS = 30
END = 480
STAR_Z = 6.54
FOCAL_RATIO = 1130 / 768


def smooth(value):
    value = np.clip(value, 0, 1)
    return value * value * (3 - 2 * value)


def camera_at(t):
    angle = -.35 + .60 * smooth(t / 16)
    ending = smooth((t - 10.2) / 4.1)
    distance = 16.1 - 3.85 * smooth(t / 10) + 3.4 * ending
    camera = np.array([
        np.sin(angle) * distance,
        -np.cos(angle) * distance,
        3.1 + 1.7*smooth(t/16) + 2.8*ending,
    ])
    target = np.array([.43*ending, 0., 2.52+.77*smooth(t/7)-.10*ending])
    return camera, target


def project(point, t, width, height):
    camera, target = camera_at(t)
    forward = target - camera
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    p = np.asarray(point) - camera
    focal = FOCAL_RATIO * height
    return width/2 + focal*(p @ right)/(p @ forward), height/2 - focal*(p @ up)/(p @ forward)


def spiral(s, phase):
    radius = 2.42*(1-s)**.77+.08
    angle = 2*np.pi*4.6*s+phase
    return np.column_stack((radius*np.cos(angle), radius*np.sin(angle), .2+6.25*s))


class Particles:
    def __init__(self, count=18_000):
        rng = np.random.default_rng(1225)
        self.h = rng.uniform(0, 1, count)**1.3
        self.angle = rng.uniform(0, 2*np.pi, count)
        self.radius = (2.30*(1-self.h)**.85 * (.62+.38*np.mod((1-self.h)*11,1))
                       * rng.uniform(.44,1,count)**.4)
        self.start = .12+4.65*self.h+rng.uniform(0,.72,count)
        self.duration = 1.10+rng.uniform(0,.72,count)
        self.weight = rng.uniform(.22,1.1,count)**2
        large = rng.random(count) < .025
        self.band = np.where(large, 2, np.where(self.weight > .51, 1, 0))
        self.background = rng.uniform([-6,-5,-.5],[6,8,10],(420,3))
        self.orbit = rng.uniform(0,2*np.pi,1000)
        self.ring_radius = rng.choice([1.55,2.17,2.68],1000) + rng.normal(0,.035,1000)
        self.size = (.0048 + .010*np.sqrt(self.weight)) * np.where(large, 1.6, 1)

    def at(self, t):
        u = smooth((t-self.start)/self.duration)
        theta = self.angle+t*.29-(1-u)*(2.2+3.0*self.h)
        radius = self.radius*u+(1-u)*(.44+1.05*self.h)
        xyz = np.column_stack((radius*np.cos(theta),radius*np.sin(theta),.18+6.0*self.h*u))
        reveal = np.sqrt(smooth((t-self.start)/.44))
        twinkle = 1+.045*np.sin(self.angle*4+t*3)
        return xyz, self.size*reveal*twinkle

    def rings_at(self, t):
        angle = self.orbit+t*.34
        return np.column_stack((self.ring_radius*np.cos(angle),self.ring_radius*np.sin(angle),
                                np.full(len(angle),.08)))
