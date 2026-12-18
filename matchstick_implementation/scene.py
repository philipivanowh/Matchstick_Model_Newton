# Usage: ./run.sh matchstick_implementation/scene.py

import argparse
import math
import os

import numpy as np
import warp as wp

import polyscope as ps


import utils as su

RAMP_ANGLE_DEG = 20.0

def build_scene():
    builder = su.new_builder()
    

    builder.begin_world()
    ramp = su.Ramp(builder, RAMP_ANGLE_DEG, width=16.0, length=24.0)

    builder.end_world()

def run_viewer(seconds):
    ps.init()

    ps.register_point_cloud

    ps.show()

# def run_viewer(seconds):

#     from newton.viewer import ViewerViser

#     model, solver, ms, worlds = build_scene([name])

#     viewer = ViewerViser(port=8080)

#     viewer.set_model()

#     #Make camera look down the slope
#     su.face_slope(viewer, ramp, target_uv=CAMERA_TARGET_UV, back=CAMERA_BACk, up=CAMERA_UP, side=CAMERA_SIDE)

#     su.simulate(model, solver, seconds, viewer=viewer, on_frame=lambda v: v.log)

#     viewer.close()

#     ap = argparse.ArgumentParser()

#     args = ap.parse_args()

#     if args.viewer:
#         run_viewer(args.seconds)
    
