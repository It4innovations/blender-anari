# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Compares the evaluation of nodes (anari_render.svm) with Cycles.

    blender -b --factory-startup -noaudio --python-exit-code 1 \
        --python tests/blender_test_svm.py -- [--filter <text>] [--verbose]

Cycles renders a plane with one sample, the outputs of the nodes go to AOVs. The positions (and
the other coordinates) at which Cycles evaluated the shader are AOVs too: the nodes are evaluated
at exactly the same points. Worlds are rendered with a panoramic camera in the same way.
"""

import argparse
import math
import os
import shutil
import sys
import tempfile
import time
import types

import bpy
import numpy as np
import OpenImageIO as oiio

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
package = types.ModuleType("anari_render")
package.__path__ = [os.path.join(ROOT, "anari_render")]
sys.modules["anari_render"] = package

from anari_render import svm  # noqa: E402
from anari_render.graph import builder, simplify  # noqa: E402

arguments = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
parser = argparse.ArgumentParser()
parser.add_argument("--filter", default="")
parser.add_argument("--verbose", action="store_true")
args = parser.parse_args(arguments)

SIZE = 64
GROUP = 20
TEMPORARY = tempfile.mkdtemp(prefix="svm_test_")
SMOOTH = 1e-3
# A few points next to a discontinuity may be on the other side of it.
STEP = None


class Config:
    def __init__(self, name, node_type, output, settings=None, inputs=None, links=None,
                 tolerance=SMOOTH):
        self.name = name
        self.node_type = node_type
        self.output = output
        self.settings = settings or {}
        self.inputs = inputs or {}
        # Input to the name of a source, see `add_sources`.
        self.links = {} if links is None else links
        self.tolerance = tolerance


configs = []


def add(name, node_type, outputs, settings=None, inputs=None, links=None, tolerance=SMOOTH):
    for output in ([outputs] if isinstance(outputs, (str, int)) else outputs):
        configs.append(Config("{:s} > {!s}".format(name, output), node_type, output, settings,
                              inputs, links, tolerance))


def socket(sockets, key):
    if isinstance(key, int):
        return sockets[key]
    for sock in sockets:
        if sock.identifier == key and sock.enabled:
            return sock
    for sock in sockets:
        if sock.name == key and sock.enabled:
            return sock
    raise KeyError(key)


def define_textures():
    P = {"Vector": "P"}
    for dims in ("1D", "2D", "3D", "4D"):
        for kind in ('MULTIFRACTAL', 'FBM', 'HYBRID_MULTIFRACTAL', 'RIDGED_MULTIFRACTAL',
                     'HETERO_TERRAIN'):
            add("noise {:s} {:s}".format(dims, kind), 'ShaderNodeTexNoise', ("Fac", "Color"),
                {"noise_dimensions": dims, "noise_type": kind, "normalize": kind != 'FBM'},
                {"Scale": 3.7, "Detail": 3.4, "Roughness": 0.6, "Lacunarity": 2.2,
                 "Offset": 0.3, "Gain": 1.2, "Distortion": 0.4},
                {"Vector": "P", "W": "fac"})
    add("noise normalized", 'ShaderNodeTexNoise', ("Fac", "Color"), {}, {"Scale": 5.0}, P)
    add("noise detail 0", 'ShaderNodeTexNoise', "Fac", {}, {"Scale": 5.0, "Detail": 0.0}, P)
    add("noise all linked", 'ShaderNodeTexNoise', ("Fac", "Color"), {}, {"Scale": 5.0},
        {"Vector": "P", "Detail": "fac5", "Roughness": "fac", "Distortion": "fac",
         "Lacunarity": "fac5"})
    for kind in ('MULTIFRACTAL', 'HYBRID_MULTIFRACTAL', 'RIDGED_MULTIFRACTAL', 'HETERO_TERRAIN'):
        add("noise linked detail {:s}".format(kind), 'ShaderNodeTexNoise', "Fac",
            {"noise_type": kind}, {"Scale": 5.0, "Offset": 0.5, "Gain": 1.3},
            {"Vector": "P", "Detail": "fac5"})
    add("noise large scale", 'ShaderNodeTexNoise', "Fac", {}, {"Scale": 1e6, "Detail": 1.0}, P,
        tolerance=1e-2)
    add("noise generated", 'ShaderNodeTexNoise', "Fac", {}, {"Scale": 4.0}, {})

    for dims in ("1D", "2D", "3D", "4D"):
        for feature in ('F1', 'F2', 'SMOOTH_F1', 'DISTANCE_TO_EDGE', 'N_SPHERE_RADIUS'):
            outputs = {'DISTANCE_TO_EDGE': ("Distance",), 'N_SPHERE_RADIUS': ("Radius",)}.get(
                feature, ("Distance", "Color", "Position", "W"))
            outputs = [o for o in outputs if not (o == "W" and dims not in {"1D", "4D"}) and
                       not (o == "Position" and dims == "1D")]
            add("voronoi {:s} {:s}".format(dims, feature), 'ShaderNodeTexVoronoi', outputs,
                {"voronoi_dimensions": dims, "feature": feature},
                {"Scale": 3.3, "Smoothness": 0.7, "Randomness": 0.9},
                {"Vector": "P", "W": "fac"},
                STEP if feature in {'F1', 'F2', 'N_SPHERE_RADIUS'} else SMOOTH)
    for metric in ('MANHATTAN', 'CHEBYCHEV', 'MINKOWSKI'):
        for feature in ('F1', 'F2', 'SMOOTH_F1'):
            add("voronoi {:s} {:s}".format(metric, feature), 'ShaderNodeTexVoronoi',
                ("Distance", "Color"),
                {"voronoi_dimensions": "3D", "feature": feature, "distance": metric},
                {"Scale": 3.3, "Smoothness": 0.7, "Exponent": 1.7}, P,
                STEP if feature != 'SMOOTH_F1' else SMOOTH)
    for normalize in (False, True):
        for feature in ('F1', 'F2', 'SMOOTH_F1', 'DISTANCE_TO_EDGE'):
            add("voronoi fractal {:s} {!s}".format(feature, normalize), 'ShaderNodeTexVoronoi',
                ("Distance",) if feature == 'DISTANCE_TO_EDGE' else
                ("Distance", "Color", "Position"),
                {"voronoi_dimensions": "2D" if normalize else "3D", "feature": feature,
                 "normalize": normalize},
                {"Scale": 2.0, "Detail": 2.6, "Roughness": 0.45, "Lacunarity": 2.3,
                 "Smoothness": 0.5}, P,
                STEP if feature in {'F1', 'F2'} else SMOOTH)
    add("voronoi linked", 'ShaderNodeTexVoronoi', ("Distance", "Color"), {}, {"Scale": 4.0},
        {"Vector": "P", "Detail": "fac5", "Roughness": "fac", "Randomness": "fac"},
        tolerance=STEP)
    add("voronoi smooth zero", 'ShaderNodeTexVoronoi', "Distance", {"feature": 'SMOOTH_F1'},
        {"Smoothness": 0.0}, P)

    for kind in ("2D", "3D"):
        add("gabor " + kind, 'ShaderNodeTexGabor', ("Value", "Phase", "Intensity"),
            {"gabor_type": kind}, {"Scale": 2.0, "Anisotropy": 0.4}, P)
        add("gabor anisotropic " + kind, 'ShaderNodeTexGabor', ("Value",),
            {"gabor_type": kind}, {"Scale": 3.0, "Anisotropy": 1.0, "Frequency": 3.0}, P)
    add("gabor linked", 'ShaderNodeTexGabor', ("Value",), {}, {"Scale": 3.0},
        {"Vector": "P", "Frequency": "fac5", "Anisotropy": "fac"})

    for wave_type in ('BANDS', 'RINGS'):
        for profile in ('SIN', 'SAW', 'TRI'):
            for direction in ('X', 'DIAGONAL' if wave_type == 'BANDS' else 'SPHERICAL'):
                add("wave {:s} {:s} {:s}".format(wave_type, profile, direction),
                    'ShaderNodeTexWave', ("Fac",),
                    {"wave_type": wave_type, "wave_profile": profile,
                     ("bands_direction" if wave_type == 'BANDS' else "rings_direction"):
                     direction},
                    {"Scale": 1.3, "Distortion": 1.5, "Detail": 2.5, "Detail Scale": 1.7,
                     "Detail Roughness": 0.6, "Phase Offset": 0.4}, P,
                    STEP if profile == 'SAW' else SMOOTH)
    add("wave plain", 'ShaderNodeTexWave', "Color", {}, {"Scale": 2.0}, P)
    for depth in range(11):
        add("magic {:d}".format(depth), 'ShaderNodeTexMagic', "Color", {"turbulence_depth": depth},
            {"Scale": 2.0, "Distortion": 1.3}, P, 5e-3)
    add("checker", 'ShaderNodeTexChecker', ("Color", "Fac"), {},
        {"Scale": 3.7, "Color1": (0.1, 0.2, 0.9, 1.0), "Color2": (0.8, 0.5, 0.3, 1.0)}, P, STEP)
    for smooth in (0.0, 0.4):
        add("brick {:g}".format(smooth), 'ShaderNodeTexBrick', ("Color", "Fac"),
            {"offset": 0.4, "offset_frequency": 3, "squash": 0.7, "squash_frequency": 2},
            {"Scale": 3.0, "Color1": (0.1, 0.2, 0.9, 1.0), "Color2": (0.8, 0.5, 0.3, 1.0),
             "Mortar": (0.0, 0.3, 0.1, 1.0), "Mortar Smooth": smooth, "Bias": 0.1,
             "Mortar Size": 0.05}, P, STEP)
    for dims in ("1D", "2D", "3D", "4D"):
        add("white noise " + dims, 'ShaderNodeTexWhiteNoise', ("Value", "Color"),
            {"noise_dimensions": dims}, {}, {"Vector": "P", "W": "fac"})
    for kind in ('LINEAR', 'QUADRATIC', 'EASING', 'DIAGONAL', 'SPHERICAL', 'QUADRATIC_SPHERE',
                 'RADIAL'):
        add("gradient " + kind, 'ShaderNodeTexGradient', ("Color", "Fac"),
            {"gradient_type": kind}, {}, P)
    for normalize in (False, True):
        for sides in (2.0, 5.0, 4.7):
            for roundness in (0.0, 0.35, 1.0):
                add("radial {!s} {:g} {:g}".format(normalize, sides, roundness),
                    'ShaderNodeRadialTiling',
                    ("Segment Coordinates", "Segment ID", "Segment Width", "Segment Rotation"),
                    {"normalize": normalize}, {"Sides": sides, "Roundness": roundness}, P,
                    STEP)


def define_math():
    for operation in ('ADD', 'SUBTRACT', 'MULTIPLY', 'DIVIDE', 'MULTIPLY_ADD', 'POWER',
                      'LOGARITHM', 'SQRT', 'INVERSE_SQRT', 'ABSOLUTE', 'EXPONENT', 'MINIMUM',
                      'MAXIMUM', 'LESS_THAN', 'GREATER_THAN', 'SIGN', 'COMPARE', 'SMOOTH_MIN',
                      'SMOOTH_MAX', 'ROUND', 'FLOOR', 'CEIL', 'TRUNC', 'FRACT', 'MODULO',
                      'FLOORED_MODULO', 'WRAP', 'SNAP', 'PINGPONG', 'SINE', 'COSINE', 'TANGENT',
                      'ARCSINE', 'ARCCOSINE', 'ARCTANGENT', 'ARCTAN2', 'SINH', 'COSH', 'TANH',
                      'RADIANS', 'DEGREES'):
        add("math " + operation, 'ShaderNodeMath', "Value", {"operation": operation},
            {"Value_001": 0.7, "Value_002": 0.3}, {"Value": "x", "Value_001": "y"}, STEP)
    add("math clamp", 'ShaderNodeMath', "Value", {"use_clamp": True}, {}, {"Value": "x"})
    for operation in ('ADD', 'SUBTRACT', 'MULTIPLY', 'DIVIDE', 'MULTIPLY_ADD', 'CROSS_PRODUCT',
                      'PROJECT', 'REFLECT', 'REFRACT', 'FACEFORWARD', 'DOT_PRODUCT', 'DISTANCE',
                      'LENGTH', 'SCALE', 'NORMALIZE', 'ABSOLUTE', 'POWER', 'SIGN', 'MINIMUM',
                      'MAXIMUM', 'ROUND', 'FLOOR', 'CEIL', 'FRACTION', 'MODULO', 'WRAP', 'SNAP',
                      'SINE', 'COSINE', 'TANGENT'):
        output = "Value" if operation in {'DOT_PRODUCT', 'DISTANCE', 'LENGTH'} else "Vector"
        add("vector math " + operation, 'ShaderNodeVectorMath', output, {"operation": operation},
            {"Vector_002": (0.3, 0.4, 0.5), "Scale": 0.8},
            {"Vector": "color", "Vector_001": "P"}, STEP)
    for blend in ('MIX', 'DARKEN', 'MULTIPLY', 'BURN', 'LIGHTEN', 'SCREEN', 'DODGE', 'ADD',
                  'OVERLAY', 'SOFT_LIGHT', 'LINEAR_LIGHT', 'DIFFERENCE', 'EXCLUSION', 'SUBTRACT',
                  'DIVIDE', 'HUE', 'SATURATION', 'COLOR', 'VALUE'):
        add("mix " + blend, 'ShaderNodeMix', "Result_Color",
            {"data_type": 'RGBA', "blend_type": blend}, {},
            {"Factor_Float": "fac", "A_Color": "color", "B_Color": "color2"})
        add("mix clamp " + blend, 'ShaderNodeMix', "Result_Color",
            {"data_type": 'RGBA', "blend_type": blend, "clamp_factor": False,
             "clamp_result": True}, {},
            {"Factor_Float": "x", "A_Color": "color", "B_Color": "color2"})
    add("mix rgb legacy", 'ShaderNodeMixRGB', "Color", {"blend_type": 'SCREEN', "use_clamp": True},
        {}, {"Fac": "x", "Color1": "color", "Color2": "color2"})
    add("mix float", 'ShaderNodeMix', "Result_Float", {}, {},
        {"Factor_Float": "fac", "A_Float": "x", "B_Float": "y"})
    add("mix vector", 'ShaderNodeMix', "Result_Vector", {"data_type": 'VECTOR'}, {},
        {"Factor_Float": "fac", "A_Vector": "P", "B_Vector": "color"})
    add("mix vector non uniform", 'ShaderNodeMix', "Result_Vector",
        {"data_type": 'VECTOR', "factor_mode": 'NON_UNIFORM'}, {},
        {"Factor_Vector": "color2", "A_Vector": "P", "B_Vector": "color"})
    for interpolation in ('LINEAR', 'STEPPED', 'SMOOTHSTEP', 'SMOOTHERSTEP'):
        for use_clamp in (False, True):
            add("map range {:s} {!s}".format(interpolation, use_clamp), 'ShaderNodeMapRange',
                "Result", {"interpolation_type": interpolation, "clamp": use_clamp},
                {"From Min": 0.2, "From Max": 0.7, "To Min": 1.5, "To Max": -0.4, "Steps": 5.0},
                {"Value": "x"}, STEP if interpolation == 'STEPPED' else SMOOTH)
            add("map range vector {:s} {!s}".format(interpolation, use_clamp),
                'ShaderNodeMapRange', "Vector",
                {"interpolation_type": interpolation, "clamp": use_clamp,
                 "data_type": 'FLOAT_VECTOR'},
                {"From_Min_FLOAT3": (0.2, 0.1, 0.3), "From_Max_FLOAT3": (0.7, 0.9, 0.5),
                 "To_Min_FLOAT3": (1.5, 0.0, 0.2), "To_Max_FLOAT3": (-0.4, 1.0, 0.9)},
                {"Vector": "P"}, STEP if interpolation == 'STEPPED' else SMOOTH)
    for kind in ('MINMAX', 'RANGE'):
        add("clamp " + kind, 'ShaderNodeClamp', "Result", {"clamp_type": kind},
            {"Min": 0.6, "Max": 0.2}, {"Value": "x"})
    for kind in ('POINT', 'TEXTURE', 'VECTOR', 'NORMAL'):
        add("mapping " + kind, 'ShaderNodeMapping', "Vector", {"vector_type": kind},
            {"Location": (0.1, 0.2, 0.3), "Rotation": (0.3, 0.5, 1.1), "Scale": (1.5, 0.7, -2.0)},
            {"Vector": "P"})
    for kind in ('AXIS_ANGLE', 'X_AXIS', 'Y_AXIS', 'Z_AXIS', 'EULER_XYZ'):
        for invert in (False, True):
            add("vector rotate {:s} {!s}".format(kind, invert), 'ShaderNodeVectorRotate', "Vector",
                {"rotation_type": kind, "invert": invert},
                {"Center": (0.1, 0.2, 0.3), "Axis": (1.0, 0.4, 0.2), "Angle": 0.7,
                 "Rotation": (0.3, 0.5, 1.1)}, {"Vector": "P"})
    for kind in ('VECTOR', 'POINT', 'NORMAL'):
        for a in ('WORLD', 'OBJECT', 'CAMERA'):
            for b in ('WORLD', 'OBJECT', 'CAMERA'):
                add("vector transform {:s} {:s} {:s}".format(kind, a, b),
                    'ShaderNodeVectorTransform', "Vector",
                    {"vector_type": kind, "convert_from": a, "convert_to": b}, {},
                    {"Vector": "P"})
    add("invert", 'ShaderNodeInvert', "Color", {}, {}, {"Fac": "fac", "Color": "color"})
    add("gamma", 'ShaderNodeGamma', "Color", {}, {}, {"Color": "P", "Gamma": "fac5"})
    add("gamma zero", 'ShaderNodeGamma', "Color", {}, {"Gamma": 0.0}, {"Color": "P"})
    add("bright contrast", 'ShaderNodeBrightContrast', "Color", {}, {"Bright": 0.1},
        {"Color": "color", "Contrast": "x"})
    add("hsv", 'ShaderNodeHueSaturation', "Color", {}, {"Saturation": 1.6, "Value": 0.8},
        {"Color": "color", "Hue": "fac", "Fac": "y"})
    add("rgb to bw", 'ShaderNodeRGBToBW', "Val", {}, {}, {"Color": "color"})
    for mode in ('RGB', 'HSV', 'HSL'):
        add("separate " + mode, 'ShaderNodeSeparateColor', (0, 1, 2), {"mode": mode}, {},
            {"Color": "color"}, STEP)
        add("combine " + mode, 'ShaderNodeCombineColor', "Color", {"mode": mode}, {},
            {"Red": "x", "Green": "fac", "Blue": "y"}, STEP)
    add("separate xyz", 'ShaderNodeSeparateXYZ', ("X", "Y", "Z"), {}, {}, {"Vector": "P"})
    add("combine xyz", 'ShaderNodeCombineXYZ', "Vector", {}, {"Z": 0.3}, {"X": "x", "Y": "fac"})
    add("blackbody", 'ShaderNodeBlackbody', "Color", {}, {}, {"Temperature": "temperature"}, 2e-3)
    add("wavelength", 'ShaderNodeWavelength', "Color", {}, {}, {"Wavelength": "wavelength"})
    for name, interpolation in (("linear", 'LINEAR'), ("constant", 'CONSTANT'),
                                ("ease", 'EASE'), ("spline", 'B_SPLINE')):
        add("ramp " + name, 'ShaderNodeValToRGB', ("Color", "Alpha"),
            {"ramp": interpolation}, {}, {"Fac": "x"},
            STEP if interpolation == 'CONSTANT' else SMOOTH)
    add("rgb curves", 'ShaderNodeRGBCurve', "Color", {"curve": 4}, {"Fac": 0.8}, {"Color": "P"})
    add("vector curves", 'ShaderNodeVectorCurve', "Vector", {"curve": 3}, {"Fac": 0.8},
        {"Vector": "P"})
    add("float curve", 'ShaderNodeFloatCurve', "Value", {"curve": 1}, {"Factor": 0.9},
        {"Value": "x"})
    add("value", 'ShaderNodeValue', "Value", {"default": 0.37})
    add("rgb", 'ShaderNodeRGB', "Color", {"default": (0.2, 0.5, 0.7, 1.0)})
    add("normal", 'ShaderNodeNormal', ("Normal", "Dot"), {"default": (0.3, 0.5, 0.8)}, {},
        {"Normal": "P"})
    add("light falloff", 'ShaderNodeLightFalloff', ("Quadratic", "Linear", "Constant"), {},
        {"Strength": 3.0, "Smooth": 2.0}, {})


# Type C of a quadrant and type B.
IES_TEXTS = {
    "C": "IESNA:LM-63-2002\n"
         "TILT=NONE\n"
         "1 1000 1.5 4 3 1 2 0 0 0\n"
         "1 1 100\n"
         "0 30 70 180\n"
         "0 40 90\n"
         "1000 800 300 50\n"
         "900 750 320 80\n"
         "600 500 200 20\n",
    "B": "IESNA:LM-63-2002\n"
         "TILT=NONE\n"
         "1 1000 1 3 3 2 2 0 0 0\n"
         "1 1 100\n"
         "0 40 90\n"
         "0 45 90\n"
         "1000 800 300\n"
         "900 750 320\n"
         "600 500 200\n"}


def define_geometry():
    for kind in IES_TEXTS:
        add("ies " + kind, 'ShaderNodeTexIES', "Fac", {"ies": kind}, {"Strength": 0.1},
            {"Vector": "P"}, STEP)
    for output in ("Position", "Normal", "Tangent", "True Normal", "Incoming", "Parametric",
                   "Backfacing", "Random Per Island"):
        add("geometry", 'ShaderNodeNewGeometry', output,
            tolerance=STEP if output in {"Parametric", "Random Per Island"} else SMOOTH)
    for output in ("Generated", "Normal", "UV", "Object", "Camera", "Window", "Reflection"):
        add("texture coordinate", 'ShaderNodeTexCoord', output)
    add("uv map", 'ShaderNodeUVMap', "UV", {"uv_map": "UVMap"})
    add("uv map missing", 'ShaderNodeUVMap', "UV", {"uv_map": "nothing"})
    for name in ("fattr", "vattr", "cattr", "UVMap", "nothing"):
        add("attribute " + name, 'ShaderNodeAttribute', ("Color", "Vector", "Fac", "Alpha"),
            {"attribute_name": name})
    add("color attribute", 'ShaderNodeVertexColor', ("Color", "Alpha"), {"layer_name": "cattr"})
    add("object info", 'ShaderNodeObjectInfo',
        ("Location", "Color", "Alpha", "Object Index", "Material Index"))
    add("camera", 'ShaderNodeCameraData', ("View Vector", "View Z Depth", "View Distance"))
    for output in ("Is Camera Ray", "Is Shadow Ray", "Is Diffuse Ray", "Is Glossy Ray",
                   "Ray Depth", "Diffuse Depth", "Transparent Depth"):
        add("light path", 'ShaderNodeLightPath', output)
    add("fresnel", 'ShaderNodeFresnel', "Fac", {}, {"IOR": 1.45})
    add("fresnel normal", 'ShaderNodeFresnel', "Fac", {}, {"IOR": 1.45}, {"Normal": "nrm"})
    add("layer weight", 'ShaderNodeLayerWeight', ("Fresnel", "Facing"), {}, {"Blend": 0.3})
    add("layer weight normal", 'ShaderNodeLayerWeight', ("Fresnel", "Facing"), {}, {"Blend": 0.7},
        {"Normal": "nrm"})
    add("ao", 'ShaderNodeAmbientOcclusion', ("Color", "AO"), {},
        {"Color": (0.2, 0.5, 0.7, 1.0)})
    add("bevel", 'ShaderNodeBevel', "Normal", {}, {"Radius": 0.0})
    for space in ('TANGENT', 'OBJECT', 'WORLD', 'BLENDER_OBJECT', 'BLENDER_WORLD'):
        add("normal map " + space, 'ShaderNodeNormalMap', "Normal",
            {"space": space, "uv_map": "UVMap"} if space == 'TANGENT' else {"space": space},
            {"Strength": 0.7}, {"Color": "color"})
    for axis in 'XYZ':
        add("tangent " + axis, 'ShaderNodeTangent', "Tangent",
            {"direction_type": 'RADIAL', "axis": axis})
    add("tangent uv", 'ShaderNodeTangent', "Tangent",
        {"direction_type": 'UV_MAP', "uv_map": "UVMap"})
    for kind in ('linear_byte', 'srgb_byte', 'alpha_byte', 'float', 'data'):
        for interpolation in ('Linear', 'Closest', 'Cubic'):
            for extension in ('REPEAT', 'EXTEND', 'CLIP', 'MIRROR'):
                add("image {:s} {:s} {:s}".format(kind, interpolation, extension),
                    'ShaderNodeTexImage', ("Color", "Alpha"),
                    {"image": kind, "interpolation": interpolation, "extension": extension}, {},
                    {"Vector": "wide"},
                    STEP if interpolation == 'Closest' else SMOOTH)
    for projection in ('BOX', 'SPHERE', 'TUBE'):
        add("image " + projection, 'ShaderNodeTexImage', ("Color", "Alpha"),
            {"image": "float", "projection": projection, "projection_blend": 0.3}, {},
            {"Vector": "P"})
    add("image uv", 'ShaderNodeTexImage', "Color", {"image": "float"})
    add("image missing", 'ShaderNodeTexImage', "Color", {})
    for projection in ('EQUIRECTANGULAR', 'MIRROR_BALL'):
        add("environment " + projection, 'ShaderNodeTexEnvironment', "Color",
            {"image": "float", "projection": projection}, {}, {"Vector": "P"})


world_configs = []


def add_world(name, node_type, outputs, settings=None, inputs=None, links=None, tolerance=SMOOTH):
    start = len(configs)
    add(name, node_type, outputs, settings, inputs, links, tolerance)
    world_configs.extend(configs[start:])
    del configs[start:]


def define_world():
    for kind in ('MULTIPLE_SCATTERING', 'SINGLE_SCATTERING'):
        for elevation in (0.02, 0.4, 1.3, -0.1, 2.0):
            add_world("sky {:s} {:g}".format(kind, elevation), 'ShaderNodeTexSky', "Color",
                      {"sky_type": kind, "sun_elevation": elevation, "sun_rotation": 0.7,
                       "sun_disc": False}, tolerance="relative")
        add_world("sky {:s} sun".format(kind), 'ShaderNodeTexSky', "Color",
                  {"sky_type": kind, "sun_elevation": 0.5, "sun_rotation": 4.0, "sun_size": 1.2,
                   "sun_intensity": 0.5}, tolerance="relative")
        add_world("sky {:s} densities".format(kind), 'ShaderNodeTexSky', "Color",
                  {"sky_type": kind, "sun_elevation": 0.3, "altitude": 3000.0, "air_density": 1.7,
                   "aerosol_density": 2.5, "ozone_density": 3.0, "sun_disc": False},
                  tolerance="relative")
    for kind in ('PREETHAM', 'HOSEK_WILKIE'):
        add_world("sky " + kind, 'ShaderNodeTexSky', "Color",
                  {"sky_type": kind, "sun_direction": (0.3, 0.4, 0.866), "turbidity": 3.3,
                   "ground_albedo": 0.4}, tolerance="relative")
    for output in ("Generated", "Normal", "UV", "Object", "Camera", "Reflection"):
        add_world("world texture coordinate", 'ShaderNodeTexCoord', output)
    for output in ("Position", "Normal", "True Normal", "Incoming"):
        add_world("world geometry", 'ShaderNodeNewGeometry', output)
    add_world("world noise", 'ShaderNodeTexNoise', ("Fac", "Color"), {}, {"Scale": 6.0})
    for output in ("Is Camera Ray", "Is Diffuse Ray", "Ray Depth"):
        add_world("world light path", 'ShaderNodeLightPath', output)
    for projection in ('EQUIRECTANGULAR', 'MIRROR_BALL'):
        add_world("world environment " + projection, 'ShaderNodeTexEnvironment', "Color",
                  {"image": "float", "projection": projection},
                  tolerance=STEP if projection == 'MIRROR_BALL' else SMOOTH)


# ------------------------------------------------------------------------------------------------
# The scene.

def make_images():
    rng = np.random.default_rng(7)
    result = {}
    for name in ("linear_byte", "srgb_byte", "alpha_byte", "float", "data"):
        image = bpy.data.images.new(name, 16, 12, alpha=True, float_buffer=name == "float")
        pixels = rng.random((12, 16, 4)).astype(np.float32)
        if name != "alpha_byte":
            pixels[:, :, 3] = 1.0
        if name == "float":
            pixels[:, :, :3] *= 3.0
        if name in {"data", "linear_byte"}:
            image.colorspace_settings.name = (
                "Non-Color" if name == "data" else "Linear Rec.709")
        image.pixels.foreach_set(pixels.ravel())
        image.update()
        image.pack()
        result[name] = image
    return result


def make_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 1
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.pixel_filter_type = 'BOX'
    scene.cycles.filter_width = 1.0
    scene.cycles.max_bounces = 0
    scene.render.resolution_x = scene.render.resolution_y = SIZE
    scene.render.resolution_percentage = 100
    scene.view_settings.view_transform = 'Raw'
    settings = scene.render.image_settings
    settings.media_type = 'MULTI_LAYER_IMAGE'
    settings.file_format = 'OPEN_EXR_MULTILAYER'
    settings.color_depth = '32'
    settings.exr_codec = 'NONE'
    mesh = bpy.data.meshes.new("plane")
    mesh.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0.4), (-1, 1, 0.4)], [],
                     [(0, 1, 2), (0, 2, 3)])
    uv = mesh.uv_layers.new(name="UVMap")
    uv.data.foreach_set("uv", (0.1, 0.0, 1.0, 0.1, 0.9, 1.2,
                                     0.1, 0.0, 0.9, 1.2, 0.0, 1.0))
    layer = mesh.attributes.new("fattr", 'FLOAT', 'POINT')
    layer.data.foreach_set("value", (0.1, 0.5, 0.9, 0.3))
    layer = mesh.attributes.new("vattr", 'FLOAT_VECTOR', 'POINT')
    layer.data.foreach_set("vector", np.arange(12, dtype=np.float32) * 0.1)
    layer = mesh.attributes.new("cattr", 'FLOAT_COLOR', 'POINT')
    layer.data.foreach_set("color", np.linspace(0.05, 1.0, 16, dtype=np.float32))
    mesh.color_attributes.active_color = layer
    plane = bpy.data.objects.new("plane", mesh)
    plane.location = (0.3, 0.2, -0.1)
    plane.rotation_euler = (0.3, 0.2, 0.5)
    plane.scale = (1.5, 1.4, 1.1)
    plane.color = (0.2, 0.4, 0.6, 0.8)
    plane.pass_index = 5
    scene.collection.objects.link(plane)
    camera = bpy.data.cameras.new("camera")
    camera.type = 'ORTHO'
    camera.ortho_scale = 1.6
    camera_object = bpy.data.objects.new("camera", camera)
    camera_object.location = (0.3, 0.2, 5.0)
    camera_object.rotation_euler = (0.05, 0.1, 0.2)
    scene.collection.objects.link(camera_object)
    scene.camera = camera_object
    return scene, plane


def add_sources(tree, is_world):
    """Sockets the configurations are linked to."""
    nodes = tree.nodes
    links = tree.links
    geometry = nodes.new('ShaderNodeNewGeometry')
    position = geometry.outputs["Position"]
    scale = nodes.new('ShaderNodeVectorMath')
    scale.operation = 'MULTIPLY_ADD'
    links.new(position, scale.inputs[0])
    scale.inputs[1].default_value = (1.3, 1.1, 0.9)
    scale.inputs[2].default_value = (0.21, 0.13, 0.4)
    separate = nodes.new('ShaderNodeSeparateXYZ')
    links.new(scale.outputs[0], separate.inputs[0])
    wide = nodes.new('ShaderNodeVectorMath')
    wide.operation = 'MULTIPLY_ADD'
    links.new(position, wide.inputs[0])
    wide.inputs[1].default_value = (2.2, 1.9, 1.0)
    wide.inputs[2].default_value = (0.31, 0.17, 0.0)

    def math_node(operation, a, b):
        node = nodes.new('ShaderNodeMath')
        node.operation = operation
        links.new(a, node.inputs[0])
        node.inputs[1].default_value = b
        return node.outputs[0]

    fac = math_node('PINGPONG', separate.outputs[0], 1.0)
    color = nodes.new('ShaderNodeCombineXYZ')
    links.new(fac, color.inputs[0])
    links.new(math_node('PINGPONG', separate.outputs[1], 0.8), color.inputs[1])
    links.new(math_node('PINGPONG', math_node('MULTIPLY', separate.outputs[1], 2.3), 0.9),
              color.inputs[2])
    color2 = nodes.new('ShaderNodeCombineXYZ')
    links.new(math_node('PINGPONG', math_node('MULTIPLY', separate.outputs[1], 1.7), 0.95),
              color2.inputs[0])
    links.new(math_node('PINGPONG', math_node('MULTIPLY', separate.outputs[0], 2.1), 0.85),
              color2.inputs[1])
    color2.inputs[2].default_value = 0.4
    nrm = nodes.new('ShaderNodeVectorMath')
    nrm.operation = 'NORMALIZE'
    links.new(color.outputs[0], nrm.inputs[0])
    return {"P": scale.outputs[0], "x": separate.outputs[0], "y": separate.outputs[1],
            "fac": fac, "fac5": math_node('MULTIPLY', fac, 5.0), "color": color.outputs[0],
            "color2": color2.outputs[0], "wide": wide.outputs[0], "nrm": nrm.outputs[0],
            "temperature": math_node('MULTIPLY_ADD', fac, 11500.0),
            "wavelength": math_node('MULTIPLY_ADD', fac, 420.0)}


def configure(node, config, images):
    for name, value in config.settings.items():
        if name == "ramp":
            ramp = node.color_ramp
            ramp.interpolation = value
            ramp.elements[0].color = (0.1, 0.9, 0.3, 0.5)
            element = ramp.elements.new(0.4)
            element.color = (0.7, 0.2, 0.6, 1.0)
        elif name == "curve":
            for curve in node.mapping.curves[:value]:
                curve.points.new(0.4, 0.7)
            node.mapping.update()
        elif name == "default":
            node.outputs[0].default_value = value
        elif name == "ies":
            text = bpy.data.texts.new("ies")
            text.write(IES_TEXTS[value])
            node.ies = text
        elif name == "image":
            node.image = images[value]
        else:
            setattr(node, name, value)
    for name, value in config.inputs.items():
        try:
            socket(node.inputs, name).default_value = value
        except KeyError:
            # The socket of another type or dimension.
            pass


def add_group(tree, group, images, is_world):
    """Nodes of the configurations, with AOVs for their outputs."""
    sources = add_sources(tree, is_world)
    for name in ("temperature", "wavelength"):
        sources[name].node.inputs[2].default_value = 600.0 if name == "temperature" else 370.0
    outputs = []
    for config in group:
        node = tree.nodes.new(config.node_type)
        configure(node, config, images)
        for name, source in config.links.items():
            try:
                sock = socket(node.inputs, name)
            except KeyError:
                # The socket of another dimension.
                continue
            tree.links.new(sources[source], sock)
        outputs.append(socket(node.outputs, config.output))
    coordinates = tree.nodes.new('ShaderNodeTexCoord')
    geometry = tree.nodes.new('ShaderNodeNewGeometry')
    extra = {"aov_P": geometry.outputs["Position"], "aov_I": geometry.outputs["Incoming"],
             "aov_N": geometry.outputs["Normal"], "aov_Ng": geometry.outputs["True Normal"]}
    if not is_world:
        extra["aov_window"] = coordinates.outputs["Window"]
    if not is_world:
        parametric = geometry.outputs["Parametric"]
        extra["aov_parametric"] = parametric
        island = geometry.outputs["Random Per Island"]
        extra["aov_island"] = island
    pairs = [("aov_{:d}".format(i), output) for i, output in enumerate(outputs)]
    for name, output in list(extra.items()) + pairs:
        aov = tree.nodes.new('ShaderNodeOutputAOV')
        aov.aov_name = name
        tree.links.new(output, aov.inputs["Color"])
    return [name for name in extra] + [name for name, _ in pairs]


def render(scene, names):
    layer = scene.view_layers[0]
    while len(layer.aovs):
        layer.aovs.remove(layer.aovs[0])
    for name in names:
        layer.aovs.add().name = name
    path = os.path.join(TEMPORARY, "render.exr")
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    source = oiio.ImageInput.open(path)
    result = {name: [None] * 3 for name in names}
    index = 0
    while source.seek_subimage(index, 0):
        spec = source.spec()
        channels = list(spec.channelnames)
        pixels = np.array(source.read_image(index, 0, 0, spec.nchannels, oiio.FLOAT))
        pixels = pixels.reshape(spec.height, spec.width, spec.nchannels)
        part = spec.get_string_attribute("name")
        for c, channel in enumerate(channels):
            words = channel.split(".") if "." in channel else (part + "." + channel).split(".")
            if len(words) >= 2 and words[-2] in result and words[-1] in {"R", "G", "B"}:
                result[words[-2]]["RGB".index(words[-1])] = pixels[:, :, c].ravel()
        index += 1
    source.close()
    return {name: np.stack(value, axis=1).astype(np.float32)
            for name, value in result.items() if value[0] is not None}


# ------------------------------------------------------------------------------------------------
# The comparison.

def surface_points(scene, plane, aovs):
    """The data of the points which Cycles evaluated."""
    n = SIZE * SIZE
    P = aovs["aov_P"]
    matrix = np.array(plane.matrix_world, np.float64)
    inverse = np.linalg.inv(matrix)
    local = P @ inverse[:3, :3].T + inverse[:3, 3]
    mesh = plane.data
    mesh.calc_loop_triangles()
    triangles = [tuple(t.vertices) for t in mesh.loop_triangles]
    loops = [tuple(t.loops) for t in mesh.loop_triangles]
    co = np.array([v.co for v in mesh.vertices])
    # Weights of the corners in the triangle of each point, in the plane of x and y.
    weights = np.zeros((n, 4))
    uv_weights = np.zeros((n, len(mesh.loops)))
    best = np.full(n, -np.inf)
    parametric = np.zeros((n, 3))
    for triangle, loop in zip(triangles, loops):
        a, b, c = (co[i][:2] for i in triangle)
        system = np.array([[b[0] - a[0], c[0] - a[0]], [b[1] - a[1], c[1] - a[1]]])
        st = (local[:, :2] - a) @ np.linalg.inv(system).T
        w = np.stack((1.0 - st[:, 0] - st[:, 1], st[:, 0], st[:, 1]), axis=1)
        mask = w.min(axis=1) > best
        best[mask] = w.min(axis=1)[mask]
        for target, indices in ((weights, triangle), (uv_weights, loop)):
            full = np.zeros((n, target.shape[1]))
            full[:, list(indices)] = w
            target[mask] = full[mask]
        parametric[mask] = np.stack((w[:, 0], w[:, 1], np.zeros(n)), axis=1)[mask]

    def attribute(name, field, size):
        layer = mesh.attributes[name]
        values = np.empty(len(layer.data) * size, np.float32)
        layer.data.foreach_get(field, values)
        values = values.reshape(-1, size)
        return (uv_weights if layer.domain == 'CORNER' else weights) @ values

    uv = attribute("UVMap", "vector", 2)
    low = co.min(axis=0)
    size = co.max(axis=0) - low
    generated = (local - low) / size
    mesh.calc_tangents(uvmap="UVMap")
    tangents = np.array([loop.tangent for loop in mesh.loops])
    signs = np.array([loop.bitangent_sign for loop in mesh.loops])
    attributes = {
        "UVMap": uv, "fattr": attribute("fattr", "value", 1),
        "vattr": attribute("vattr", "vector", 3), "cattr": attribute("cattr", "color", 4),
        "UVMap.tangent": uv_weights @ tangents,
        "UVMap.tangent_sign": (uv_weights @ signs)[:, None]}
    camera = np.array(scene.camera.matrix_world, np.float64)
    # Cameras of Cycles look along z.
    camera = camera @ np.diag([1.0, 1.0, -1.0, 1.0])
    # Rays start at the near clipping plane.
    view = P @ np.linalg.inv(camera)[:3, :3].T + np.linalg.inv(camera)[:3, 3]
    depth = view[:, 2] - scene.camera.data.clip_start
    return svm.Points(
        n, P=P, N=aovs["aov_N"], Ng=aovs["aov_Ng"], I=aovs["aov_I"], generated=generated,
        uv=uv, object_to_world=matrix[:3], world_to_camera=np.linalg.inv(camera)[:3],
        parametric=aovs["aov_parametric"], window=aovs["aov_window"], is_camera=1.0,
        random_per_island=aovs["aov_island"][:, 0], object_color=tuple(plane.color[:3]),
        object_alpha=plane.color[3], object_index=plane.pass_index,
        material_index=plane.active_material.pass_index, attributes=attributes,
        ray_length=depth)


# The AOVs are the outputs of the test, they are kept.
for table in vars(simplify).values():
    if isinstance(table, dict) and "aov_output" in table:
        del table["aov_output"]


class Images:
    """Pixels of the images of the test, as the kernel has them."""

    def __init__(self):
        self.pixels = {}

    def ref(self, request):
        return request.image.name

    def get(self, ref):
        if ref not in self.pixels:
            image = bpy.data.images[ref]
            width, height = image.size
            rgba = np.empty(width * height * 4, np.float32)
            image.pixels.foreach_get(rgba)
            rgba = rgba.reshape(height, width, 4)
            if not image.is_float:
                # Cycles associates the alpha in bytes.
                rgba = np.clip(rgba * 255.0 + 0.5, 0.0, 255.0).astype(np.uint32)
                rgba[:, :, :3] = (rgba[:, :, :3] * rgba[:, :, 3:]) // 255
                rgba = rgba.astype(np.uint8)
            self.pixels[ref] = types.SimpleNamespace(
                pixels=rgba, srgb=not image.is_float and image.colorspace_settings.name == "sRGB",
                version=1)
        return self.pixels[ref]


def build(id, kind, scene, manager):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    context = builder.BuildContext(scene=scene, depsgraph=depsgraph,
                                   view_layer=scene.view_layers[0], image_ref=manager.ref)
    return builder.build_graph(id.evaluated_get(depsgraph), kind, context)


failures = []
table = []


def compare(config, expected, actual, label):
    finite = np.isfinite(expected).all(axis=1) & np.isfinite(actual).all(axis=1)
    e = expected[finite].astype(np.float64)
    a = actual[finite].astype(np.float64)
    scale = max(1.0, float(np.abs(e).max(initial=0.0)))
    if config.tolerance == "relative":
        scale = max(float(np.sqrt(np.mean(e * e))), 1e-9) if e.size else 1.0
    difference = np.abs(e - a) / scale
    rms = float(np.sqrt(np.mean(difference ** 2))) if e.size else 0.0
    worst = float(difference.max(initial=0.0))
    tolerance = config.tolerance
    if tolerance == "relative":
        tolerance = SMOOTH
    if tolerance is STEP:
        # Points next to a discontinuity may be on the other side of it.
        bad = (difference > 1e-2).any(axis=1).mean() if e.size else 0.0
        good = difference[~(difference > 1e-2).any(axis=1)]
        ok = bad <= 0.005 and (not good.size or math.sqrt(np.mean(good ** 2)) <= SMOOTH)
        if good.size:
            rms = float(math.sqrt(np.mean(good ** 2)))
        note = "{:5.2f}% differ".format(bad * 100.0)
    else:
        ok = rms <= tolerance
        note = ""
    if finite.mean() < 0.5 and expected.size:
        mismatch = (np.isfinite(expected).all(axis=1) != np.isfinite(actual).all(axis=1)).mean()
        ok = ok and mismatch < 0.02
        note += " not finite"
    constant = bool(e.size) and float(e.max() - e.min()) == 0.0
    table.append((config.name, rms, worst, note, ok, constant))
    if not ok:
        failures.append("{:s} ({:s}): rms {:.3g} max {:.3g} {:s}".format(
            config.name, label, rms, worst, note))
        if args.verbose and e.size:
            order = np.argsort(-difference.max(axis=1))[:4]
            for i in order:
                print("    ", config.name, "expected", e[i], "actual", a[i])


def run_groups(scene, plane, all_configs, is_world, images, manager):
    selected = [c for c in all_configs if args.filter in c.name]
    for start in range(0, len(selected), GROUP):
        group = selected[start:start + GROUP]
        if is_world:
            id = bpy.data.worlds.new("world")
            id.use_nodes = True
            scene.world = id
        else:
            id = bpy.data.materials.new("material")
            id.use_nodes = True
            id.pass_index = 3
            plane.data.materials.clear()
            plane.data.materials.append(id)
        tree = id.node_tree
        for node in list(tree.nodes):
            if node.type not in {'OUTPUT_MATERIAL', 'OUTPUT_WORLD'}:
                tree.nodes.remove(node)
        shader = tree.nodes.new('ShaderNodeBackground' if is_world else 'ShaderNodeEmission')
        tree.links.new(shader.outputs[0], tree.nodes[0].inputs["Surface"])
        names = add_group(tree, group, images, is_world)
        aovs = render(scene, names)
        if is_world:
            # As camera rays see it: the depth is not the one of light.
            # The camera is turned, to look along x at the center of an environment texture.
            camera = np.array(scene.camera.matrix_world, np.float64)
            camera = camera @ np.array(
                [[0, -1, 0, 0], [0, 0, 1, 0], [-1, 0, 0, 0], [0, 0, 0, 1]], np.float64)
            points = svm.Points.background(
                aovs["aov_P"], is_camera=True, world_to_camera=np.linalg.inv(camera)[:3],
                camera_position=camera[:3, 3])
        else:
            points = surface_points(scene, plane, aovs)
        for simplified in (False, True):
            graph = build(id, "world" if is_world else "surface", scene, manager)
            if simplified:
                simplify.simplify(graph)
            inputs = {node["name"]: node.inputs["color"] for node in graph.nodes
                      if node.type.name == "aov_output"}
            missing = [c.name for i, c in enumerate(group) if "aov_%d" % i not in inputs]
            failures.extend("no AOV of " + name for name in missing)
            values = svm.evaluate(graph, list(inputs.values()), points, manager)
            # Nothing was hit where the normal is zero.
            hit = np.abs(aovs["aov_N"]).max(axis=1) > 0.5
            for name, value in zip(inputs, values):
                number = name[4:]
                if number.isdigit():
                    name_ = group[int(number)].name
                    if not simplified and ("alpha_byte" in name_ or " CLIP >" in name_):
                        # Cycles merges the nodes of the outputs, the alpha is linked then.
                        continue
                    compare(group[int(number)], aovs[name][hit], value[hit],
                            "simplified" if simplified else "not simplified")
        if is_world:
            bpy.data.worlds.remove(id)
        else:
            bpy.data.materials.remove(id)


def main():
    define_textures()
    define_math()
    define_geometry()
    define_world()
    scene, plane = make_scene()
    images = make_images()
    manager = Images()
    start = time.perf_counter()
    run_groups(scene, plane, configs, False, images, manager)

    # The world, seen by a panoramic camera.
    plane.hide_render = True
    camera = scene.camera.data
    camera.type = 'PANO'
    camera.panorama_type = 'EQUIRECTANGULAR'
    scene.render.resolution_x = 2 * SIZE
    scene.render.resolution_y = 2 * SIZE
    run_groups(scene, plane, world_configs, True, images, manager)

    worst = {}
    for name, rms, maximum, note, ok, constant in table:
        old = worst.get(name)
        if old is None or rms > old[0]:
            worst[name] = (rms, maximum, note, ok, constant)
    print("{:48s} {:>10s} {:>10s}".format("configuration", "rms", "max"))
    for name, (rms, maximum, note, ok, constant) in worst.items():
        print("{:48s} {:10.3g} {:10.3g} {:s}{:s}{:s}".format(
            name, rms, maximum, note, " constant" if constant else "", "" if ok else " FAILED"))
    print("{:d} configurations in {:.1f} s, {:d} failures".format(
        len(worst), time.perf_counter() - start, len(failures)))
    for failure in failures:
        print("FAILED", failure)
    sys.stdout.flush()
    if failures:
        raise SystemExit(1)


try:
    main()
finally:
    shutil.rmtree(TEMPORARY, ignore_errors=True)
