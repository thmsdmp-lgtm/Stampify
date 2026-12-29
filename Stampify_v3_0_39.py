# SPDX-License-Identifier: GPL-3.0-or-later
bl_info = {
    "name": "Stampify",
    "author": "Claude",
    "version": (3, 0, 39),
    "blender": (4, 5, 0),
    "location": "View3D > Sidebar (N) > Stampify",
    "description": "Layer-based decal-style surface texturing for Blender",
    "category": "Paint",
}

import copy
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
import traceback
import uuid
import zlib
from heapq import heappop, heappush
from contextlib import contextmanager
from collections import deque
from types import SimpleNamespace

import bpy
import gpu
import numpy as np
from bpy.app.handlers import persistent
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty,
                       FloatVectorProperty, IntProperty, IntVectorProperty, PointerProperty, StringProperty)
from bpy.types import Gizmo, GizmoGroup, Menu, Operator, Panel, PropertyGroup
from bpy_extras import view3d_utils
from bpy_extras.io_utils import ImportHelper
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import closest_point_on_tri

STACK_NODE = "TL_Stack"
BAKE_UV = "TL_Bake"
CORNER_UVS = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))  # BL, BR, TR, TL
MOVE_HANDLE = 4
EDGE_HANDLE = 5                # one whole-edge handle for each quad side
SENTINEL = 1e6                   # chart value of faces the image does not reach
MAX_FACES = 60000                # most faces unfolded for one layer
CORNER_DEFECT = math.radians(35)  # a vertex this far from flat is a hard corner
STEP_FACING = 0.995              # faces this parallel to a layer can be the floor of a hole
STEP_HEIGHT = 0.02               # smallest hole or step, as a part of the layer's reach
HANDLE_BLUE = (0.1, 0.5, 1.0)
CROP_RED = (1.0, 0.08, 0.05)
CROP_MIN = 0.02                  # smallest crop, as a part of the source
PRECISION = 0.1                  # mouse movement while Shift is held, as in Blender
DRAG_PIXELS = 4                  # a layer only moves once dragged this far
FULL_CROP = (0.0, 0.0, 1.0, 1.0)  # x0, y0, x1, y1 in the source
VERTEX_SNAP_PIXELS = 20
EDGE_SNAP_PIXELS = 14
LIBRARY_HEIGHT = 11              # visible height of a library list, in UI units
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tga", ".bmp", ".tif", ".tiff", ".webp", ".exr")
MAX_FOLDER_IMAGES = 500          # guards against picking a whole drive by accident
PREVIEW_NODE = "TL_Preview"
PREVIEW_DEFAULT = (1080, 1080)
PREVIEW_MARGIN = 4
GEOMETRY_NODE = "TL_Geometry"
CHANNELS = (  # layer output, Principled input, socket type
    ("Color", "Base Color", 'NodeSocketColor'),
    ("Roughness", "Roughness", 'NodeSocketFloat'),
    ("Metallic", "Metallic", 'NodeSocketFloat'),
    ("Normal", "Normal", 'NodeSocketVector'),
)
KINDS = (('TEXTURE', "Texture", ""), ('MATERIAL', "Material", ""))


# ---------------------------------------------------------------------------
# Wrapping: the mesh is unfolded flat around the layer, so a layer is just 4
# corners on that flat "chart" and the image follows the surface over edges.
# ---------------------------------------------------------------------------

class Shape:
    """Where a layer sits. `quad` is 4 corners in chart units around `anchor`."""

    def __init__(self, anchor, normal, right, quad, space, chart_radius=0.0,
                 anchor_face_index=-1, welds=None, mapping='AUTO'):
        self.mapping = mapping         # 'AUTO', 'WRAP' or 'PROJECT'
        # Hard corners closed for this layer (vertex indices); None: work it out.
        self.welds = welds
        self.anchor = Vector(anchor)   # object space
        self.normal = Vector(normal)   # chart space: object coordinates times `space`
        self.right = Vector(right)     # chart space: the chart's +X direction
        self.quad = np.array(quad, np.float64).reshape(4, 2)
        self.space = Vector(space)     # object scale when the layer was placed
        self.chart_radius = max(0.0, float(chart_radius))
        self.anchor_face_index = int(anchor_face_index)

    def copy(self):
        return Shape(self.anchor, self.normal, self.right, self.quad.copy(),
                     self.space, self.chart_radius, self.anchor_face_index, self.welds,
                     self.mapping)

    def key(self):
        # The root face is part of the chart identity. Anchors on a sharp edge
        # must not randomly switch to the other adjacent face after a rebuild.
        return (tuple(self.anchor), tuple(self.right), tuple(self.space),
                self.anchor_face_index, self.mapping)


_crop = None  # the running crop session; nothing is stored until Enter


def cropping(layer):
    return _crop is not None and _crop["uid"] == layer.uid


def is_tiled(layer):
    """The whole source is shown, untiled, while it is being cropped."""
    return layer.tile and not cropping(layer)


def crop_of(layer):
    return FULL_CROP if cropping(layer) else tuple(layer.crop)


def crop_window(layer):
    """(x, y, width, height) of the part of the source in use, or None for all of it."""
    x0, y0, x1, y1 = crop_of(layer)
    if max(abs(a - b) for a, b in zip((x0, y0, x1, y1), FULL_CROP)) < 1e-6:
        return None
    image = layer.image if layer.kind == 'IMAGE' else None
    if image is not None and is_tiled(layer) and image.size[0] > 1 and image.size[1] > 1:
        # Stay half a pixel inside, so tiles do not pick up colour from outside the crop.
        dx = min(0.5 / image.size[0], (x1 - x0) * 0.25)
        dy = min(0.5 / image.size[1], (y1 - y0) * 0.25)
        x0, y0, x1, y1 = x0 + dx, y0 + dy, x1 - dx, y1 - dy
    return x0, y0, x1 - x0, y1 - y0


def flip_rect(rect, flip_x, flip_y):
    """Swap between source coordinates and layer coordinates (works both ways)."""
    x0, y0, x1, y1 = rect
    if flip_x:
        x0, x1 = 1.0 - x1, 1.0 - x0
    if flip_y:
        y0, y1 = 1.0 - y1, 1.0 - y0
    return x0, y0, x1, y1


def rect_corners(rect):
    x0, y0, x1, y1 = rect
    return np.array(((x0, y0), (x1, y0), (x1, y1), (x0, y1)), np.float64)


def crop_frame(quad, shown, tile_size=None):
    """A true rectangle standing for the whole source: (origin, x side, y side).

    `shown` is the part of the source (layer coordinates) the quad now displays.
    Tiled layers pass their tile size: the frame then has the shape of one tile
    and fits inside the layer.
    """
    q = np.asarray(quad, np.float64).reshape(4, 2)
    ex = ((q[1] - q[0]) + (q[2] - q[3])) / 2
    ey = ((q[3] - q[0]) + (q[2] - q[1])) / 2
    width = max(float(np.linalg.norm(ex)), 1e-9)
    height = max(float(np.linalg.norm(ey)), 1e-9)
    x = ex / width
    y = np.array((-x[1], x[0]))  # exactly 90 degrees to x
    if y @ ey < 0:
        y = -y
    if tile_size is None:
        x0, y0, x1, y1 = shown
        full_w = width / max(x1 - x0, 1e-6)
        full_h = height / max(y1 - y0, 1e-6)
        middle = (x0 + x1) / 2, (y0 + y1) / 2
    else:
        aspect = (width * tile_size[0]) / (height * tile_size[1])
        full_w, full_h = min(width, height * aspect), min(height, width / aspect)
        middle = 0.5, 0.5
    origin = q.mean(0) - x * full_w * middle[0] - y * full_h * middle[1]
    return origin, x * full_w, y * full_h


def frame_points(frame, coords):
    origin, x, y = frame
    return origin + np.asarray(coords, np.float64) @ np.array((x, y))


def cropped_quad(quad, frame, old, new):
    """The layer's corners after cropping from `old` to `new` (layer coordinates).

    The picture stays where it is, and a skewed or turned layer keeps its look.
    """
    q = np.asarray(quad, np.float64).reshape(4, 2)
    x0, y0, x1, y1 = old
    local = (rect_corners(new) - (x0, y0)) / (x1 - x0, y1 - y0)
    center = q.mean(0)
    try:
        h = homography([tuple(p) for p in rect_corners(FULL_CROP)],
                       [tuple(p) for p in q - center])
        points = np.c_[local, np.ones(4)] @ h.T
        if np.all(points[:, 2] > 1e-6):
            result = points[:, :2] / points[:, 2:] + center
            if is_convex([tuple(p - result.mean(0)) for p in result]):
                return result
    except np.linalg.LinAlgError:
        pass
    return frame_points(frame, rect_corners(new))


def layer_shape(layer):
    """The shape that is drawn: the flat crop rectangle while cropping."""
    if cropping(layer):
        return _crop["frame_shape"].copy()
    return stored_shape(layer)


def stored_shape(layer):
    text = getattr(layer, "welds", "auto")
    welds = None if text == "auto" else tuple(int(v) for v in text.split(",") if v)
    return Shape(layer.anchor, layer.anchor_normal, layer.anchor_right, layer.quad,
                 layer.space, getattr(layer, "chart_radius", 0.0),
                 getattr(layer, "anchor_face_index", -1), welds,
                 getattr(layer, "mapping", 'AUTO'))


def write_shape(layer, shape):
    layer.anchor = shape.anchor
    layer.anchor_normal = shape.normal
    layer.anchor_right = shape.right
    layer.space = shape.space
    layer.quad = [float(v) for v in shape.quad.ravel()]
    layer.chart_radius = float(shape.chart_radius)
    layer.welds = "auto" if shape.welds is None else ",".join(map(str, shape.welds))
    if shape.anchor_face_index >= 0:
        layer.anchor_face_index = int(shape.anchor_face_index)
    layer.wrapped = True


def times(a, b):
    return Vector((a.x * b.x, a.y * b.y, a.z * b.z))


def over(a, b):
    return Vector((a.x / b.x, a.y / b.y, a.z / b.z))


def read(collection, attribute, width, dtype=np.float32):
    data = np.empty(len(collection) * width, dtype)
    collection.foreach_get(attribute, data)
    return data.reshape(-1, width) if width > 1 else data


class Surface:
    """A mesh prepared for unfolding. Its coordinates are scaled by `space`."""

    def __init__(self, mesh, space, signature):
        mesh.calc_loop_triangles()
        self.signature = signature
        self.object_co = read(mesh.vertices, "co", 3).astype(np.float64)
        co = self.object_co * np.array(space)
        corner_verts = read(mesh.loops, "vertex_index", 1, np.int32)
        starts = read(mesh.polygons, "loop_start", 1, np.int32)
        totals = read(mesh.polygons, "loop_total", 1, np.int32)
        tris = mesh.loop_triangles
        self.tri_loops = read(tris, "loops", 3, np.int32)
        self.tri_face = read(tris, "polygon_index", 1, np.int32)
        self.tri_verts = corner_verts[self.tri_loops]
        self.tri_co = co[self.tri_verts]
        order = np.argsort(self.tri_face, kind='stable')
        cuts = np.searchsorted(self.tri_face[order], np.arange(len(starts) + 1))
        self.face_tris = [order[cuts[i]:cuts[i + 1]] for i in range(len(starts))]
        self.loop_count = len(corner_verts)
        self.starts = starts.tolist()
        verts = corner_verts.tolist()
        self.faces = [verts[s:s + t] for s, t in zip(self.starts, totals.tolist())]
        self.points = [Vector(p) for p in co]

        # Newell normals, in the scaled space.
        following = np.arange(len(corner_verts)) + 1
        following[starts + totals - 1] = starts
        a, b = co[corner_verts], co[corner_verts[following]]
        terms = np.stack([(a[:, 1] - b[:, 1]) * (a[:, 2] + b[:, 2]),
                          (a[:, 2] - b[:, 2]) * (a[:, 0] + b[:, 0]),
                          (a[:, 0] - b[:, 0]) * (a[:, 1] + b[:, 1])], 1)
        normals = np.add.reduceat(terms, starts) if len(starts) else terms
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        self.normals = [Vector(n) for n in normals]
        self.normal_array = np.asarray(normals, np.float64).reshape(-1, 3)
        self.relief = {}  # layer outline -> is there a hole or step under it

        self.edges = {}
        for face, loop in enumerate(self.faces):
            for i, v in enumerate(loop):
                w = loop[(i + 1) % len(loop)]
                self.edges.setdefault((v, w) if v < w else (w, v), []).append((face, v, w))
        self.bvh = BVHTree.FromPolygons(self.points, self.faces)
        self._islands = {}
        self._sharp = self._pairs = None
        self._mesh_arrays = co, corner_verts, starts, totals

    def face_pairs(self):
        """Arrays describing every edge shared by exactly two faces.

        (face f, face g, loops of the edge's two vertices in f, the same two in g,
        whether the faces lie in one plane)
        """
        if self._pairs is not None:
            return self._pairs
        co, verts, starts, totals = self._mesh_arrays
        count = len(verts)
        following = np.arange(count) + 1
        following[starts + totals - 1] = starts
        low = np.minimum(verts, verts[following]).astype(np.int64)
        key = low * len(co) + np.maximum(verts, verts[following])
        order = np.argsort(key, kind='stable')
        _, first, used = np.unique(key[order], return_index=True, return_counts=True)
        first = first[used == 2]
        one, two = order[first], order[first + 1]
        faces = np.repeat(np.arange(len(starts)), totals)
        f, g = faces[one], faces[two]
        v, w = one, following[one]
        same_way = verts[two] == verts[one]
        gv = np.where(same_way, two, following[two])
        gw = np.where(same_way, following[two], two)
        normals = np.array(self.normals, np.float64).reshape(-1, 3)
        flat = (normals[f] * normals[g]).sum(1) > 0.9999
        self._pairs = f, g, v, w, gv, gw, flat
        return self._pairs

    def corner_faces(self):
        """{vertex: faces} for the hard, box-like corners inside the surface."""
        if self._sharp is not None:
            return self._sharp
        self._sharp = {}
        co, verts, starts, totals = self._mesh_arrays
        count = len(verts)
        if not count:
            return self._sharp
        following = np.arange(count) + 1
        following[starts + totals - 1] = starts
        previous = np.arange(count) - 1
        previous[starts] = starts + totals - 1
        a, b = co[verts[following]] - co[verts], co[verts[previous]] - co[verts]
        angle = np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(1))
        total = np.bincount(verts, angle, minlength=len(co))
        low = np.minimum(verts, verts[following]).astype(np.int64)
        high = np.maximum(verts, verts[following])
        _, inverse, used = np.unique(low * len(co) + high, return_inverse=True,
                                     return_counts=True)
        boundary = used[inverse] != 2
        sharp = (np.abs(2 * math.pi - total) > CORNER_DEFECT) & (total > 0)
        sharp[verts[boundary]] = False
        sharp[verts[following][boundary]] = False
        loops = np.flatnonzero(sharp[verts])
        faces = np.repeat(np.arange(len(starts)), totals)[loops]
        for vertex, face in zip(verts[loops].tolist(), faces.tolist()):
            self._sharp.setdefault(vertex, []).append(face)
        # Only box-like corners, where exactly three flat sides meet. Rounded or
        # organic shapes unfold better left alone.
        for vertex, around in list(self._sharp.items()):
            planes = []
            for face in around:
                if all(self.normals[face].dot(n) < 0.999 for n in planes):
                    planes.append(self.normals[face])
                    if len(planes) > 3:
                        break
            if len(planes) != 3:
                del self._sharp[vertex]
        return self._sharp

    def island(self, face):
        """Which connected part of the mesh a face belongs to."""
        label = self._islands.get(face)
        if label is None:
            label, todo = face, [face]
            self._islands[face] = label
            while todo:
                loop = self.faces[todo.pop()]
                for i, v in enumerate(loop):
                    w = loop[i - 1]
                    for other, _, _ in self.edges[(v, w) if v < w else (w, v)]:
                        if other not in self._islands:
                            self._islands[other] = label
                            todo.append(other)
        return label

    def nearest(self, point):
        """(location, face normal, face index) of the closest surface point, or None."""
        location, _, face, _ = self.bvh.find_nearest(point)
        return None if face is None else (location, self.normals[face], face)


_surfaces = {}   # (mesh name, space) -> Surface
_charts = {}     # (surface signature, anchor, right, radius) -> Chart


def geometry_signature(mesh, space):
    return hash((tuple(space), read(mesh.vertices, "co", 3).tobytes(),
                 read(mesh.loops, "vertex_index", 1, np.int32).tobytes(),
                 read(mesh.polygons, "loop_start", 1, np.int32).tobytes()))


def surface_of(obj, space):
    mesh = obj.data
    key = (mesh.name_full, tuple(space))
    cached = _surfaces.get(key)
    # Object-mode mesh data is invalidated by on_depsgraph(). Re-hashing every
    # vertex/loop on every redraw made handle dragging needlessly expensive.
    if cached and obj.mode != 'EDIT':
        return cached
    if obj.mode == 'EDIT' and cached:
        return cached
    signature = geometry_signature(mesh, space)
    if not cached or cached.signature != signature:
        cached = _surfaces[key] = Surface(mesh, space, signature)
    return cached


def _barycentric_weights(point, a, b, c):
    """Barycentric coordinates of point relative to triangle a-b-c."""
    v0, v1, v2 = b - a, c - a, point - a
    d00, d01, d11 = v0.dot(v0), v0.dot(v1), v1.dot(v1)
    d20, d21 = v2.dot(v0), v2.dot(v1)
    det = d00 * d11 - d01 * d01
    if abs(det) < 1e-18:
        return None
    w1 = (d11 * d20 - d01 * d21) / det
    w2 = (d00 * d21 - d01 * d20) / det
    return np.array((1.0 - w1 - w2, w1, w2), np.float64)


def bind_layer_anchor(obj, layer, surface=None, preferred_face=None):
    """Persist the anchor triangle and keep its original root face when valid."""
    if obj is None or obj.type != 'MESH' or not layer.wrapped:
        return False
    space = Vector(layer.space)
    surface = surface or surface_of(obj, space)
    point = times(Vector(layer.anchor), space)
    hit = surface.nearest(point)
    if hit is None:
        return False
    location, _, face = hit

    if preferred_face is None:
        preferred_face = getattr(layer, "anchor_face_index", -1)
    if preferred_face is not None and 0 <= int(preferred_face) < len(surface.faces):
        preferred = int(preferred_face)
        closest = None
        for tri_index in surface.face_tris[preferred]:
            tri = [Vector(p) for p in surface.tri_co[tri_index]]
            on = closest_point_on_tri(point, *tri)
            gap = (on - point).length
            if closest is None or gap < closest[0]:
                closest = (gap, on)
        tolerance = max(1e-5, (location - point).length * 1e-3 + 1e-5)
        if closest is not None and closest[0] <= tolerance:
            face = preferred
            location = closest[1]

    best = None
    for tri_index in surface.face_tris[face]:
        tri = [Vector(point) for point in surface.tri_co[tri_index]]
        on = closest_point_on_tri(location, *tri)
        gap = (on - location).length
        if best is not None and gap >= best[0]:
            continue
        weights = _barycentric_weights(on, *tri)
        if weights is None:
            continue
        vertex_ids = surface.tri_verts[tri_index]
        best = (gap, weights, vertex_ids)
    if best is None:
        return False
    _, weights, vertex_ids = best
    layer.anchor_face_index = int(face)
    layer.anchor_vertices = [int(v) for v in vertex_ids]
    layer.anchor_weights = [float(v) for v in weights]
    return True


def has_valid_anchor_binding(obj, layer):
    """Check that the persisted triangle still belongs to its original polygon."""
    if obj is None or obj.type != 'MESH':
        return False
    face = int(layer.anchor_face_index)
    vertices = tuple(int(v) for v in layer.anchor_vertices)
    if face < 0 or face >= len(obj.data.polygons) or min(vertices, default=-1) < 0:
        return False
    if max(vertices, default=-1) >= len(obj.data.vertices):
        return False
    return set(vertices).issubset(set(int(v) for v in obj.data.polygons[face].vertices))


def segment_distance(a, b):
    """Distance from the chart's origin to the segment a-b."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = dx * dx + dy * dy
    t = min(1.0, max(0.0, -(a[0] * dx + a[1] * dy) / length)) if length else 0.0
    return math.hypot(a[0] + dx * t, a[1] + dy * t)


def unfold(surface, anchor, right, radius, stop_face=None, return_distance=False,
           start_face=None, parents=None):
    """Unfold a local face patch with stable, root-first topology priority.

    Faces are chosen by (graph depth, minimum required radius). Thus every
    directly adjacent face of the anchor polygon is considered before a
    second-ring face can steal an adjacent-face path around a cube corner.
    ``return_distance`` reports the bottleneck radius along the chosen path,
    not merely the last edge distance.
    """
    hit = surface.nearest(anchor)
    if hit is None:
        return ({}, None) if return_distance else {}

    start = hit[2]
    if start_face is not None and 0 <= int(start_face) < len(surface.faces):
        preferred = int(start_face)
        best_gap = math.inf
        for tri_index in surface.face_tris[preferred]:
            tri = [Vector(p) for p in surface.tri_co[tri_index]]
            on = closest_point_on_tri(anchor, *tri)
            best_gap = min(best_gap, (on - anchor).length)
        tolerance = max(1e-5, (hit[0] - anchor).length * 1e-3 + 1e-5)
        if best_gap <= tolerance:
            start = preferred

    n = surface.normals[start]
    x = right - n * right.dot(n)
    if x.length < 1e-6:
        x = n.orthogonal()
    x.normalize()
    y = n.cross(x)
    points = surface.points
    placed = {start: {v: ((points[v] - anchor).dot(x), (points[v] - anchor).dot(y))
                      for v in surface.faces[start]}}
    if stop_face == start:
        return (placed, 0.0) if return_distance else placed

    depths = {start: 0}
    path_radius = {start: 0.0}
    heap, count = [], 0

    def push(face):
        nonlocal count
        coords, loop = placed[face], surface.faces[face]
        next_depth = depths[face] + 1
        parent_radius = path_radius[face]
        for i, a in enumerate(loop):
            b = loop[(i + 1) % len(loop)]
            edge_key = (a, b) if a < b else (b, a)
            for other, oa, ob in surface.edges[edge_key]:
                if other in placed:
                    continue
                distance = segment_distance(coords[a], coords[b])
                if distance <= radius:
                    required = max(parent_radius, distance)
                    count += 1
                    heappush(heap, (next_depth, required, distance, count,
                                    other, face, a, b, oa == a))

    push(start)
    reached_radius = None
    while heap and len(placed) < MAX_FACES:
        depth, required, _distance, _order, face, parent, a, b, flipped = heappop(heap)
        if face in placed:
            continue
        pa, pb = placed[parent][a], placed[parent][b]
        origin = points[a]
        ex = points[b] - origin
        dx, dy = pb[0] - pa[0], pb[1] - pa[1]
        length = math.hypot(dx, dy)
        if ex.length < 1e-12 or length < 1e-12:
            continue
        ex.normalize()
        ey = surface.normals[face].cross(ex)
        if ey.length < 1e-9:
            continue
        ey.normalize()
        dx, dy = dx / length, dy / length
        sign = -1.0 if flipped else 1.0
        coords = {}
        for v in surface.faces[face]:
            r = points[v] - origin
            lx, ly = r.dot(ex), r.dot(ey) * sign
            coords[v] = (pa[0] + dx * lx - dy * ly, pa[1] + dy * lx + dx * ly)
        coords[a], coords[b] = pa, pb
        placed[face] = coords
        if parents is not None:
            parents[face] = (parent, a, b)
        depths[face] = depth
        path_radius[face] = required
        if face == stop_face:
            reached_radius = required
            if return_distance:
                return placed, reached_radius
            break
        push(face)

    return (placed, reached_radius) if return_distance else placed


# Three faces of a cube meet with only 270 degrees between them, so flat they
# leave a 90 degree gap and one shared edge is torn open. No unfolding keeps all
# three edges without distortion. When a layer reaches such a torn edge, the two
# faces beside it are sheared until they meet in the middle of the gap. The face
# the layer was placed on is never distorted.

def _same(a, b, tolerance):
    return math.hypot(a[0] - b[0], a[1] - b[1]) <= tolerance


def flat_regions(chart):
    """A label per face; neighbouring faces in one plane of the chart share it."""
    f, g, v, w, gv, gw, flat = chart.surface.face_pairs()
    xy, placed = chart.loop_xy, chart.face_rank >= 0
    joined = flat & placed[f] & placed[g]
    joined[joined] = np.all(
        (np.abs(xy[v[joined]] - xy[gv[joined]]) < 1e-5)
        & (np.abs(xy[w[joined]] - xy[gw[joined]]) < 1e-5), axis=1)
    f, g = f[joined], g[joined]
    label = np.arange(len(placed))
    while True:  # spread the smallest face index through each connected group
        low = np.minimum(label[f], label[g])
        new = label.copy()
        np.minimum.at(new, label[f], low)
        np.minimum.at(new, label[g], low)
        new = new[new]
        if np.array_equal(new, label):
            return label
        label = new


def single_cut(chart, vertex, faces):
    """(other vertex, face, face) of the only torn edge around a vertex, or None."""
    surface, placed = chart.surface, chart.placed
    cuts, seen = [], set()
    for face in faces:
        loop = surface.faces[face]
        i = loop.index(vertex)
        for other in (loop[i - 1], loop[(i + 1) % len(loop)]):
            key = (vertex, other) if vertex < other else (other, vertex)
            if key in seen:
                continue
            seen.add(key)
            pair = surface.edges[key]
            if len(pair) != 2:
                return None
            f, g = pair[0][0], pair[1][0]
            tolerance = 1e-4 * (surface.points[vertex] - surface.points[other]).length + 1e-7
            if not _same(placed[f][vertex], placed[g][vertex], tolerance):
                return None
            if not _same(placed[f][other], placed[g][other], tolerance):
                cuts.append((other, f, g))
    return cuts[0] if len(cuts) == 1 else None


def find_corners(chart):
    """(corners the unfolding tore open that can be closed, face regions)."""
    surface, placed = chart.surface, chart.placed
    sharp = surface.corner_faces()
    if not sharp or not placed:
        return {}, {}
    nearby = {v for face in placed for v in surface.faces[face] if v in sharp}
    nearby = sorted(v for v in nearby if all(f in placed for f in sharp[v]))
    if not nearby:
        return {}, {}
    labels = flat_regions(chart)
    region = dict(zip(placed, labels[list(placed)].tolist()))
    entry = {}
    for face, name in region.items():  # unfolding order: the first face enters
        entry.setdefault(name, face)
    root = region[chart.start_face]
    f_of, g_of, v_loop, w_loop, gv_loop, gw_loop, _ = surface.face_pairs()
    present = chart.face_rank >= 0
    shared = present[f_of] & present[g_of]

    corners = {}
    for vertex in nearby:
        cut = single_cut(chart, vertex, sharp[vertex])
        if cut is None:
            continue
        other, f, g = cut
        regions = region[f], region[g]
        if regions[0] == regions[1] or root in regions:
            continue
        at = np.array(placed[f][vertex])
        sides = []
        for name, face in zip(regions, (f, g)):
            first = entry[name]
            _, a, b = chart.parents[first]
            start = np.array(placed[first][a])
            along = np.array(placed[first][b]) - start
            length = np.linalg.norm(along)
            u = np.array(placed[face][other]) - at
            if length < 1e-12 or np.linalg.norm(u) < 1e-12:
                break
            along, u = along / length, u / np.linalg.norm(u)
            normal = np.array((-along[1], along[0]))
            if abs((at - start) @ normal) > 1e-4 * length:
                break  # this region does not hinge through the corner
            if u @ normal < 0:
                normal = -normal
            sides.append((name, u, normal, start, along))
        if len(sides) != 2:
            continue
        middle = sides[0][1] + sides[1][1]
        if np.linalg.norm(middle) < 0.2:
            continue
        middle = middle / np.linalg.norm(middle)
        rises = [(u @ normal, middle @ normal) for _, u, normal, _, _ in sides]
        if min(min(pair) for pair in rises) < 0.15:
            continue
        stretch = float(np.mean([mine / theirs for mine, theirs in rises]))

        # How far the torn edge runs (several mesh edges when subdivided).
        reach = [chart.loop_xy[loops[shared & (labels[f_of] == one) & (labels[g_of] == two)]]
                 for one, two, ends in ((regions[0], regions[1], (v_loop, w_loop)),
                                        (regions[1], regions[0], (gv_loop, gw_loop)))
                 for loops in ends]
        reach = np.concatenate(reach)
        if not len(reach):
            continue
        length = float(np.linalg.norm(reach - at, axis=1).max())
        sector = np.array((at, at + sides[0][1] * length,
                           at + middle * max(stretch, 1.0) * length,
                           at + sides[1][1] * length))
        corners[vertex] = {"at": at, "sides": sides, "target": middle * stretch,
                           "sector": sector, "length": length}
    return corners, region


def overlaps(a, b, margin):
    """Do two 2D polygons share some area? (separating axis test)"""
    for polygon in (a, b):
        edges = np.roll(polygon, -1, axis=0) - polygon
        for dx, dy in edges:
            size = math.hypot(dx, dy)
            if size < 1e-12:
                continue
            axis = np.array((-dy / size, dx / size))
            pa, pb = a @ axis, b @ axis
            if min(pa.max(), pb.max()) - max(pa.min(), pb.min()) <= margin:
                return False
    return True


def corners_touched(chart, quad):
    """The torn corners this quad reaches into."""
    quad = np.asarray(quad, np.float64)
    return tuple(sorted(v for v, corner in chart.corners.items()
                        if overlaps(quad, corner["sector"], 1e-3 * corner["length"])))


def weld_faces(chart, welds):
    """Face coordinates with the given corners closed.

    A face beside a closed corner is stretched to the middle of the gap there,
    fading to nothing at its other end, so its far edge stays where it was.
    """
    placed, region = chart.placed, chart.facet
    ends = {}  # region -> the torn corners at the ends of its hinge
    for vertex, corner in chart.corners.items():
        for name, u, normal, start, along in corner["sides"]:
            rise = u @ normal
            shift = (corner["target"] - u) / rise if vertex in welds else np.zeros(2)
            ends.setdefault(name, []).append((
                float((corner["at"] - start) @ along), float(u @ along / rise),
                shift, start, along, normal))

    members, hinges = {}, {}
    for face in placed:
        name = region[face]
        members.setdefault(name, []).append(face)
        link = chart.parents.get(face)
        if link and region[link[0]] != name:
            hinges.setdefault(name, []).append(link)

    out = {}
    for name, faces in members.items():  # in unfolding order: parents come first
        points = np.array([placed[f][v] for f in faces for v in chart.surface.faces[f]],
                          np.float64)
        moved = points
        sides = sorted(ends.get(name, ()), key=lambda item: item[0])
        if any(np.any(item[2]) for item in sides):
            at0, slope0, shift0, start, along, normal = sides[0]
            height = (points - start) @ normal
            position = (points - start) @ along
            if len(sides) > 1:
                at1, slope1, shift1 = sides[-1][:3]
            else:  # fade out towards the far end of the face
                far = position.max() if position.max() - at0 > at0 - position.min() \
                    else position.min()
                at1, slope1, shift1 = float(far), 0.0, np.zeros(2)
            low, high = at0 + height * slope0, at1 + height * slope1
            span = np.where(np.abs(high - low) > 1e-9, high - low, 1.0)
            mix = np.clip((position - low) / span, 0.0, 1.0)[:, None]
            moved = points + height[:, None] * ((1 - mix) * shift0 + mix * shift1)

        # A face hinged on a stretched one follows its new edge.
        links = hinges.get(name)
        if links:
            old = np.array([placed[p][v] for p, a, b in links for v in (a, b)], np.float64)
            new = np.array([out[p][v] for p, a, b in links for v in (a, b)])
            if not np.allclose(old, new):
                first = np.argmax(np.linalg.norm(old - old[0], axis=1))
                second = np.argmax(np.linalg.norm(old - old[first], axis=1))
                edge, target = old[second] - old[first], new[second] - new[first]
                length, stretched = np.linalg.norm(edge), np.linalg.norm(target)
                if length > 1e-12 and stretched > 1e-12:
                    t, t2 = edge / length, target / stretched
                    n, n2 = np.array((-t[1], t[0])), np.array((-t2[1], t2[0]))
                    rel = moved - old[first]
                    moved = (new[first] + (rel @ t)[:, None] * target / length
                             + (rel @ n)[:, None] * n2)

        k = 0
        for face in faces:
            keys = chart.surface.faces[face]
            out[face] = dict(zip(keys, moved[k:k + len(keys)].copy()))
            k += len(keys)
            link = chart.parents.get(face)
            if link and region[link[0]] != name:  # keep the hinge itself connected
                parent, a, b = link
                out[face][a], out[face][b] = out[parent][a], out[parent][b]
    return {face: out[face] for face in placed}


class Chart:
    projected = False

    def __init__(self, surface, anchor, right, radius, start_face=None):
        self.surface = surface
        self.anchor = Vector(anchor)
        self.right = Vector(right)
        self.radius = float(radius)
        self.parents = {}
        placed = unfold(surface, anchor, right, radius, start_face=start_face,
                        parents=self.parents)
        self.start_face = next(iter(placed), -1)
        self.welds = ()
        self.unreachable = set()
        self.variants = {}  # welds -> this unfolding with those corners closed
        self._corners = None
        self.facet = {}
        self._fill(placed)

    @property
    def corners(self):
        if self._corners is None:
            self._corners, self.facet = find_corners(self)
        return self._corners

    def welded(self, welds):
        chart = self.variants.get(welds)
        if chart is None:
            chart = copy.copy(self)
            chart.welds = welds
            chart._fill(weld_faces(self, welds))
            self.variants[welds] = chart
        return chart

    def _fill(self, placed):
        """Per-loop coordinates and the lookup structures for placed faces."""
        surface = self.surface
        self.placed = placed

        # Keep the unfolding tree's exact coordinates. At a vertex where three
        # or more non-coplanar faces meet, averaging chart copies attempts to close
        # a topological cycle in 2D; that introduces kinks, folds, and overlapping
        # triangles. The spanning tree already keeps each chosen shared edge exact.
        # Any unchosen cycle edge is intentionally a chart seam.
        self.loop_xy = np.full((surface.loop_count, 2), SENTINEL)
        rank = np.full(len(surface.faces), -1, np.int64)
        for order, (face, coords) in enumerate(placed.items()):
            rank[face] = order
            first = surface.starts[face]
            for i, v in enumerate(surface.faces[face]):
                self.loop_xy[first + i] = coords[v]
        self._index(rank)

    def _index(self, rank):
        """Lookup structures for the triangles of the faces that have a rank."""
        surface = self.surface
        used = np.flatnonzero(rank[surface.tri_face] >= 0)
        tri = self.loop_xy[surface.tri_loops[used]]
        e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        area = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        good = np.abs(area) > 1e-12
        self.used, self.xy = used[good], tri[good]
        self.area = area[good]
        self.low, self.high = self.xy.min(1), self.xy.max(1)
        self.rank = rank[surface.tri_face[self.used]]
        self.face_rank = rank
        self._build_spatial_grid()

    def _build_spatial_grid(self):
        """Index chart triangles in 2D so edge/handle updates avoid full scans."""
        count = len(self.xy)
        self._grid_overflow = np.empty(0, np.int32)
        if not count:
            self._grid_origin = np.zeros(2, np.float64)
            self._grid_step = np.ones(2, np.float64)
            self._grid_shape = (1, 1)
            self._cell_start = np.zeros(2, np.int64)
            self._cell_ids = np.empty(0, np.int32)
            return

        lo = self.xy.min(axis=(0, 1))
        hi = self.xy.max(axis=(0, 1))
        span = np.maximum(hi - lo, 1e-8)
        aspect = float(span[0] / span[1])
        base = max(1.0, math.sqrt(count / 4.0))
        nx = max(1, min(128, int(round(base * math.sqrt(aspect)))))
        ny = max(1, min(128, int(round(base / math.sqrt(aspect)))))
        self._grid_origin = lo
        self._grid_shape = (nx, ny)
        self._grid_step = span / (nx, ny)
        top = np.array((nx - 1, ny - 1))
        first = np.clip(np.floor((self.low - lo) / self._grid_step).astype(np.int64), 0, top)
        last = np.clip(np.floor((self.high - lo) / self._grid_step).astype(np.int64), 0, top)
        size = last - first + 1
        cells = size[:, 0] * size[:, 1]
        self._grid_overflow = np.flatnonzero(cells > 256).astype(np.int32)
        small = np.flatnonzero(cells <= 256)
        n = cells[small]
        ids = np.repeat(small, n)
        local = np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n)
        ix = first[ids, 0] + local % size[ids, 0]
        iy = first[ids, 1] + local // size[ids, 0]
        cell = ix * ny + iy
        order = np.argsort(cell, kind='stable')
        self._cell_ids = ids[order].astype(np.int32)
        self._cell_start = np.searchsorted(cell[order], np.arange(nx * ny + 1))

    def _query_triangles(self, low, high):
        """Triangle IDs whose 2D bounds overlap a query rectangle."""
        if not len(self.xy):
            return np.empty(0, np.int32)
        low = np.asarray(low, np.float64)
        high = np.asarray(high, np.float64)
        nx, ny = self._grid_shape
        origin, step = self._grid_origin, self._grid_step
        x0, y0 = np.floor((low - origin) / step).astype(int)
        x1, y1 = np.floor((high - origin) / step).astype(int)
        grid_high = origin + step * (nx, ny)
        if (np.any(high < origin - 1e-9) or np.any(low > grid_high + 1e-9)):
            return self._grid_overflow.copy()
        x0, x1 = np.clip((x0, x1), 0, nx - 1)
        y0, y1 = np.clip((y0, y1), 0, ny - 1)
        if x1 < x0 or y1 < y0:
            return self._grid_overflow.copy()
        if (x1 - x0 + 1) * (y1 - y0 + 1) > 512:
            return np.arange(len(self.xy), dtype=np.int32)
        chunks = [self._grid_overflow] if len(self._grid_overflow) else []
        start = self._cell_start
        for ix in range(x0, x1 + 1):  # a column of cells is one contiguous slice
            a, b = start[ix * ny + y0], start[ix * ny + y1 + 1]
            if b > a:
                chunks.append(self._cell_ids[a:b])
        if not chunks:
            return np.empty(0, np.int32)
        ids = np.unique(np.concatenate(chunks))
        overlap = np.all((self.high[ids] >= low - 1e-9) &
                         (self.low[ids] <= high + 1e-9), axis=1)
        return ids[overlap]

    # -- chart -> surface ----------------------------------------------------

    def find(self, point):
        """(triangle, barycentric weights) under a chart point."""
        return self.probe(point)[:2]

    def covers(self, point):
        return bool(len(self.used)) and self.probe(point)[2] == 'inside'

    def probe(self, point):
        """(triangle, weights, where): where is 'inside', 'outside' the mesh or 'gap'.

        Past an open edge of the mesh the layer carries on flat. In a gap left by
        unfolding it stops at the torn edge.
        """
        point = np.asarray(point, np.float64)
        ids = self._query_triangles(point, point)
        a = self.xy[ids, 0]
        e1, e2 = self.xy[ids, 1] - a, self.xy[ids, 2] - a
        d = point - a
        b1 = (d[:, 0] * e2[:, 1] - d[:, 1] * e2[:, 0]) / self.area[ids]
        b2 = (e1[:, 0] * d[:, 1] - e1[:, 1] * d[:, 0]) / self.area[ids]
        inside = np.flatnonzero((b1 >= -1e-6) & (b2 >= -1e-6) & (b1 + b2 <= 1 + 1e-6))
        if len(inside):
            j = inside[np.argmin(self.rank[ids[inside]])]
            return int(ids[j]), np.array((1 - b1[j] - b2[j], b1[j], b2[j])), 'inside'

        # Outside every triangle: find the nearest triangle edge.
        pairs = ((0, 1), (1, 2), (2, 0))
        distance, along = [], []
        for s0, s1 in pairs:
            start, edge = self.xy[:, s0], self.xy[:, s1] - self.xy[:, s0]
            rel = point - start
            t = np.clip((rel * edge).sum(1) / np.maximum((edge * edge).sum(1), 1e-18), 0, 1)
            distance.append(np.linalg.norm(rel - edge * t[:, None], axis=1))
            along.append(t)
        side, i = divmod(int(np.argmin(np.concatenate(distance))), len(self.xy))
        s0, s1 = pairs[side]
        if self._torn(i, s0, s1):
            weights = np.zeros(3)
            weights[s0], weights[s1] = 1 - along[side][i], along[side][i]
            return i, weights, 'gap'
        a = self.xy[i, 0]
        e1, e2, d = self.xy[i, 1] - a, self.xy[i, 2] - a, point - a
        b1 = (d[0] * e2[1] - d[1] * e2[0]) / self.area[i]
        b2 = (e1[0] * d[1] - e1[1] * d[0]) / self.area[i]
        return i, np.array((1 - b1 - b2, b1, b2)), 'outside'

    def _torn(self, triangle, s0, s1):
        """Is this triangle side a mesh edge whose two faces lie apart on the chart?"""
        verts = self.surface.tri_verts[self.used[triangle]]
        v, w = int(verts[s0]), int(verts[s1])
        pair = self.surface.edges.get((v, w) if v < w else (w, v))
        if not pair or len(pair) != 2:
            return False
        f, g = pair[0][0], pair[1][0]
        if f not in self.placed or g not in self.placed:
            return False
        tolerance = 1e-4 * (self.surface.points[v] - self.surface.points[w]).length + 1e-7
        return not (_same(self.placed[f][v], self.placed[g][v], tolerance)
                    and _same(self.placed[f][w], self.placed[g][w], tolerance))

    def position(self, triangle, weights):
        """Object-space point of the given triangle."""
        corners = self.surface.object_co[self.surface.tri_verts[self.used[triangle]]]
        return Vector(weights @ corners)

    def to_surface(self, point):
        if not len(self.used):
            return Vector()
        return self.position(*self.find(point))

    def extrapolate(self, triangle, point):
        a = self.xy[triangle, 0]
        e1, e2 = self.xy[triangle, 1] - a, self.xy[triangle, 2] - a
        d = np.asarray(point) - a
        b1 = (d[0] * e2[1] - d[1] * e2[0]) / self.area[triangle]
        b2 = (e1[0] * d[1] - e1[1] * d[0]) / self.area[triangle]
        return self.position(triangle, np.array((1 - b1 - b2, b1, b2)))

    # -- surface -> chart ----------------------------------------------------

    def locate(self, point, near=None):
        """Chart point for an object-space point on (or near) the mesh, or None.

        At a cut one point has several places on the chart: `near` picks between them.
        """
        surface = self.surface
        scaled = times(point, self.space)
        hit = surface.nearest(scaled)
        if hit is None or not len(self.used):
            return None
        location, _, face = hit
        epsilon = max(1e-6, (location - scaled).length * 1e-3)
        faces = {face}
        loop = surface.faces[face]
        edge_tolerance = 1e-4 + epsilon
        for i, v in enumerate(loop):
            # Resolve both neighboring polygons when the nearest surface point
            # lies on a shared edge. BVH nearest-hit tie breaking can otherwise
            # pick the uncharted side of an exactly-on-fold mouse position.
            w = loop[(i + 1) % len(loop)]
            a, b = surface.points[v], surface.points[w]
            edge = b - a
            denom = edge.dot(edge)
            if denom > 1e-18:
                t = max(0.0, min(1.0, (location - a).dot(edge) / denom))
                on_edge = a + edge * t
                if (on_edge - location).length <= edge_tolerance:
                    edge_key = (v, w) if v < w else (w, v)
                    faces.update(f for f, _, _ in surface.edges.get(edge_key, []))

            # At a vertex, inspect all incident edges too. This handles a
            # trihedral corner while preserving each face's own chart copy.
            if (surface.points[v] - location).length <= edge_tolerance:
                for e in (loop[i - 1], w):
                    edge_key = (v, e) if v < e else (e, v)
                    faces.update(f for f, _, _ in surface.edges.get(edge_key, []))
        best = None
        for f in faces:
            if self.face_rank[f] < 0:
                continue
            for t in surface.face_tris[f]:
                a, b, c = (Vector(p) for p in surface.tri_co[t])
                on = closest_point_on_tri(location, a, b, c)
                gap = (on - location).length
                if gap > 1e-4 + epsilon:
                    continue
                v0, v1, v2 = b - a, c - a, on - a
                d00, d01, d11 = v0.dot(v0), v0.dot(v1), v1.dot(v1)
                d20, d21 = v2.dot(v0), v2.dot(v1)
                det = d00 * d11 - d01 * d01
                if abs(det) < 1e-18:
                    continue
                w1, w2 = (d11 * d20 - d01 * d21) / det, (d00 * d21 - d01 * d20) / det
                xy = np.array((1 - w1 - w2, w1, w2)) @ self.loop_xy[surface.tri_loops[t]]
                score = (0.0 if near is None else float(np.linalg.norm(xy - near)), self.face_rank[f])
                if best is None or score < best[0]:
                    best = score, xy
        return best[1] if best else None

    def ray_plane(self, at, origin, direction):
        """Chart point where an object-space ray meets the plane of the face under `at`."""
        triangle, _ = self.find(at)
        corners = self.surface.object_co[self.surface.tri_verts[self.used[triangle]]]
        a, b, c = (Vector(p) for p in corners)
        normal = (b - a).cross(c - a)
        if abs(direction.dot(normal)) < 1e-9 * normal.length:
            return None
        p = origin + direction * ((a - origin).dot(normal) / direction.dot(normal))
        v0, v1, v2 = b - a, c - a, p - a
        d00, d01, d11 = v0.dot(v0), v0.dot(v1), v1.dot(v1)
        d20, d21 = v2.dot(v0), v2.dot(v1)
        det = d00 * d11 - d01 * d01
        w1, w2 = (d11 * d20 - d01 * d21) / det, (d00 * d21 - d01 * d20) / det
        return np.array((1 - w1 - w2, w1, w2)) @ self.xy[triangle]

    def crossings(self, a, b):
        """Where the segment a-b crosses chart triangle edges, as fractions."""
        if not len(self.used):
            return []
        low, high = np.minimum(a, b), np.maximum(a, b)
        candidates = self._query_triangles(low, high)
        tri = self.xy[candidates]
        if not len(tri):
            return []
        start = tri.reshape(-1, 2)
        edge = np.roll(tri, -1, axis=1).reshape(-1, 2) - start
        d = b - a
        cross = d[0] * edge[:, 1] - d[1] * edge[:, 0]
        ok = np.abs(cross) > 1e-12
        rel = start[ok] - a
        t = (rel[:, 0] * edge[ok, 1] - rel[:, 1] * edge[ok, 0]) / cross[ok]
        s = (rel[:, 0] * d[1] - rel[:, 1] * d[0]) / cross[ok]
        return t[(t > 1e-4) & (t < 1 - 1e-4) & (s >= -1e-6) & (s <= 1 + 1e-6)].tolist()



# Unfolding runs down the side of a hole and along its floor, which pushes the
# image out of place by the depth of the hole. Where a layer covers holes, steps
# or raised parts, it is instead laid straight on, the way a projector would.

def layer_frame(shape):
    """Origin, +X, +Y and facing of the plane a layer is laid on, in the scaled space."""
    normal = shape.normal.normalized()
    x = shape.right - normal * shape.right.dot(normal)
    if x.length < 1e-6:
        x = normal.orthogonal()
    x.normalize()
    return times(shape.anchor, shape.space), x, normal.cross(x), normal


def layer_reach(quad):
    """Distance from the anchor to the layer's furthest corner."""
    return float(np.linalg.norm(quad, axis=1).max()) + 1e-4


def triangles_touch(triangles, quad):
    """Which of the (n, 3, 2) triangles, flat ones included, overlap the quad."""
    margin = 1e-3 * layer_reach(quad)
    touching = np.ones(len(triangles), bool)
    for dx, dy in np.roll(quad, -1, axis=0) - quad:
        size = math.hypot(dx, dy)
        if size < 1e-12:
            continue
        axis = np.array((-dy / size, dx / size))
        mine, theirs = triangles @ axis, quad @ axis
        touching &= (mine.min(1) < theirs.max() - margin) & (mine.max(1) > theirs.min() + margin)
    for i in range(3):
        edges = triangles[:, (i + 1) % 3] - triangles[:, i]
        size = np.linalg.norm(edges, axis=1)
        axes = np.stack((-edges[:, 1], edges[:, 0]), 1) / np.maximum(size, 1e-12)[:, None]
        mine = np.einsum('kij,kj->ki', triangles, axes)
        theirs = axes @ quad.T
        apart = (mine.min(1) >= theirs.max(1) - margin) | (mine.max(1) <= theirs.min(1) + margin)
        touching &= ~(apart & (size > 1e-12))
    return touching


def has_relief(surface, shape):
    """Is there a hole, a step or a raised part under the layer?"""
    if not len(surface.tri_face):
        return False
    origin, x, y, normal = layer_frame(shape)
    reach = layer_reach(shape.quad)
    facing = (surface.normal_array @ np.array(normal))[surface.tri_face]
    # A face turned the same way but higher or lower: the floor of a hole, a raised part.
    ids = np.flatnonzero(facing > STEP_FACING)
    offset = np.array(origin)
    depth = surface.tri_co[ids].reshape(-1, 3) @ np.array(normal) - offset @ np.array(normal)
    depth = np.abs(depth.reshape(-1, 3))
    candidates = ids[(depth.min(1) > STEP_HEIGHT * reach) & (depth.max(1) <= 1.5 * reach)]
    if not len(candidates):
        return False
    flat = (surface.tri_co[candidates] - offset) @ np.array((x, y)).T
    # Cheap test by bounding box first, then the exact one.
    boxed = (flat.max(1) >= shape.quad.min(0)).all(1) & (flat.min(1) <= shape.quad.max(0)).all(1)
    return bool(triangles_touch(flat[boxed], shape.quad).any())


def is_projected(surface, shape):
    if shape.mapping != 'AUTO':
        return shape.mapping == 'PROJECT'
    key = (tuple(shape.anchor), tuple(shape.normal), tuple(shape.right), shape.quad.tobytes())
    found = surface.relief.get(key)
    if found is None:
        if len(surface.relief) > 64:
            surface.relief.clear()
        found = surface.relief[key] = has_relief(surface, shape)
    return found


class ProjectedChart(Chart):
    """A layer laid straight onto everything in front of it.

    Holes, steps and raised parts each get the part of the image that lies over
    them; the side of a step repeats the line of the image at its edge. The
    outer sides of the object get nothing.
    """
    projected = True

    def __init__(self, surface, shape):
        origin, x, y, normal = layer_frame(shape)
        reach = layer_reach(shape.quad)
        self.surface, self.anchor, self.right = surface, origin, x
        self.radius = shape.chart_radius or reach * 1.2
        self.space = shape.space.copy()
        self.origin, self.axes = np.array(origin), np.array((x, y))
        self.parents, self.placed = {}, {}
        self.welds, self.unreachable, self.variants = (), set(), {}
        self._corners, self.facet = {}, {}

        co, verts, starts, totals = surface._mesh_arrays
        self.loop_xy = np.full((surface.loop_count, 2), SENTINEL)
        rank = np.full(len(surface.faces), -1, np.int64)
        if len(starts):
            relative = co[verts] - self.origin
            depth = relative @ np.array(normal)
            facing = surface.normal_array @ np.array(normal)
            flat = relative @ self.axes.T
            # Only faces under or close to the outline.
            low = shape.quad.min(0) - 0.25 * reach
            high = shape.quad.max(0) + 0.25 * reach
            # Not the far side of the object, nor anything far in front or behind.
            shown = ((facing > -0.1)
                     & (np.maximum.reduceat(np.abs(depth), starts) <= 1.5 * reach)
                     & (np.maximum.reduceat(flat, starts) >= low).all(1)
                     & (np.minimum.reduceat(flat, starts) <= high).all(1))
            # Like a projector, nothing reaches what is hidden behind another part,
            # such as the floor of a recess that opens to another side.
            shown[self._hidden(np.flatnonzero(shown), depth, starts, totals, normal,
                               reach)] = False
            # Where faces lie over each other, the nearest one is the one in view.
            level = np.add.reduceat(depth, starts) / totals

            def ranked(mask):
                order = np.full(len(surface.faces), -1, np.int64)
                faces = np.flatnonzero(mask)
                order[faces[np.argsort(-level[faces], kind='stable')]] = np.arange(len(faces))
                return order

            sides = np.flatnonzero(shown & (np.abs(facing) < 0.3))
            if len(sides):
                shown[sides] = False
                self.loop_xy[np.repeat(shown, totals)] = flat[np.repeat(shown, totals)]
                self._index(ranked(shown))  # the surfaces seen from the front
                shown[sides[self._between(sides, flat, starts, totals, np.array((x, y)),
                                          1e-3 * reach)]] = True
                self.loop_xy[:] = SENTINEL
            rank = ranked(shown)
            on = np.repeat(shown, totals)
            self.loop_xy[on] = flat[on]
        self._index(rank)
        face = int(shape.anchor_face_index)
        self.start_face = face if 0 <= face < len(surface.faces) else -1

    def _hidden(self, faces, depth, starts, totals, normal, reach):
        """Which of these faces cannot be seen from the layer's side at all."""
        if not len(faces):
            return faces
        surface, eps = self.surface, 1e-4 * reach
        # Only something further forward can be in the way, so flat areas cost nothing.
        front = np.maximum.reduceat(depth, starts)[faces].max()
        behind = faces[np.minimum.reduceat(depth, starts)[faces] < front - eps]
        hidden = []
        for face in behind.tolist():
            corners = [surface.points[v] for v in surface.faces[face]]
            middle = sum(corners, Vector()) / int(totals[face])
            lift = (surface.normals[face] + normal) * eps
            for point in (middle, *(middle.lerp(corner, 0.9) for corner in corners)):
                hit = surface.bvh.ray_cast(point + lift, normal, 3.0 * reach)
                if hit[0] is None or hit[2] == face:
                    break  # seen from here
            else:
                hidden.append(face)
        return np.array(hidden, np.int64)

    def _between(self, faces, flat, starts, totals, axes, gap):
        """Which side faces have surface on both sides: the walls of holes and steps.

        The outer sides of an object have nothing beyond them.
        """
        across = self.surface.normal_array[faces] @ axes.T
        across /= np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1e-12)
        counts = totals[faces]
        first = np.cumsum(counts) - counts
        loops = np.arange(int(counts.sum())) - np.repeat(first - starts[faces], counts)
        points = flat[loops]
        middle = np.add.reduceat(points, first) / counts[:, None]
        away = ((points - np.repeat(middle, counts, 0)) * np.repeat(across, counts, 0)).sum(1)
        step = across * (np.maximum.reduceat(np.abs(away), first) + gap)[:, None]
        return self._covered(middle + step) & self._covered(middle - step)

    def _covered(self, points):
        """Which of the (n, 2) points lie on an indexed triangle."""
        found = np.zeros(len(points), bool)
        if not len(self.xy):
            return found
        nx, ny = self._grid_shape
        cell = np.floor((points - self._grid_origin) / self._grid_step).astype(np.int64)
        cell = np.clip(cell, 0, (nx - 1, ny - 1))
        index = cell[:, 0] * ny + cell[:, 1]
        start = self._cell_start[index]
        count = self._cell_start[index + 1] - start
        who = np.repeat(np.arange(len(points)), count)
        offset = np.arange(int(count.sum())) - np.repeat(np.cumsum(count) - count, count)
        ids = self._cell_ids[np.repeat(start, count) + offset]
        big = self._grid_overflow
        who = np.concatenate((who, np.repeat(np.arange(len(points)), len(big))))
        ids = np.concatenate((ids, np.tile(big, len(points))))
        a = self.xy[ids, 0]
        e1, e2 = self.xy[ids, 1] - a, self.xy[ids, 2] - a
        d = points[who] - a
        b1 = (d[:, 0] * e2[:, 1] - d[:, 1] * e2[:, 0]) / self.area[ids]
        b2 = (e1[:, 0] * d[:, 1] - e1[:, 1] * d[:, 0]) / self.area[ids]
        found[who[(b1 >= -1e-6) & (b2 >= -1e-6) & (b1 + b2 <= 1 + 1e-6)]] = True
        return found

    def _torn(self, triangle, s0, s1):
        return False

    def locate(self, point, near=None):
        return self.axes @ (np.array(times(point, self.space)) - self.origin)

    def textures(self, point):
        """Does the face under an object-space point carry the image?

        `locate` places any point on the flat image, even one on a bare face.
        """
        hit = self.surface.nearest(times(point, self.space))
        return hit is not None and self.face_rank[hit[2]] >= 0


def yielded_faces(charts, shapes, shown):
    """For each layer, the faces it only grazes that another layer faces head-on.

    A projected layer also runs down the sides of holes and steps. Such a side
    can be the front of the object for a layer on the next side, which wins.
    Returns a face mask (or None) per layer.
    """
    result = [None] * len(charts)
    for i, (chart, shape) in enumerate(zip(charts, shapes)):
        if not chart.projected:
            continue
        facing = chart.surface.normal_array @ np.array(shape.normal.normalized())
        grazed = (np.abs(facing) < 0.3) & (chart.face_rank >= 0)
        lost = np.zeros(len(grazed), bool)
        for j, (other, its) in enumerate(zip(charts, shapes)):
            if j == i or not shown[j]:
                continue
            direct = other.surface.normal_array @ np.array(its.normal.normalized()) > 0.7
            quad = np.asarray(its.quad, np.float64)
            margin = 1e-3 * layer_reach(quad)
            for face in np.flatnonzero(grazed & direct & (other.face_rank >= 0) & ~lost).tolist():
                first = other.surface.starts[face]
                outline = other.loop_xy[first:first + len(other.surface.faces[face])]
                lost[face] = overlaps(quad, outline, margin)
        if lost.any():
            result[i] = lost
    return result


def chart_of(obj, shape, reach=1.2):
    """The chart a layer is drawn on: projected, or unfolded with corners closed."""
    chart = flat_chart_of(obj, shape, reach)
    if chart.projected:
        return chart
    welds = shape.welds
    if welds is None:
        welds = corners_touched(chart, shape.quad)
    elif welds and not all(v in chart.corners for v in welds):
        welds = corners_touched(chart, shape.quad)  # the mesh changed since
    return chart.welded(welds) if welds else chart


def carry(source, target, point):
    """The chart point in `target` for the same spot of the mesh as `point` in `source`."""
    point = np.array(point, np.float64)
    if source is target or not source.covers(point):
        return point
    found = target.locate(source.to_surface(point), near=point)
    return point if found is None else found


def flat_chart_of(obj, shape, reach=1.2):
    """Build/reuse the exact local unfolding required by this layer."""
    surface = surface_of(obj, shape.space)
    if is_projected(surface, shape):
        key = (surface.signature, 'P', *shape.key(), tuple(shape.normal),
               shape.quad.tobytes(), shape.chart_radius)
        chart = _charts.pop(key, None) or ProjectedChart(surface, shape)
        _charts[key] = chart
        while len(_charts) > 24:
            del _charts[next(iter(_charts))]
        return chart
    stored_radius = float(getattr(shape, "chart_radius", 0.0))
    radius = (stored_radius if stored_radius > 0.0 else
              float(np.linalg.norm(shape.quad, axis=1).max()) * reach + 1e-4)
    spot = (surface.signature, *shape.key())
    key = (*spot, round(radius, 6))
    # Never substitute a wider chart: a wider unfolding can pull unrelated
    # cube faces into the same 2D net and create overlapping surface mappings.
    chart = _charts.pop(key, None)
    if chart is None:
        chart = Chart(surface, times(shape.anchor, shape.space), shape.right, radius,
                      start_face=shape.anchor_face_index)
        chart.space = shape.space.copy()
    _charts[key] = chart  # most recently used last
    while len(_charts) > 24:
        del _charts[next(iter(_charts))]
    return chart


def expand_chart_for_point(chart, shape, point):
    """Expand only as far as necessary to reach the face under ``point``."""
    if chart.projected:
        return chart
    scaled = times(point, shape.space)
    hit = chart.surface.nearest(scaled)
    if hit is None:
        return chart
    face = hit[2]
    if face < len(chart.face_rank) and chart.face_rank[face] >= 0:
        return chart
    surface = chart.surface
    if face in chart.unreachable or surface.island(face) != surface.island(chart.start_face):
        return chart

    anchor = times(shape.anchor, shape.space)
    _partial, limit = unfold(surface, anchor, shape.right, math.inf, stop_face=face,
                             return_distance=True, start_face=chart.start_face)
    if limit is None:
        chart.unreachable.add(face)
        return chart
    high = max(chart.radius, 1e-4)
    reached = None
    # Stop as soon as the requested face is popped from the priority queue.
    # The returned edge distance avoids expanding the chart across unrelated
    # cube faces simply because a large 2x/4x radius was requested.
    for _ in range(24):
        high *= 2.0
        _partial, reached = unfold(chart.surface, anchor, shape.right, high,
                                   stop_face=face, return_distance=True,
                                   start_face=chart.start_face)
        if reached is not None:
            break
    if reached is None:
        return chart

    radius = max(chart.radius, reached + max(1e-5, abs(reached) * 1e-6))
    shape.chart_radius = radius
    expanded = Chart(chart.surface, anchor, shape.right, radius,
                     start_face=chart.start_face)
    expanded.space = shape.space.copy()
    if face < len(expanded.face_rank) and expanded.face_rank[face] >= 0:
        spot = (chart.surface.signature, *shape.key())
        _charts[(*spot, round(radius, 6))] = expanded
        while len(_charts) > 24:
            del _charts[next(iter(_charts))]
        return expanded
    return chart


def remap_chart_point(old_chart, new_chart, point):
    """Preserve a chart point's surface location when its chart is expanded."""
    surface_point = old_chart.to_surface(point)
    mapped = new_chart.locate(surface_point, near=np.asarray(point, np.float64))
    return (np.asarray(point, np.float64).copy() if mapped is None
            else np.asarray(mapped, np.float64))


def is_convex(pts):
    signs = []
    size = max(max(abs(x), abs(y)) for x, y in pts)
    for i in range(4):
        a, b, c = pts[i], pts[(i + 1) % 4], pts[(i + 2) % 4]
        cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        if abs(cross) <= (size * size) * 1e-4:
            return False
        signs.append(cross > 0)
    return all(signs) or not any(signs)


def homography(src, dst):
    """3x3 matrix mapping the 4 points in src to the 4 points in dst."""
    rows, rhs = [], []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        rhs += [u, v]
    h = np.linalg.solve(np.array(rows, float), np.array(rhs, float))
    return np.append(h, 1.0).reshape(3, 3)


def projection(layer):
    """Chart -> image constants used by the shader, or None if the quad is degenerate."""
    quad = layer_shape(layer).quad
    center = quad.mean(0)
    flat = [tuple(p - center) for p in quad]
    if not is_convex(flat):
        return None
    uvs = [(1 - u if layer.flip_x else u, 1 - v if layer.flip_y else v)
           for u, v in CORNER_UVS]
    try:
        h = homography(flat, uvs)
    except np.linalg.LinAlgError:
        return None
    out = {}
    for row, key in enumerate("uvw"):
        out["A" + key] = (float(h[row, 0]), float(h[row, 1]), 0.0)
        out["c" + key] = float(h[row, 2] - h[row, 0] * center[0] - h[row, 1] * center[1])
    return out


def chart_key(tree):
    if "tl_key" not in tree:
        tree["tl_key"] = uuid.uuid4().hex[:6]
    return tree["tl_key"]


def chart_order(obj):
    """Drawable layers bottom to top: two of them share one mesh attribute."""
    return [l for l in reversed(list(obj.tl_layers)) if drawable(l) and l.wrapped]


def point_in_quad(point, quad, epsilon=None):
    """Return whether a 2D chart point lies inside or on a convex layer quad."""
    p = np.asarray(point, dtype=np.float64)
    q = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    edge_lengths = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
    scale = float(edge_lengths.max()) if len(edge_lengths) else 1.0
    eps = float(epsilon) if epsilon is not None else max(1e-10, scale * scale * 1e-8)
    crosses = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        edge = b - a
        rel = p - a
        crosses.append(edge[0] * rel[1] - edge[1] * rel[0])
    crosses = np.asarray(crosses)
    return bool(np.all(crosses >= -eps) or np.all(crosses <= eps))


def layer_at_surface_point(obj, world_point):
    """Index of the topmost visible layer covering a world-space surface point."""
    if obj is None or obj.type != 'MESH' or not len(obj.tl_layers):
        return None
    try:
        local_point = obj.matrix_world.inverted_safe() @ world_point
    except (AttributeError, ValueError):
        return None

    # chart_order is bottom-to-top, so the first match in reverse order is
    # the layer that visually covers the others at this surface location.
    ordered = chart_order(obj)
    shapes = [layer_shape(l) for l in ordered]
    charts = [chart_of(obj, shape) for shape in shapes]
    lost = yielded_faces(charts, shapes, [drawable(l) for l in ordered])
    for layer, shape, chart, mask in reversed(list(zip(ordered, shapes, charts, lost))):
        if not layer.visible or layer.opacity <= 1e-6 or projection(layer) is None:
            continue
        if chart.projected and not chart.textures(local_point):
            continue
        if mask is not None:
            hit = chart.surface.nearest(times(local_point, chart.space))
            if hit is not None and mask[hit[2]]:
                continue
        xy = chart.locate(local_point, near=shape.quad.mean(axis=0))
        if xy is not None and point_in_quad(xy, shape.quad):
            # Collection indices are what the layer list and active index use.
            return next((i for i, candidate in enumerate(obj.tl_layers)
                         if candidate.uid == layer.uid), None)
    return None


def remove_charts(obj, keep=()):
    tree = obj.tl_stack
    if not tree or "tl_key" not in tree or obj.mode == 'EDIT':
        return
    prefix = f"tl_{tree['tl_key']}_"
    for name in [a.name for a in obj.data.attributes if a.name.startswith(prefix)]:
        if name not in keep:
            obj.data.attributes.remove(obj.data.attributes[name])
    if not keep and "tl_charts" in tree:
        del tree["tl_charts"]


def write_charts(obj, tree):
    """Store every layer's flat coordinates on the mesh for the shader to read."""
    if obj.mode == 'EDIT':
        return
    mesh = obj.data
    key = chart_key(tree)
    layers = chart_order(obj)
    names = [f"tl_{key}_{i}" for i in range((len(layers) + 1) // 2)]
    shapes = [layer_shape(l) for l in layers]
    charts = [chart_of(obj, shape) for shape in shapes]
    shown = [drawable(l) for l in layers]
    state = repr([(c.surface.signature, c.radius, c.start_face,
                   layer_shape(l).key(), layer_shape(l).quad.tobytes(), c.welds, c.projected)
                  for c, l in zip(charts, layers)] + shown)
    if tree.get("tl_charts") == state and all(n in mesh.attributes for n in names):
        return
    remove_charts(obj, keep=names or ("",))
    lost = yielded_faces(charts, shapes, shown)
    totals = read(mesh.polygons, "loop_total", 1, np.int32)
    for slot, name in enumerate(names):
        data = np.full((len(mesh.loops), 4), SENTINEL, np.float32)
        for half, chart in enumerate(charts[slot * 2:slot * 2 + 2]):
            data[:, half * 2:half * 2 + 2] = chart.loop_xy
            mask = lost[slot * 2 + half]
            if mask is not None:
                data[np.repeat(mask, totals), half * 2:half * 2 + 2] = SENTINEL
        attribute = mesh.attributes.get(name) or mesh.attributes.new(name, 'FLOAT_COLOR', 'CORNER')
        attribute.data.foreach_set("color", data.ravel())
    tree["tl_charts"] = state
    mesh.update()


def migrate(obj):
    """Layers from older versions were flat projections: move them onto a chart."""
    for layer in obj.tl_layers:
        if layer.wrapped or obj.mode == 'EDIT':
            continue
        corners = [Vector(layer.corners[i * 3:i * 3 + 3]) for i in range(4)]
        space = Vector([abs(v) or 1.0 for v in obj.scale])
        surface = surface_of(obj, space)
        hit = surface.nearest(times(sum(corners, Vector()) / 4, space))
        if hit is None:
            continue
        anchor, normal = hit[0], hit[1]
        points = [times(p, space) - anchor for p in corners]
        right = (points[1] - points[0]) + (points[2] - points[3])
        right -= normal * right.dot(normal)
        if right.length < 1e-9:
            right = normal.orthogonal()
        right.normalize()
        up = normal.cross(right)
        with suspended():
            write_shape(layer, Shape(over(anchor, space), normal, right,
                                     [(p.dot(right), p.dot(up)) for p in points], space,
                                     anchor_face_index=hit[2]))
            bind_layer_anchor(obj, layer, surface, preferred_face=hit[2])


# ---------------------------------------------------------------------------
# Ray casting
# ---------------------------------------------------------------------------

def object_raycast(context, obj, origin, direction, distance=None):
    """World-space ray against one object's evaluated mesh. Returns (point, normal) or None."""
    ev = obj.evaluated_get(context.evaluated_depsgraph_get())
    inv = obj.matrix_world.inverted_safe()
    local_origin = inv @ origin
    local_dir = inv.to_3x3() @ direction.normalized()
    scale = local_dir.length
    if scale < 1e-12:
        return None
    kwargs = {} if distance is None else {"distance": distance * scale}
    hit, loc, nor, _ = ev.ray_cast(local_origin, local_dir / scale, **kwargs)
    if not hit:
        return None
    return obj.matrix_world @ loc, (inv.to_3x3().transposed() @ nor).normalized()


def scene_raycast(context, origin, direction):
    """Nearest visible mesh under the ray. Returns (object, point, normal) or None."""
    depsgraph = context.evaluated_depsgraph_get()
    start = origin.copy()
    for _ in range(64):
        hit, loc, nor, _, obj, matrix = context.scene.ray_cast(depsgraph, start, direction)
        if not hit:
            return None
        obj = obj.original
        # Skip non-meshes and collection/geometry instances: they cannot hold layers.
        if obj.type == 'MESH' and matrix == obj.matrix_world:
            return obj, loc.copy(), nor.normalized()
        start = loc + direction * 1e-4
    return None


def view_ray(region, rv3d, coord):
    direction = view3d_utils.region_2d_to_vector_3d(region, rv3d, coord)
    origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, coord)
    if not rv3d.is_perspective:
        origin = origin - direction * 1000.0
    return origin, direction


class ScreenVertexIndex:
    """Screen-space vertex projection built once at the start of a handle drag."""

    def __init__(self, context, obj):
        depsgraph = context.evaluated_depsgraph_get()
        mesh = obj.evaluated_get(depsgraph).data
        self.co = np.empty(len(mesh.vertices) * 3, np.float32)
        if len(mesh.vertices):
            mesh.vertices.foreach_get("co", self.co)
        self.co = self.co.reshape(-1, 3)
        matrix = np.asarray(context.region_data.perspective_matrix @ obj.matrix_world)
        clip = self.co @ matrix[:, :3].T + matrix[:, 3]
        self.front = np.flatnonzero(clip[:, 3] > 1e-6)
        size = np.array((context.region.width, context.region.height), np.float64)
        screen = (clip[self.front, :2] / clip[self.front, 3:] + 1.0) * 0.5 * size
        # Vertices far outside the view can never be snapped to.
        margin = 64.0 * context.preferences.system.ui_scale
        shown = np.all((screen > -margin) & (screen < size + margin), axis=1)
        self.front, self.screen = self.front[shown], screen[shown]

        # Mesh edges with both ends in front of the view, for edge snapping.
        edges = np.empty(len(mesh.edges) * 2, np.int32)
        if len(mesh.edges):
            mesh.edges.foreach_get("vertices", edges)
        edges = edges.reshape(-1, 2)
        depth = clip[:, 3]
        self.edges = edges[(depth[edges] > 1e-6).all(axis=1)]
        self.edge_depth = depth[self.edges]
        self.edge_screen = ((clip[self.edges, :2] / self.edge_depth[..., None] + 1.0)
                            * 0.5 * size)
        self.edge_low = self.edge_screen.min(axis=1)
        self.edge_high = self.edge_screen.max(axis=1)
        self.bin_size = 32.0 * context.preferences.system.ui_scale
        self.bins = {}
        if len(self.front):
            cells = np.floor(self.screen / self.bin_size).astype(np.int32)
            keys = cells[:, 0].astype(np.int64) * (1 << 32) + cells[:, 1]
            _, first, inverse, counts = np.unique(
                keys, return_index=True, return_inverse=True, return_counts=True)
            unique = cells[first]
            order = np.argsort(inverse, kind='stable')
            starts = np.r_[0, np.cumsum(counts)[:-1]]
            self.bins = {
                tuple(cell): order[start:start + count]
                for cell, start, count in zip(unique, starts, counts)
            }

    def nearest(self, context, obj, coord, radius):
        if not len(self.front):
            return None
        mouse = np.asarray(coord, np.float64)
        lo = np.floor((mouse - radius) / self.bin_size).astype(int)
        hi = np.floor((mouse + radius) / self.bin_size).astype(int)
        chunks = [self.bins[(x, y)]
                  for x in range(lo[0], hi[0] + 1)
                  for y in range(lo[1], hi[1] + 1)
                  if (x, y) in self.bins]
        if not chunks:
            return None
        candidates = np.concatenate(chunks)
        dist = np.hypot(*(self.screen[candidates] - mouse).T)
        within = np.flatnonzero(dist <= radius)
        if not len(within):
            return None
        close = candidates[within[np.argsort(dist[within])]]
        for i in close[:32]:
            world = obj.matrix_world @ Vector(self.co[self.front[i]])
            if self.visible(context, obj, world, self.screen[i]):
                return world
        return None

    def nearest_edge(self, context, obj, coord, radius):
        """World point on the closest visible mesh edge within `radius` pixels."""
        if not len(self.edges):
            return None
        mouse = np.asarray(coord, np.float64)
        near = np.flatnonzero((self.edge_low <= mouse + radius).all(axis=1) &
                              (self.edge_high >= mouse - radius).all(axis=1))
        if not len(near):
            return None
        a = self.edge_screen[near, 0]
        ab = self.edge_screen[near, 1] - a
        length = np.maximum((ab * ab).sum(axis=1), 1e-12)
        t = np.clip(((mouse - a) * ab).sum(axis=1) / length, 0.0, 1.0)
        points = a + ab * t[:, None]
        dist = np.hypot(*(points - mouse).T)
        within = np.flatnonzero(dist <= radius)
        for i in within[np.argsort(dist[within])][:32]:
            edge = near[i]
            # A fraction along the edge on screen is not the same fraction in 3D
            # in perspective view, so correct it with the depth of both ends.
            near_w, far_w = self.edge_depth[edge]
            u = t[i] * near_w / (t[i] * near_w + (1.0 - t[i]) * far_w)
            start, end = (Vector(self.co[v]) for v in self.edges[edge])
            world = obj.matrix_world @ start.lerp(end, float(u))
            if self.visible(context, obj, world, points[i]):
                return world
        return None

    def visible(self, context, obj, world, screen):
        """False when another part of the mesh covers this point."""
        tolerance = (max(obj.dimensions) or 1.0) * 2e-3
        origin, direction = view_ray(context.region, context.region_data, Vector(screen))
        hit = object_raycast(context, obj, origin, direction)
        return (not hit or (world - origin).dot(direction)
                <= (hit[0] - origin).dot(direction) + tolerance)


def nearest_vertex(context, obj, region, rv3d, coord, radius):
    """Compatibility helper for callers outside the drag operator."""
    return ScreenVertexIndex(context, obj).nearest(context, obj, coord, radius)


# ---------------------------------------------------------------------------
# Materials and shader nodes
# ---------------------------------------------------------------------------

_suspend = 0
_drag = None           # shape of the layer being dragged, not written to it yet


@contextmanager
def suspended():
    """Batch several property changes without rebuilding nodes after each one."""
    global _suspend
    _suspend += 1
    try:
        yield
    finally:
        _suspend -= 1


def output_node(tree):
    return tree.get_output_node('CYCLES') or tree.get_output_node('ALL')


def color_input(mat):
    """The colour socket layers are painted over (normally Principled Base Color)."""
    tree = mat.node_tree
    out = output_node(tree)
    if out is None:
        out = tree.nodes.new('ShaderNodeOutputMaterial')
    surface = out.inputs['Surface']
    if not surface.is_linked:
        bsdf = tree.nodes.new('ShaderNodeBsdfPrincipled')
        bsdf.location = out.location.x - 320, out.location.y
        tree.links.new(bsdf.outputs[0], surface)
    queue, seen = [surface.links[0].from_node], set()
    fallback = None
    while queue:
        node = queue.pop(0)
        if node.name in seen:
            continue
        seen.add(node.name)
        if node.type == 'BSDF_PRINCIPLED':
            return node.inputs['Base Color']
        if fallback is None and node.type != 'GROUP':
            fallback = node.inputs.get('Base Color') or node.inputs.get('Color')
        queue += [link.from_node for s in node.inputs for link in s.links]
    return fallback


def shared_with_others(mat, obj):
    return any(o != obj and any(s.material == mat for s in o.material_slots)
               for o in bpy.data.objects)


def is_layer_source(mat):
    """Materials in the list or used by a layer must never be painted on themselves."""
    return (any(item.material == mat for sc in bpy.data.scenes for item in sc.tl_settings.materials)
            or any(l.kind == 'MATERIAL' and l.material == mat
                   for o in bpy.data.objects for l in o.tl_layers))


def ensure_materials(obj):
    """Give every slot a node material that belongs to this object only."""
    if not obj.material_slots:
        obj.data.materials.append(None)
    copies = {}
    for slot in obj.material_slots:
        mat = slot.material
        if mat is None:
            mat = bpy.data.materials.new(f"{obj.name} Material")
        elif mat in copies:
            mat = copies[mat]
        elif shared_with_others(mat, obj) or is_layer_source(mat):
            original, mat = mat, mat.copy()
            copies[original] = mat
            node = original.node_tree and original.node_tree.nodes.get(STACK_NODE)
            if node and obj.tl_stack and node.node_tree == obj.tl_stack:
                remove_stack_nodes(original.node_tree)
        if slot.material != mat:
            if obj.data.users > 1:
                slot.link = 'OBJECT'
            slot.material = mat
        if not mat.node_tree:
            mat.use_nodes = True


def object_materials(obj):
    mats = []
    for slot in obj.material_slots:
        if slot.material and slot.material.node_tree and slot.material not in mats:
            mats.append(slot.material)
    return mats


def stack_tree(obj):
    """The node group holding this object's layers (duplicated objects get their own)."""
    tree = obj.tl_stack
    is_new = not tree or any(o != obj and o.tl_stack == tree for o in bpy.data.objects)
    if is_new:
        tree = bpy.data.node_groups.new(f"TL {obj.name}", 'ShaderNodeTree')
        obj.tl_stack = tree
    have = {(item.name, item.in_out) for item in tree.interface.items_tree}
    for out_name, in_name, kind in CHANNELS:
        if (in_name, 'INPUT') not in have:
            tree.interface.new_socket(in_name, in_out='INPUT', socket_type=kind)
        if (out_name, 'OUTPUT') not in have:
            tree.interface.new_socket(out_name, in_out='OUTPUT', socket_type=kind)
    return tree, is_new


def unwire_channel(tree, node, out_name, in_name):
    """Reconnect whatever fed this channel before the layers were inserted."""
    inp = node.inputs[in_name]
    source = inp.links[0].from_socket if inp.is_linked else None
    if source and source.node.name.startswith(GEOMETRY_NODE):
        source = None
    for target in [link.to_socket for link in node.outputs[out_name].links]:
        if source:
            tree.links.new(source, target)
        else:
            for link in list(target.links):
                tree.links.remove(link)
            if out_name != "Normal":
                target.default_value = inp.default_value
    for link in list(inp.links):
        tree.links.remove(link)


def insert_stack(mat, stack, channels):
    target = color_input(mat)
    if target is None:
        return
    tree, owner = mat.node_tree, target.node
    node = tree.nodes.get(STACK_NODE)
    if node is None:
        node = tree.nodes.new('ShaderNodeGroup')
        node.name = node.label = STACK_NODE
        node.location = owner.location.x - 220, owner.location.y + 160
    if node.node_tree != stack:
        node.node_tree = stack
    for out_name, in_name, _ in CHANNELS:
        if out_name == "Color":
            socket = target
        else:
            socket = owner.inputs.get(in_name) if owner.type == 'BSDF_PRINCIPLED' else None
        if socket is None:
            continue
        wired = socket.is_linked and socket.links[0].from_node == node
        if out_name not in channels:
            if wired:
                unwire_channel(tree, node, out_name, in_name)
        elif not wired:
            if socket.is_linked:
                tree.links.new(socket.links[0].from_socket, node.inputs[in_name])
            elif out_name == "Normal":
                geometry = tree.nodes.get(GEOMETRY_NODE)
                if geometry is None:
                    geometry = tree.nodes.new('ShaderNodeNewGeometry')
                    geometry.name = GEOMETRY_NODE
                    geometry.location = node.location.x - 200, node.location.y - 200
                tree.links.new(geometry.outputs['Normal'], node.inputs[in_name])
            else:
                node.inputs[in_name].default_value = socket.default_value
            tree.links.new(node.outputs[out_name], socket)


def remove_stack_nodes(tree):
    node = tree.nodes.get(STACK_NODE)
    if node is None:
        return
    for out_name, in_name, _ in CHANNELS:
        if out_name in node.outputs and in_name in node.inputs and node.outputs[out_name].is_linked:
            unwire_channel(tree, node, out_name, in_name)
    tree.nodes.remove(node)
    geometry = tree.nodes.get(GEOMETRY_NODE)
    if geometry:
        tree.nodes.remove(geometry)


def remove_stack(mat):
    remove_stack_nodes(mat.node_tree)


def source_of(layer):
    return layer.material if layer.kind == 'MATERIAL' else layer.image


def group_of(layer):
    """The group a layer is in, or None."""
    if not layer.group:
        return None
    return next((g for g in layer.id_data.tl_groups if g.uid == layer.group), None)


def drawable(layer):
    if not layer.visible or source_of(layer) is None:
        return False
    group = group_of(layer)
    return group is None or group.visible


class NodeBuilder:
    def __init__(self, tree):
        self.tree = tree

    def new(self, kind, name, x, y):
        node = self.tree.nodes.new(kind)
        node.name = name
        node.location = x, y
        node.hide = True
        return node

    def feed(self, socket, value):
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, socket)
        else:
            socket.default_value = value

    def math(self, op, a, b, name, x, y):
        node = self.new('ShaderNodeMath', name, x, y)
        node.operation = op
        self.feed(node.inputs[0], a)
        if b is not None:
            self.feed(node.inputs[1], b)
        return node.outputs[0]

    def vector(self, op, a, b=None, name="", x=0, y=0, scale=None):
        node = self.new('ShaderNodeVectorMath', name, x, y)
        node.operation = op
        self.feed(node.inputs[0], a)
        if b is not None:
            self.feed(node.inputs[1], b)
        if scale is not None:
            self.feed(node.inputs['Scale'], scale)
        return node.outputs['Value' if op == 'DOT_PRODUCT' else 'Vector']

    def combine(self, x_value, y_value, z_value, name, x, y):
        node = self.new('ShaderNodeCombineXYZ', name, x, y)
        for socket, value in zip(node.inputs, (x_value, y_value, z_value)):
            self.feed(socket, value)
        return node.outputs[0]

    def mix(self, data_type, factor, a, b, name, x, y, blend_type=None):
        node = self.new('ShaderNodeMix', name, x, y)
        node.data_type = data_type
        if blend_type:
            node.blend_type = blend_type
        kind = {'RGBA': 'Color', 'FLOAT': 'Float', 'VECTOR': 'Vector'}[data_type]
        self.feed(socket_by_id(node.inputs, 'Factor_Float'), factor)
        self.feed(socket_by_id(node.inputs, 'A_' + kind), a)
        self.feed(socket_by_id(node.inputs, 'B_' + kind), b)
        return socket_by_id(node.outputs, 'Result_' + kind)


def socket_by_id(sockets, identifier):
    return next(s for s in sockets if s.identifier == identifier)


# ---- turning a material into a node group whose textures follow the layer

def find_shader(tree):
    """(Principled node or None, fallback colour socket or None) behind the material output."""
    out = output_node(tree)
    if out is None or not out.inputs['Surface'].is_linked:
        return None, None
    queue, seen, fallback = [out.inputs['Surface'].links[0].from_node], set(), None
    while queue:
        node = queue.pop(0)
        if node.name in seen:
            continue
        seen.add(node.name)
        if node.type == 'BSDF_PRINCIPLED':
            return node, None
        if fallback is None and node.type != 'GROUP':
            fallback = node.inputs.get('Base Color') or node.inputs.get('Color')
        queue += [link.from_node for s in node.inputs for link in s.links]
    return None, fallback


def replace_normal_map(b, node, gin, geometry_normal):
    """Tangent normal maps must follow the layer's directions, not the mesh UVs."""
    tree = b.tree
    targets = [link.to_socket for link in node.outputs[0].links]
    color = node.inputs['Color']
    color = color.links[0].from_socket if color.is_linked else tuple(color.default_value[:3])
    strength = node.inputs['Strength']
    strength = strength.links[0].from_socket if strength.is_linked else strength.default_value
    mapped = b.new('ShaderNodeVectorMath', "", node.location.x, node.location.y)
    mapped.operation = 'MULTIPLY_ADD'
    b.feed(mapped.inputs[0], color)
    mapped.inputs[1].default_value = (2, 2, 2)
    mapped.inputs[2].default_value = (-1, -1, -1)
    split = b.new('ShaderNodeSeparateXYZ', "", node.location.x + 150, node.location.y)
    tree.links.new(mapped.outputs[0], split.inputs[0])
    t = b.vector('SCALE', b.vector('NORMALIZE', gin.outputs['Tangent']), scale=split.outputs['X'])
    bt = b.vector('SCALE', b.vector('NORMALIZE', gin.outputs['Bitangent']), scale=split.outputs['Y'])
    n = b.vector('SCALE', geometry_normal, scale=split.outputs['Z'])
    bent = b.vector('NORMALIZE', b.vector('ADD', b.vector('ADD', t, bt), n))
    offset = b.vector('SCALE', b.vector('SUBTRACT', bent, geometry_normal), scale=strength)
    result = b.vector('NORMALIZE', b.vector('ADD', geometry_normal, offset))
    for target in targets:
        tree.links.new(result, target)
    tree.nodes.remove(node)


def copy_settings(source, target, skip=()):
    """Copy every writable setting from one node (or node sub-structure) to another."""
    for prop in source.bl_rna.properties:
        key = prop.identifier
        if key == 'rna_type' or key in skip:
            continue
        value = getattr(source, key)
        if isinstance(value, bpy.types.ColorRamp):
            copy_ramp(value, getattr(target, key))
        elif isinstance(value, bpy.types.CurveMapping):
            copy_curves(value, getattr(target, key))
        elif prop.type == 'COLLECTION':
            continue
        elif not prop.is_readonly:
            try:
                setattr(target, key, value)
            except (AttributeError, TypeError, ValueError):
                pass
        elif prop.type == 'POINTER' and value is not None and not isinstance(value, bpy.types.ID):
            copy_settings(value, getattr(target, key))


def copy_ramp(source, target):
    copy_settings(source, target, skip={'elements'})
    while len(target.elements) < len(source.elements):
        target.elements.new(1.0)
    while len(target.elements) > len(source.elements):
        target.elements.remove(target.elements[-1])
    for old, new in zip(source.elements, target.elements):
        new.position, new.color = old.position, old.color


def copy_curves(source, target):
    copy_settings(source, target, skip={'curves'})
    for old, new in zip(source.curves, target.curves):
        while len(new.points) < len(old.points):
            new.points.new(0.5, 0.5)
        while len(new.points) > len(old.points):
            new.points.remove(new.points[-1])
        for a, b in zip(old.points, new.points):
            b.location, b.handle_type = a.location, a.handle_type
    target.update()


def matching_socket(sockets, socket, originals):
    found = next((s for s in sockets if s.identifier == socket.identifier), None)
    return found or sockets[list(originals).index(socket)]


def copy_nodes(source, target):
    """Rebuild a material's nodes inside a node group (Blender can't convert one directly)."""
    base = {p.identifier for p in bpy.types.ShaderNode.bl_rna.properties} - {'mute'}
    made = {}
    for old in source.nodes:
        node = target.nodes.new(old.bl_idname)
        node.name = old.name
        node.location = old.location
        copy_settings(old, node, skip=base)
        for olds, news in ((old.inputs, node.inputs), (old.outputs, node.outputs)):
            for socket in olds:
                if hasattr(socket, "default_value"):
                    try:
                        matching_socket(news, socket, olds).default_value = socket.default_value
                    except (AttributeError, TypeError, ValueError, IndexError):
                        pass
        made[old.name] = node
    for link in source.links:
        a, b = made[link.from_node.name], made[link.to_node.name]
        new = target.links.new(
            matching_socket(a.outputs, link.from_socket, link.from_node.outputs),
            matching_socket(b.inputs, link.to_socket, link.to_node.inputs))
        new.is_muted = link.is_muted


def source_group(mat):
    """Copy of a material as a group with Color/Roughness/Metallic/Normal/Alpha outputs."""
    tree = bpy.data.node_groups.new(f"TLS {mat.name}", 'ShaderNodeTree')
    copy_nodes(mat.node_tree, tree)
    tree["tl_source"] = True
    remove_stack_nodes(tree)
    preview = tree.nodes.get(PREVIEW_NODE)
    if preview:
        tree.nodes.remove(preview)
    for name in ("Vector", "Tangent", "Bitangent"):
        tree.interface.new_socket(name, in_out='INPUT', socket_type='NodeSocketVector')
    for name, kind in (("Color", 'NodeSocketColor'), ("Roughness", 'NodeSocketFloat'),
                       ("Metallic", 'NodeSocketFloat'), ("Normal", 'NodeSocketVector'),
                       ("Alpha", 'NodeSocketFloat')):
        tree.interface.new_socket(name, in_out='OUTPUT', socket_type=kind)
    b = NodeBuilder(tree)
    principled, fallback = find_shader(tree)
    gin = tree.nodes.new('NodeGroupInput')
    gout = tree.nodes.new('NodeGroupOutput')
    gout.is_active_output = True
    geometry = tree.nodes.new('ShaderNodeNewGeometry')

    vector = gin.outputs['Vector']
    skip = {'TEX_COORD', 'TEX_SKY', 'TEX_ENVIRONMENT', 'TEX_IES', 'TEX_POINTDENSITY'}
    for node in list(tree.nodes):
        if node.type in {'TEX_COORD', 'UVMAP'}:
            for output in node.outputs:
                if node.type == 'UVMAP' or output.name in {'Generated', 'UV', 'Object'}:
                    for link in list(output.links):
                        tree.links.new(vector, link.to_socket)
        elif node.type.startswith('TEX_') and node.type not in skip:
            socket = node.inputs.get('Vector')
            if socket and not socket.is_linked:
                tree.links.new(vector, socket)
    for node in [n for n in tree.nodes if n.type == 'NORMAL_MAP' and n.space == 'TANGENT']:
        replace_normal_map(b, node, gin, geometry.outputs['Normal'])

    gout.inputs['Color'].default_value = (*mat.diffuse_color[:3], 1.0)
    gout.inputs['Roughness'].default_value = 0.5
    gout.inputs['Alpha'].default_value = 1.0
    wanted = []
    if principled:
        wanted = [(name, principled.inputs[src]) for name, src in (
            ("Color", "Base Color"), ("Roughness", "Roughness"), ("Metallic", "Metallic"),
            ("Alpha", "Alpha"), ("Normal", "Normal"))]
    elif fallback:
        wanted = [("Color", fallback)]
    for name, socket in wanted:
        if socket.is_linked:
            tree.links.new(socket.links[0].from_socket, gout.inputs[name])
        elif name != "Normal":
            gout.inputs[name].default_value = socket.default_value
    if not gout.inputs['Normal'].is_linked:
        tree.links.new(geometry.outputs['Normal'], gout.inputs['Normal'])
    for node in [n for n in tree.nodes if n.type == 'OUTPUT_MATERIAL']:
        tree.nodes.remove(node)
    return tree


def tile_rows(layer):
    """Two rows that turn layer coordinates (u, v, 1) into texture coordinates."""
    if not is_tiled(layer):
        return (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)
    c, s = math.cos(layer.rotation), math.sin(layer.rotation)
    sx, sy = layer.tile_x / 100.0, layer.tile_y / 100.0
    return ((c / sx, -s / sx, 0.5 + layer.offset_x - 0.5 * (c - s) / sx),
            (s / sy, c / sy, 0.5 + layer.offset_y - 0.5 * (s + c) / sy))


def tile_directions(layer):
    """Object-space directions of the texture's U and V axes at the anchor (for normal maps)."""
    shape = layer_shape(layer)
    q = shape.quad
    axes = []
    for edge, flip in (((q[1] - q[0]) + (q[2] - q[3]), layer.flip_x),
                       ((q[3] - q[0]) + (q[2] - q[1]), layer.flip_y)):
        axes.append(edge / max(np.linalg.norm(edge), 1e-12) * (-1 if flip else 1))
    angle = layer.rotation if is_tiled(layer) else 0.0
    c, s = math.cos(angle), math.sin(angle)
    y = shape.normal.cross(shape.right)
    result = []
    for d in (axes[0] * c - axes[1] * s, axes[0] * s + axes[1] * c):
        world = shape.right * float(d[0]) + y * float(d[1])
        result.append(over(world, shape.space).normalized())
    return result


def anchor_normal_object(layer):
    shape = layer_shape(layer)
    return times(shape.normal, shape.space).normalized()


def build_stack(tree, layers, key):
    tree.nodes.clear()
    b = NodeBuilder(tree)
    group_in = tree.nodes.new('NodeGroupInput')
    group_in.location = -200, 300
    coords = tree.nodes.new('ShaderNodeTexCoord')
    coords.location = -400, 0
    result = {out_name: group_in.outputs[in_name] for out_name, in_name, _ in CHANNELS}
    sources = {}
    column = 0
    for layer in layers:  # bottom to top, the same order as chart_order
        k = layer.uid
        x, y = column * 1500, -200
        slot, half = divmod(column, 2)
        attr = b.new('ShaderNodeAttribute', f"{k}_chart", x - 500, y)
        attr.attribute_name = f"tl_{key}_{slot}"
        if half:
            split = b.new('ShaderNodeSeparateXYZ', f"{k}_split", x - 320, y)
            tree.links.new(attr.outputs['Color'], split.inputs[0])
            point = b.combine(split.outputs['Z'], attr.outputs['Alpha'], 0.0, f"{k}_point", x - 160, y)
        else:
            point = attr.outputs['Color']
        raw = {}
        for row, key_name in enumerate("uvw"):
            d = b.vector('DOT_PRODUCT', point, (0, 0, 0), f"{k}_A{key_name}", x, y - row * 60)
            raw[key_name] = b.math('ADD', d, 0.0, f"{k}_c{key_name}", x + 180, y - row * 60)
        u = b.math('DIVIDE', raw["u"], raw["w"], f"{k}_u", x + 360, y)
        v = b.math('DIVIDE', raw["v"], raw["w"], f"{k}_v", x + 360, y - 60)

        uv1 = b.combine(u, v, 1.0, f"{k}_uv", x + 540, y)
        tx = b.vector('DOT_PRODUCT', uv1, (1, 0, 0), f"{k}_tx", x + 720, y)
        ty = b.vector('DOT_PRODUCT', uv1, (0, 1, 0), f"{k}_ty", x + 720, y - 60)
        mapped = b.combine(tx, ty, 0.0, f"{k}_mapped", x + 900, y)
        window = crop_window(layer)
        if window:  # wrap inside the cropped part, so that is what repeats
            if is_tiled(layer):
                mapped = b.vector('FRACTION', mapped, name=f"{k}_wrap", x=x + 940, y=y)
            mapped = b.vector('MULTIPLY', mapped, (window[2], window[3], 0.0),
                              f"{k}_crop_size", x + 980, y)
            mapped = b.vector('ADD', mapped, (window[0], window[1], 0.0),
                              f"{k}_crop_origin", x + 1020, y)

        if layer.kind == 'MATERIAL':
            mat = layer.material
            if mat not in sources:
                sources[mat] = source_group(mat)
            look = b.new('ShaderNodeGroup', f"{k}_material", x + 1100, y + 100)
            look.node_tree = sources[mat]
            look.hide = False
            b.feed(look.inputs['Vector'], mapped)
            # Carry the directions from the anchor face onto whichever face is shaded.
            normal = coords.outputs['Normal']
            n0 = b.vector('ADD', (0, 0, 0), (0, 0, 0), f"{k}_N0", x + 200, y + 300)
            facing = b.math('MAXIMUM', b.math('ADD', b.vector('DOT_PRODUCT', n0, normal), 1.0,
                                              "", x + 400, y + 300), 0.05, "", x + 500, y + 300)
            bisector = b.vector('ADD', n0, normal)
            for axis, socket in (("T", "Tangent"), ("B", "Bitangent")):
                d0 = b.vector('ADD', (0, 0, 0), (0, 0, 0), f"{k}_{axis}", x + 200, y + 400)
                amount = b.math('DIVIDE', b.vector('DOT_PRODUCT', d0, normal), facing,
                                "", x + 600, y + 400)
                carried = b.vector('SUBTRACT', d0, b.vector('SCALE', bisector, scale=amount))
                turn = b.new('ShaderNodeVectorTransform', f"{k}_{axis}_world", x + 900, y + 400)
                turn.vector_type = 'VECTOR'
                turn.convert_from, turn.convert_to = 'OBJECT', 'WORLD'
                b.feed(turn.inputs[0], carried)
                b.feed(look.inputs[socket], turn.outputs[0])
        else:
            look = b.new('ShaderNodeTexImage', f"{k}_tex", x + 1100, y + 100)
            look.hide = False
            look.image = layer.image
            look.extension = 'REPEAT' if is_tiled(layer) else 'EXTEND'
            b.feed(look.inputs['Vector'], mapped)

        # Mask: inside the layer, on a face the chart reaches.
        au = b.math('ABSOLUTE', b.math('SUBTRACT', u, 0.5, f"{k}_su", x + 540, y - 120),
                    None, f"{k}_au", x + 720, y - 120)
        av = b.math('ABSOLUTE', b.math('SUBTRACT', v, 0.5, f"{k}_sv", x + 540, y - 180),
                    None, f"{k}_av", x + 720, y - 180)
        mask = b.math('MULTIPLY',
                      b.math('LESS_THAN', au, 0.500001, f"{k}_in_u", x + 900, y - 120),
                      b.math('LESS_THAN', av, 0.500001, f"{k}_in_v", x + 900, y - 180),
                      f"{k}_m1", x + 1080, y - 150)
        front = b.math('GREATER_THAN', raw["w"], 0.0, f"{k}_front", x + 900, y - 240)
        mask = b.math('MULTIPLY', mask, front, f"{k}_m2", x + 1080, y - 210)
        along = b.math('ABSOLUTE', b.vector('DOT_PRODUCT', point, (1, 0, 0), f"{k}_x", x, y - 300),
                       None, f"{k}_ax", x + 180, y - 300)
        valid = b.math('LESS_THAN', along, SENTINEL / 10, f"{k}_valid", x + 540, y - 300)
        mask = b.math('MULTIPLY', mask, valid, f"{k}_m3", x + 1080, y - 270)

        mask = b.math('MULTIPLY', mask, look.outputs['Alpha'], f"{k}_m5", x + 1280, y - 30)
        mask = b.math('MULTIPLY', mask, 1.0, f"{k}_opacity", x + 1280, y + 30)

        result["Color"] = b.mix('RGBA', mask, result["Color"], look.outputs['Color'],
                                f"{k}_mix", x + 1350, y + 200, layer.blend)
        if layer.kind == 'MATERIAL':
            for name, data_type in (("Roughness", 'FLOAT'), ("Metallic", 'FLOAT'),
                                    ("Normal", 'VECTOR')):
                result[name] = b.mix(data_type, mask, result[name], look.outputs[name],
                                     f"{k}_mix_{name}", x + 1350, y + 150)
        column += 1
        set_values(tree, layer)
    group_out = tree.nodes.new('NodeGroupOutput')
    group_out.location = column * 1500 + 100, 0
    if sources:
        result["Normal"] = b.vector('NORMALIZE', result["Normal"], name="TL_normalize",
                                    x=column * 1500, y=-100)
    for out_name, _, _ in CHANNELS:
        tree.links.new(result[out_name], group_out.inputs[out_name])


def remove_unused_sources():
    for group in [g for g in bpy.data.node_groups if g.get("tl_source") and not g.users]:
        bpy.data.node_groups.remove(group)


def put(node, value, index=1):
    """Write a node input only if it differs: every write makes Blender update the material."""
    socket = node.inputs[index]
    old = socket.default_value
    pairs = zip(old, value) if hasattr(value, "__len__") else ((old, value),)
    if any(abs(a - b) > 1e-6 * max(1.0, abs(b)) for a, b in pairs):
        socket.default_value = value


def set_values(tree, layer):
    """Push a layer's numbers into its nodes. No shader recompile needed."""
    k, nodes = layer.uid, tree.nodes
    proj = projection(layer)
    put(nodes[f"{k}_opacity"], 0.0 if proj is None else layer.opacity)
    if proj is None:
        return
    for key in "uvw":
        put(nodes[f"{k}_A{key}"], proj["A" + key])
        put(nodes[f"{k}_c{key}"], proj["c" + key])
    for name, row in zip(("tx", "ty"), tile_rows(layer)):
        put(nodes[f"{k}_{name}"], row)
    if layer.kind == 'MATERIAL':
        put(nodes[f"{k}_N0"], anchor_normal_object(layer), 0)
        for name, direction in zip("TB", tile_directions(layer)):
            put(nodes[f"{k}_{name}"], direction, 0)


def sync(obj, rebuild=True):
    """Make the object's materials match its layer list."""
    if _suspend or obj is None or obj.type != 'MESH':
        return
    migrate(obj)
    visible = [l for l in chart_order(obj) if l.wrapped]
    if not visible:
        for mat in object_materials(obj):
            if not shared_with_others(mat, obj):
                remove_preview_node(mat)
                remove_stack(mat)
        remove_charts(obj)
        _dirty.discard(obj.name)
        return
    ensure_materials(obj)
    tree, is_new = stack_tree(obj)
    # Roughness, metallic and normal are only touched when a material layer needs them.
    channels = {"Color"}
    if any(l.kind == 'MATERIAL' for l in visible):
        channels |= {"Roughness", "Metallic", "Normal"}
    if is_new and "tl_key" in tree:
        del tree["tl_key"]
    write_charts(obj, tree)
    if rebuild or is_new or any(f"{l.uid}_valid" not in tree.nodes for l in visible):
        build_stack(tree, visible, chart_key(tree))
        remove_unused_sources()
        tree.update_tag()
    else:
        for layer in visible:
            set_values(tree, layer)
    for mat in object_materials(obj):
        insert_stack(mat, tree, channels)
    # Keep the last completed composite (or a neutral placeholder for the very
    # first layer) active in Solid/Texture view while the next preview is built.
    hold_preview_node(obj)
    mark_preview_dirty(obj.name)


# ---------------------------------------------------------------------------
# Solid-mode preview. Solid view with Color: Texture cannot run shader nodes,
# it only shows an image, so the layers are painted into one in UV space.
# ---------------------------------------------------------------------------

_dirty = set()     # names of objects whose preview may be out of date
_done = {}         # object name -> state the preview was last painted from
_texels = {}       # object name -> (mesh signature, texel data)
_pixels = {}       # image name -> (size, linear RGBA array)
_preview_jobs = {} # object name -> incremental preview generator
_PREVIEW_WORK_PIXELS = 180_000
_PREVIEW_RASTER_ROWS = 64


def mark_preview_dirty(name):
    """Schedule a preview and close any obsolete staging-image job."""
    if name is not None:
        job = _preview_jobs.pop(name, None)
        if job is not None:
            try:
                job.close()
            except (AttributeError, RuntimeError):
                pass
    _dirty.add(name)

# Long maintenance operations run as small main-thread tasks separated by
# Blender timer ticks. This gives the viewport time to redraw between objects,
# images, and materials instead of doing the entire refresh in one operator.
_processing = False
_processing_label = ""
_processing_done = 0
_processing_total = 0
_processing_tasks = deque()
_processing_errors = []
_processing_interval = 0.035


def processing_active():
    return _processing


def draw_processing_status(layout):
    if _processing:
        layout.label(text=_processing_label or "Processing Texture Layers...", icon='TIME')
        layout.enabled = False


def _update_processing_status():
    wm = bpy.context.window_manager
    if not wm:
        return
    message = None
    if _processing:
        message = f"Texture Layers: {_processing_label} ({_processing_done}/{_processing_total})"
    for window in wm.windows:
        try:
            window.workspace.status_text_set(message)
        except (AttributeError, RuntimeError):
            pass


def _finish_processing():
    global _processing, _processing_label, _processing_done, _processing_total
    _processing = False
    _processing_label = ""
    _processing_done = 0
    _processing_total = 0
    _processing_tasks.clear()
    _update_processing_status()
    redraw_views()
    if _processing_errors:
        print("Texture Layers: background processing finished with errors:")
        for message in _processing_errors:
            print("  -", message)
    _processing_errors.clear()


def _processing_timer():
    global _processing_label, _processing_done
    if not _processing:
        return None
    if not _processing_tasks:
        _finish_processing()
        return None

    label, callback = _processing_tasks.popleft()
    _processing_label = label
    _update_processing_status()
    try:
        callback()
    except Exception as exc:
        _processing_errors.append(f"{label}: {exc}")
        traceback.print_exc()
    _processing_done += 1
    redraw_views()

    if not _processing_tasks:
        _finish_processing()
        return None
    return _processing_interval


def queue_processing(tasks, *, append=False):
    """Queue (label, callback) pairs and process one callback per timer tick."""
    global _processing, _processing_label, _processing_done, _processing_total
    if not tasks:
        return False
    if _processing and not append:
        return False
    if not _processing:
        _processing = True
        _processing_label = "Preparing..."
        _processing_done = 0
        _processing_total = 0
        _processing_errors.clear()
    _processing_tasks.extend(tasks)
    _processing_total = _processing_done + len(_processing_tasks)
    _update_processing_status()
    if not bpy.app.timers.is_registered(_processing_timer):
        bpy.app.timers.register(_processing_timer, first_interval=_processing_interval)
    redraw_views()
    return True


def cancel_processing():
    global _processing, _processing_label, _processing_done, _processing_total
    _processing = False
    _processing_label = ""
    _processing_done = 0
    _processing_total = 0
    _processing_tasks.clear()
    if bpy.app.timers.is_registered(_processing_timer):
        bpy.app.timers.unregister(_processing_timer)
    _update_processing_status()


def reset_preview_cache():
    _done.clear()
    _texels.clear()
    _pixels.clear()
    _preview_jobs.clear()
    _dirty.clear()
    _dirty.add(None)  # None: look for objects with layers


def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((np.maximum(x, 0) + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.maximum(x, 0) ** (1 / 2.4) - 0.055)


SRGB_TABLE = linear_to_srgb(np.linspace(0, 1, 8192)).astype(np.float32)
SRGB_DECODE = srgb_to_linear(np.arange(256) / 255.0).astype(np.float32)


def linear_pixels(image):
    width, height = image.size
    cached = _pixels.get(image.name_full)
    if cached and cached[0] == (width, height):
        return cached[1]
    channels = image.channels
    data = np.empty(width * height * channels, np.float32)
    image.pixels.foreach_get(data)
    step = max(1, math.ceil(max(width, height) / 2048))
    data = data.reshape(height, width, channels)[::step, ::step]
    if channels == 4:
        rgba = np.ascontiguousarray(data)
    else:
        rgba = np.ones(data.shape[:2] + (4,), np.float32)
        rgba[..., :3] = data[..., :3] if channels >= 3 else data[..., :1]
    if not image.is_float and image.colorspace_settings.name == 'sRGB':
        steps = (rgba[..., :3] * 255.0 + 0.5).astype(np.uint8)  # 8-bit source
        rgba[..., :3] = SRGB_DECODE[steps]
    _pixels[image.name_full] = ((width, height), rgba)
    return rgba


def sample(pixels, u, v):
    """Bilinear lookup, clamped at the edges."""
    h, w = pixels.shape[:2]
    x = np.clip(u * w - 0.5, 0, w - 1)
    y = np.clip(v * h - 0.5, 0, h - 1)
    x0, y0 = x.astype(np.int32), y.astype(np.int32)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    low = pixels[y0, x0] * (1 - fx) + pixels[y0, x1] * fx
    high = pixels[y1, x0] * (1 - fx) + pixels[y1, x1] * fx
    return low * (1 - fy) + high * fy


def blend(mode, a, b, f):
    """The same formulas as the shader's Mix node."""
    f = f[:, None]
    if mode == 'MULTIPLY':
        return a * (1 - f + f * b)
    if mode == 'ADD':
        return a + f * b
    if mode == 'SCREEN':
        return 1 - (1 - f + f * (1 - b)) * (1 - a)
    if mode == 'OVERLAY':
        return np.where(a < 0.5, a * (1 - f + 2 * f * b), 1 - (1 - f + 2 * f * (1 - b)) * (1 - a))
    if mode == 'DARKEN':
        b = np.minimum(a, b)
    elif mode == 'LIGHTEN':
        b = np.maximum(a, b)
    elif mode == 'COLOR':
        top, low = b.max(1, keepdims=True), b.min(1, keepdims=True)
        tinted = b * a.max(1, keepdims=True) / np.maximum(top, 1e-8)
        b = np.where(top - low > 1e-8, tinted, a)
    return a * (1 - f) + b * f


def rasterize(tri_uv, width, height=None):
    """Which triangle covers each texel of a width x height preview, and where on it."""
    if height is None:
        height = width
    width, height = int(width), int(height)
    dimensions = np.array((width, height), np.float64)
    owner = np.full(width * height, -1, np.int32)
    bary = np.zeros((width * height, 3), np.float32)
    p = tri_uv.astype(np.float64) * dimensions - 0.5
    a, e1, e2 = p[:, 0], p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    area = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    low = np.clip(np.ceil(p.min(1) - 1e-4), (0, 0), (width, height)).astype(np.int64)
    high = np.clip(np.floor(p.max(1) + 1e-4), (-1, -1), (width - 1, height - 1)).astype(np.int64)
    box = np.maximum(high - low + 1, 0)
    count = box[:, 0] * box[:, 1] * (np.abs(area) > 1e-9)
    ids = np.flatnonzero(count)
    batch = np.cumsum(count[ids]) // 1_000_000  # limits memory use
    for number in np.unique(batch):
        chunk = ids[batch == number]
        n = count[chunk]
        t = np.repeat(chunk, n)
        local = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        x = low[t, 0] + local % box[t, 0]
        y = low[t, 1] + local // box[t, 0]
        dx, dy = x - a[t, 0], y - a[t, 1]
        b1 = (dx * e2[t, 1] - dy * e2[t, 0]) / area[t]
        b2 = (e1[t, 0] * dy - e1[t, 1] * dx) / area[t]
        inside = (b1 >= -1e-5) & (b2 >= -1e-5) & (b1 + b2 <= 1 + 1e-5)
        index = y[inside] * width + x[inside]
        owner[index] = t[inside]
        bary[index] = np.stack([1 - b1 - b2, b1, b2], 1)[inside]
    return owner, bary


def texel_data(obj, mesh, uv_name, width, height=None):
    """The triangle behind every used texel (cached per mesh and preview size)."""
    if height is None:
        height = width
    width, height = int(width), int(height)
    mesh.calc_loop_triangles()
    tris = mesh.loop_triangles
    loops = read(tris, "loops", 3, np.int32)
    verts = read(tris, "vertices", 3, np.int32)
    material = read(tris, "material_index", 1, np.int32)
    co = read(mesh.vertices, "co", 3)
    uvs = {layer.name: read(layer.uv, "vector", 2) for layer in mesh.uv_layers}
    signature = hash((uv_name, width, height, co.tobytes(), loops.tobytes(),
                      material.tobytes(), *(u.tobytes() for u in uvs.values())))
    cached = _texels.get(obj.name)
    if cached and cached[0] == signature:
        return signature, cached[1]

    owner, bary = rasterize(uvs[uv_name][loops], width, height)
    # Grow the islands a little so seams do not show the background.
    source = np.where(owner >= 0, np.arange(width * height), -1).reshape(height, width)
    for _ in range(PREVIEW_MARGIN):
        for shift, axis in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
            source = np.where(source < 0, np.roll(source, shift, axis), source)
    source = source.ravel()
    index = np.flatnonzero(source >= 0)
    origin = source[index]
    t, weights = owner[origin], bary[origin]
    data = {
        "index": index, "loops": loops[t], "weights": weights, "material": material[t],
        "uv": {name: np.einsum('ij,ijk->ik', weights, u[loops[t]]) for name, u in uvs.items()},
    }
    _texels[obj.name] = (signature, data)
    return signature, data


def base_of(mat, render_uv):
    """What lies under the layers: (colour, None, None) or (None, image, uv name)."""
    stack = mat.node_tree.nodes.get(STACK_NODE) if mat and mat.node_tree else None
    if stack is None:
        color = tuple(mat.diffuse_color[:3]) if mat else (0.8, 0.8, 0.8)
        return color, None, None
    socket = stack.inputs[0]
    if not socket.is_linked:
        return tuple(socket.default_value[:3]), None, None
    node = socket.links[0].from_node
    if node.type == 'TEX_IMAGE' and node.image and node.image.size[0]:
        uv = render_uv
        vector = node.inputs['Vector']
        if vector.is_linked and vector.links[0].from_node.type == 'UVMAP':
            uv = vector.links[0].from_node.uv_map or render_uv
        return None, node.image, uv
    # Procedural colour: Solid mode cannot show it, use the plain colour instead.
    target = color_input(mat)
    return tuple(target.default_value[:3]), None, None


def layer_state(layer):
    look = material_look(layer.material) if layer.kind == 'MATERIAL' else None
    return (layer.uid, source_of(layer).name_full, layer.blend, layer.opacity, layer.flip_x,
            layer.flip_y, tile_rows(layer), crop_window(layer), is_tiled(layer),
            (look[0], look[1].name_full if look[1] else None,
             layer.material.get("tl_swatch_state")) if look else None,
            tuple(layer.anchor), tuple(layer.anchor_normal), tuple(layer.anchor_right),
            tuple(layer.space), int(layer.anchor_face_index), float(layer.chart_radius),
            tuple(layer_shape(layer).quad.ravel()), layer.welds, layer.mapping)


def paint_preview(obj, mesh, data, bases, width, height=None):
    """RGBA pixels of the whole layer stack, in sRGB."""
    if height is None:
        height = width
    width, height = int(width), int(height)
    color = np.zeros((len(data["index"]), 3), np.float32)
    slot = np.clip(data["material"], 0, len(bases) - 1)
    for number, (flat, image, uv_name) in enumerate(bases):
        where = np.flatnonzero(slot == number)
        if image is None:
            color[where] = flat
        else:
            uv = data["uv"].get(uv_name)
            if uv is not None:
                color[where] = sample(linear_pixels(image), *(uv[where] % 1.0).T)[:, :3]

    key = obj.tl_stack.get("tl_key") if obj.tl_stack else None
    charts = {}
    for column, layer in enumerate(chart_order(obj)):
        name = f"tl_{key}_{column // 2}"
        if name not in charts:
            attribute = mesh.attributes.get(name)
            if attribute is None or not len(attribute.data):
                continue
            charts[name] = read(attribute.data, "color", 4)
        proj = projection(layer)
        if proj is None:
            continue
        pair = charts[name][:, column % 2 * 2:column % 2 * 2 + 2]
        xy = np.einsum('ij,ijk->ik', data["weights"], pair[data["loops"]])
        sel = np.flatnonzero(np.abs(xy[:, 0]) < SENTINEL / 10)
        vec = {k: np.array(proj[k][:2], np.float32) for k in ("Au", "Av", "Aw")}
        w = xy[sel] @ vec["Aw"] + proj["cw"]
        sel, w = sel[w > 0], w[w > 0]
        u = (xy[sel] @ vec["Au"] + proj["cu"]) / w
        v = (xy[sel] @ vec["Av"] + proj["cv"]) / w
        inside = (np.abs(u - 0.5) <= 0.500001) & (np.abs(v - 0.5) <= 0.500001)
        sel, u, v = sel[inside], u[inside], v[inside]
        flat, image = material_look(layer.material) if layer.kind == 'MATERIAL' else (None, layer.image)
        if image is not None and image.size[0]:
            if is_tiled(layer) or layer.kind == 'MATERIAL':
                rows = np.array(tile_rows(layer), np.float32)
                u, v = [(r[0] * u + r[1] * v + r[2]) % 1.0 for r in rows]
            window = crop_window(layer)
            if window:
                u, v = window[0] + u * window[2], window[1] + v * window[3]
            rgba = sample(linear_pixels(image), u, v)
        else:
            rgba = np.tile(np.array((*(flat or (0.8, 0.8, 0.8)), 1.0), np.float32), (len(sel), 1))
        alpha = rgba[:, 3] if layer.kind == 'IMAGE' else 1.0
        color[sel] = blend(layer.blend, color[sel], rgba[:, :3],
                           np.broadcast_to(alpha * layer.opacity, len(sel)).astype(np.float32))

    out = np.ones((width * height, 4), np.float32)
    encoded = SRGB_TABLE[(np.clip(color, 0, 1) * (len(SRGB_TABLE) - 1) + 0.5).astype(np.int32)]
    if len(encoded):
        out[:, :3] = encoded[0]
        out[data["index"], :3] = encoded
    return out


def rasterize_steps(tri_uv, width, height):
    """Yield between bounded UV-raster batches; return (owner, barycentric)."""
    width, height = int(width), int(height)
    dimensions = np.array((width, height), np.float64)
    owner = np.full(width * height, -1, np.int32)
    bary = np.zeros((width * height, 3), np.float32)
    p = tri_uv.astype(np.float64) * dimensions - 0.5
    a, e1, e2 = p[:, 0], p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    area = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    low = np.clip(np.ceil(p.min(1) - 1e-4), (0, 0), (width, height)).astype(np.int64)
    high = np.clip(np.floor(p.max(1) + 1e-4), (-1, -1), (width - 1, height - 1)).astype(np.int64)

    for y0 in range(0, height, _PREVIEW_RASTER_ROWS):
        y1 = min(height, y0 + _PREVIEW_RASTER_ROWS)
        band_low_y = np.maximum(low[:, 1], y0)
        band_high_y = np.minimum(high[:, 1], y1 - 1)
        box_w = np.maximum(high[:, 0] - low[:, 0] + 1, 0)
        box_h = np.maximum(band_high_y - band_low_y + 1, 0)
        count = box_w * box_h * (np.abs(area) > 1e-9)
        ids = np.flatnonzero(count)
        if not len(ids):
            yield
            continue

        # Group triangles so each event-loop slice touches a bounded amount of
        # candidate pixels. Splitting a single very large triangle is supported.
        batch_ids = np.cumsum(count[ids] - 1) // _PREVIEW_WORK_PIXELS
        for batch_id in np.unique(batch_ids):
            group = ids[batch_ids == batch_id]
            group_counts = count[group]
            if int(group_counts.max(initial=0)) > _PREVIEW_WORK_PIXELS:
                # Very large UV triangles need their own smaller slices.
                for tri in group:
                    total = int(count[tri])
                    for start in range(0, total, _PREVIEW_WORK_PIXELS):
                        end = min(total, start + _PREVIEW_WORK_PIXELS)
                        local = np.arange(start, end, dtype=np.int64)
                        x = low[tri, 0] + local % box_w[tri]
                        y = band_low_y[tri] + local // box_w[tri]
                        dx, dy = x - a[tri, 0], y - a[tri, 1]
                        b1 = (dx * e2[tri, 1] - dy * e2[tri, 0]) / area[tri]
                        b2 = (e1[tri, 0] * dy - e1[tri, 1] * dx) / area[tri]
                        inside = (b1 >= -1e-5) & (b2 >= -1e-5) & (b1 + b2 <= 1 + 1e-5)
                        index = y[inside] * width + x[inside]
                        owner[index] = tri
                        bary[index] = np.stack((1 - b1 - b2, b1, b2), 1)[inside]
                        yield
            else:
                starts = np.cumsum(group_counts, dtype=np.int64) - group_counts
                total = int(group_counts.sum())
                tri_ids = np.repeat(group, group_counts)
                local = np.arange(total, dtype=np.int64) - np.repeat(starts, group_counts)
                x = low[tri_ids, 0] + local % box_w[tri_ids]
                y = band_low_y[tri_ids] + local // box_w[tri_ids]
                dx, dy = x - a[tri_ids, 0], y - a[tri_ids, 1]
                b1 = (dx * e2[tri_ids, 1] - dy * e2[tri_ids, 0]) / area[tri_ids]
                b2 = (e1[tri_ids, 0] * dy - e1[tri_ids, 1] * dx) / area[tri_ids]
                inside = (b1 >= -1e-5) & (b2 >= -1e-5) & (b1 + b2 <= 1 + 1e-5)
                index = y[inside] * width + x[inside]
                owner[index] = tri_ids[inside]
                bary[index] = np.stack((1 - b1 - b2, b1, b2), 1)[inside]
                yield
    return owner, bary


def texel_data_steps(obj, mesh, uv_name, width, height):
    """Incrementally rasterize UVs; return cached-compatible texel data."""
    mesh.calc_loop_triangles()
    tris = mesh.loop_triangles
    loops = read(tris, "loops", 3, np.int32)
    material = read(tris, "material_index", 1, np.int32)
    uvs = {layer.name: read(layer.uv, "vector", 2) for layer in mesh.uv_layers}
    if uv_name not in uvs:
        return None, None
    co = read(mesh.vertices, "co", 3)
    signature = hash((uv_name, width, height, co.tobytes(), loops.tobytes(),
                      material.tobytes(), *(u.tobytes() for u in uvs.values())))
    cached = _texels.get(obj.name)
    if cached and cached[0] == signature:
        return signature, cached[1]

    owner, bary = yield from rasterize_steps(uvs[uv_name][loops], width, height)
    source = np.where(owner >= 0, np.arange(width * height), -1).reshape(height, width)
    for _ in range(PREVIEW_MARGIN):
        for shift, axis in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
            source = np.where(source < 0, np.roll(source, shift, axis), source)
            yield
    source = source.ravel()
    index = np.flatnonzero(source >= 0)
    yield
    # Gathering per-texel data in one go took hundreds of milliseconds at 2048+.
    count = len(index)
    data = {
        "index": index,
        "loops": np.empty((count, 3), loops.dtype),
        "weights": np.empty((count, 3), np.float32),
        "material": np.empty(count, material.dtype),
        "uv": {name: np.empty((count, 2), np.float32) for name in uvs},
    }
    for start in range(0, count, _PREVIEW_WORK_PIXELS):
        part = slice(start, start + _PREVIEW_WORK_PIXELS)
        origin = source[index[part]]
        t, weights = owner[origin], bary[origin]
        corners = loops[t]
        data["loops"][part] = corners
        data["weights"][part] = weights
        data["material"][part] = material[t]
        for name, uv in uvs.items():
            data["uv"][name][part] = np.einsum('ij,ijk->ik', weights, uv[corners])
        yield
    _texels[obj.name] = (signature, data)
    return signature, data


def snapshot_layers(obj, mesh):
    """Copy what the painter needs before it first yields.

    Layers and the evaluated mesh can be freed or reordered between timer ticks,
    so the incremental job must not hold on to them.
    """
    key = obj.tl_stack.get("tl_key") if obj.tl_stack else None
    charts, layers = {}, []
    for column, layer in enumerate(chart_order(obj)):
        name = f"tl_{key}_{column // 2}"
        if name not in charts:
            attribute = mesh.attributes.get(name)
            if attribute is None or not len(attribute.data):
                continue
            charts[name] = read(attribute.data, "color", 4)
        proj = projection(layer)
        if proj is None:
            continue
        flat, image = material_look(layer.material) if layer.kind == 'MATERIAL' else (None, layer.image)
        image_pixels = linear_pixels(image) if image is not None and image.size[0] else None
        tiled = image_pixels is not None and (is_tiled(layer) or layer.kind == 'MATERIAL')
        layers.append((charts[name][:, column % 2 * 2:column % 2 * 2 + 2], proj, flat,
                       image_pixels, np.array(tile_rows(layer), np.float32) if tiled else None,
                       crop_window(layer), layer.kind, layer.blend, layer.opacity))
    return layers


def paint_preview_steps(data, bases, layers, width, height):
    """Paint the preview in bounded chunks, yielding so Blender can redraw."""
    count = len(data["index"])
    color = np.zeros((count, 3), np.float32)
    bases = [(flat, None if image is None else linear_pixels(image), uv_name)
             for flat, image, uv_name in bases]
    slot_all = np.clip(data["material"], 0, max(0, len(bases) - 1))

    for start in range(0, count, _PREVIEW_WORK_PIXELS):
        end = min(count, start + _PREVIEW_WORK_PIXELS)
        slots = slot_all[start:end]
        for number, (flat, image, uv_name) in enumerate(bases):
            local = np.flatnonzero(slots == number)
            if not len(local):
                continue
            if image is None:
                color[start + local] = flat
            else:
                uv = data["uv"].get(uv_name)
                if uv is not None:
                    color[start + local] = sample(image, *(uv[start + local] % 1.0).T)[:, :3]
        yield

    for pair, proj, flat, image_pixels, rows, window, kind, mode, opacity in layers:
        vec = {k: np.array(proj[k][:2], np.float32) for k in ("Au", "Av", "Aw")}

        for start in range(0, count, _PREVIEW_WORK_PIXELS):
            end = min(count, start + _PREVIEW_WORK_PIXELS)
            weights = data["weights"][start:end]
            loops = data["loops"][start:end]
            xy = np.einsum('ij,ijk->ik', weights, pair[loops])
            sel = np.flatnonzero(np.abs(xy[:, 0]) < SENTINEL / 10)
            if len(sel):
                w = xy[sel] @ vec["Aw"] + proj["cw"]
                front = w > 0
                sel, w = sel[front], w[front]
                if len(sel):
                    u = (xy[sel] @ vec["Au"] + proj["cu"]) / w
                    v = (xy[sel] @ vec["Av"] + proj["cv"]) / w
                    inside = (np.abs(u - 0.5) <= 0.500001) & (np.abs(v - 0.5) <= 0.500001)
                    sel, u, v = sel[inside], u[inside], v[inside]
                    if len(sel):
                        if image_pixels is not None:
                            if rows is not None:
                                u, v = [(r[0] * u + r[1] * v + r[2]) % 1.0 for r in rows]
                            if window:
                                u, v = window[0] + u * window[2], window[1] + v * window[3]
                            rgba = sample(image_pixels, u, v)
                        else:
                            rgba = np.tile(np.array((*(flat or (0.8, 0.8, 0.8)), 1.0), np.float32), (len(sel), 1))
                        alpha = rgba[:, 3] if kind == 'IMAGE' else 1.0
                        indices = start + sel
                        color[indices] = blend(
                            mode, color[indices], rgba[:, :3],
                            np.broadcast_to(alpha * opacity, len(sel)).astype(np.float32))
            yield

    out = np.ones((width * height, 4), np.float32)
    if count:
        first = SRGB_TABLE[(np.clip(color[0], 0, 1) * (len(SRGB_TABLE) - 1) + 0.5).astype(np.int32)]
        out[:, :3] = first
    for start in range(0, count, _PREVIEW_WORK_PIXELS):
        end = min(count, start + _PREVIEW_WORK_PIXELS)
        encoded = SRGB_TABLE[(np.clip(color[start:end], 0, 1) * (len(SRGB_TABLE) - 1) + 0.5).astype(np.int32)]
        out[data["index"][start:end], :3] = encoded
        yield
    return out


def update_preview_steps(obj, size=None):
    """Build a new composite in memory and upload it only when complete."""
    width, height = preview_dimensions(size)
    if obj.type != 'MESH' or not any(drawable(layer) for layer in obj.tl_layers):
        return
    if obj.mode != 'OBJECT':
        return
    mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    active = obj.data.uv_layers.active
    if not active or active.name not in mesh.uv_layers or not obj.material_slots:
        return
    render_uv = next((layer.name for layer in mesh.uv_layers if layer.active_render), active.name)
    signature, data = yield from texel_data_steps(obj, mesh, active.name, width, height)
    if data is None:
        return
    bases = [base_of(slot.material, render_uv) for slot in obj.material_slots]
    state = (signature, width, height,
             tuple((c, i.name_full if i else None, u) for c, i, u in bases),
             tuple(layer_state(layer) for layer in obj.tl_layers if drawable(layer)))
    if _done.get(obj.name) == state:
        current = obj.tl_preview
        if current is not None:
            for mat in object_materials(obj):
                show_preview_node(mat, current)
        return

    layers = snapshot_layers(obj, mesh)
    pixels = yield from paint_preview_steps(data, bases, layers, width, height)
    current_layers = tuple(layer_state(layer) for layer in obj.tl_layers if drawable(layer))
    if current_layers != state[-1] or obj.mode != 'OBJECT':
        return False

    # One whole-buffer upload into the same image. Assigning slices of
    # image.pixels makes Blender copy the entire image once per slice, which
    # froze the UI for seconds at higher preview resolutions.
    image = preview_image(obj, width, height)
    image.pixels.foreach_set(pixels.ravel())
    image.update()
    try:
        image.gl_free()
    except (AttributeError, RuntimeError, ReferenceError):
        pass
    for mat in object_materials(obj):
        show_preview_node(mat, image)
        try:
            mat.node_tree.update_tag()
        except (AttributeError, RuntimeError, ReferenceError):
            pass
    _done[obj.name] = state
    queue_preview_redraw()


def preview_image(obj, width, height=None):
    if height is None:
        height = width
    width, height = int(width), int(height)
    image = obj.tl_preview
    if (image is None or tuple(image.size) != (width, height)
            or any(o != obj and o.tl_preview == image for o in bpy.data.objects)):
        old_image = image
        image = bpy.data.images.new(f"TL Preview {obj.name}", width, height, alpha=True)
        image["tl_surfaceflow_preview"] = True
        obj.tl_preview = image
        _done.pop(obj.name, None)
        if old_image and old_image.users == 0:
            try:
                old_image.gl_free()
                bpy.data.images.remove(old_image)
            except (ReferenceError, RuntimeError):
                pass
    return image


def show_preview_node(mat, image):
    """Solid view shows the active generated composite, not a source texture."""
    tree = mat.node_tree
    node = tree.nodes.get(PREVIEW_NODE)
    if node is None:
        node = tree.nodes.new('ShaderNodeTexImage')
        node.name = node.label = PREVIEW_NODE
        out = output_node(tree)
        if out:
            node.location = out.location.x, out.location.y + 320
    old_image = node.image
    if old_image != image:
        node.image = image
    if tree.nodes.active != node:
        mat["tl_prev_active"] = tree.nodes.active.name if tree.nodes.active else ""
        tree.nodes.active = node
    # Drop a placeholder or an old-size preview once nothing shows it.
    if (old_image is not None and old_image != image
            and (old_image.get("tl_surfaceflow_placeholder", False)
                 or old_image.get("tl_surfaceflow_preview", False))
            and old_image.users == 0):
        try:
            old_image.gl_free()
            bpy.data.images.remove(old_image)
        except (ReferenceError, RuntimeError):
            pass


def hold_preview_node(obj):
    """Keep a valid composite selected while a replacement is generated.

    Existing previews remain untouched. On a mesh's first layer, a one-pixel
    neutral image prevents Blender Solid/Texture mode from briefly displaying
    the layer's raw source image over the entire mesh.
    """
    if obj is None or obj.type != 'MESH':
        return
    materials = object_materials(obj)
    if not materials:
        return
    image = obj.tl_preview
    if image is None:
        image = bpy.data.images.new(f"SF Preview Hold {obj.name}", 1, 1, alpha=False)
        image.pixels[0:4] = (0.22, 0.22, 0.22, 1.0)
        image["tl_surfaceflow_placeholder"] = True
        obj.tl_preview = image
    for mat in materials:
        show_preview_node(mat, image)


def remove_preview_node(mat):
    tree = mat.node_tree
    node = tree.nodes.get(PREVIEW_NODE)
    if node is None:
        return
    tree.nodes.remove(node)
    previous = tree.nodes.get(mat.get("tl_prev_active", ""))
    if previous:
        tree.nodes.active = previous


def preview_dimensions(value=None, scene=None):
    """Convert the square preview selector to pixel dimensions.

    Legacy files that still contain the old 1920x1080 choice migrate to 1080x1080.
    """
    if value is None:
        scene = scene or bpy.context.scene
        value = scene.tl_settings.preview_resolution if scene else PREVIEW_DEFAULT
    if isinstance(value, str):
        if value.lower() == '1920x1080':
            return 1080, 1080
        if 'x' in value.lower():
            width, height = value.lower().split('x', 1)
            return max(16, int(width)), max(16, int(height))
        side = max(16, int(value))
        return side, side
    if isinstance(value, (tuple, list)) and len(value) >= 2:
        return max(16, int(value[0])), max(16, int(value[1]))
    side = max(16, int(value))
    return side, side


def update_preview(obj, size=None):
    """Repaint if anything changed. Returns False to try again later."""
    width, height = preview_dimensions(size)
    if obj.type != 'MESH' or not any(drawable(l) for l in obj.tl_layers):
        return True
    if obj.mode != 'OBJECT':
        return False
    mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    active = obj.data.uv_layers.active
    if not active or active.name not in mesh.uv_layers or not obj.material_slots:
        return True
    render_uv = next((l.name for l in mesh.uv_layers if l.active_render), active.name)
    image = preview_image(obj, width, height)
    signature, data = texel_data(obj, mesh, active.name, width, height)
    bases = [base_of(slot.material, render_uv) for slot in obj.material_slots]
    state = (signature, image.name_full, width, height,
             tuple((c, i.name_full if i else None, u) for c, i, u in bases),
             tuple(layer_state(l) for l in obj.tl_layers if drawable(l)))
    if _done.get(obj.name) != state:
        # Blender can retain a stale GPU copy of generated images for a frame.
        # Evict it before and after writing so the next viewport draw uploads the
        # complete new pixels instead of compositing the previous preview.
        try:
            image.gl_free()
        except (AttributeError, RuntimeError, ReferenceError):
            pass
        pixels = paint_preview(obj, mesh, data, bases, width, height)
        image.pixels.foreach_set(pixels.ravel())
        image.update()
        try:
            image.gl_free()
        except (AttributeError, RuntimeError, ReferenceError):
            pass
        _done[obj.name] = state
    materials = object_materials(obj)
    for mat in materials:
        show_preview_node(mat, image)
        # Pixel changes on an existing generated image do not always trigger a
        # material/viewport refresh on their own (notably in Blender 5.0).
        try:
            mat.node_tree.update_tag()
        except (AttributeError, RuntimeError, ReferenceError):
            pass
        try:
            mat.update_tag()
        except (AttributeError, RuntimeError, ReferenceError):
            pass
    try:
        image.update_tag()
    except (AttributeError, RuntimeError, ReferenceError):
        pass
    queue_preview_redraw()
    return True


def solid_view_open():
    """Is any 3D viewport in Solid mode, the only one that shows the preview?"""
    wm = bpy.context.window_manager
    return any(area.type == 'VIEW_3D' and area.spaces.active.shading.type == 'SOLID'
               for window in (wm.windows if wm else []) for area in window.screen.areas)


def preview_timer():
    """Advance one preview batch per tick and keep 3D views repainting."""
    if _processing or _drag is not None:
        return 0.05  # the image only changes after the handle is released
    # Outside Solid mode the work stays marked in _dirty, and this timer picks
    # it up as soon as a viewport switches to Solid.
    if _dirty and not solid_view_open():
        return 0.2
    if _dirty:
        if None in _dirty:
            _dirty.discard(None)
            _dirty.update(o.name for o in bpy.data.objects if len(o.tl_layers))
        name = next((candidate for candidate in _dirty
                     if (bpy.data.objects.get(candidate) is None
                         or bpy.data.objects[candidate].mode == 'OBJECT')), None)
        if name is not None:
            obj = bpy.data.objects.get(name)
            try:
                if obj is None:
                    _dirty.discard(name)
                    _preview_jobs.pop(name, None)
                else:
                    job = _preview_jobs.get(name)
                    if job is None:
                        scene = bpy.context.scene
                        preview_size = (scene.tl_settings.preview_resolution
                                        if scene else PREVIEW_DEFAULT)
                        job = update_preview_steps(obj, preview_size)
                        _preview_jobs[name] = job
                    started = time.monotonic()
                    next(job)
                    while time.monotonic() - started < 0.012:
                        next(job)
            except StopIteration as finished:
                _preview_jobs.pop(name, None)
                if finished.value is not False:
                    _dirty.discard(name)
            except Exception:
                traceback.print_exc()
                _preview_jobs.pop(name, None)
                _dirty.discard(name)
    return 0.02 if _dirty else 0.1


def invalidate_mesh_geometry(mesh):
    """Invalidate all cached surface/chart/outline data for a changed mesh."""
    if mesh is not None:
        for key in [key for key in _surfaces if key[0] == mesh.name_full]:
            _surfaces.pop(key, None)
    _charts.clear()
    _outline_cache.clear()


def refresh_mesh_geometry(mesh):
    """After a depsgraph update, drop cached data only if the mesh really changed.

    Writing the layers' chart attribute also reports a geometry update; without
    this check every released handle rebuilt the whole mesh's lookup data.
    """
    for key in [key for key in _surfaces if key[0] == mesh.name_full]:
        if _surfaces[key].signature != geometry_signature(mesh, key[1]):
            del _surfaces[key]
    _outline_cache.clear()


@persistent
def on_reload(*_):
    global _drag
    cancel_processing()
    _drag = None
    end_crop()
    _checked.clear()
    _outline_cache.clear()
    _surfaces.clear()
    _charts.clear()
    _signatures.clear()
    _changing.clear()
    _stuck.clear()
    reset_preview_cache()


@persistent
def on_undo(*_):
    global _drag
    cancel_processing()
    _drag = None
    end_crop()
    _checked.clear()
    _outline_cache.clear()
    for mesh in bpy.data.meshes:
        refresh_mesh_geometry(mesh)
    _done.clear()
    _preview_jobs.clear()
    _dirty.clear()
    _dirty.add(None)


@persistent
def on_depsgraph(scene, depsgraph):
    global _materials_touched
    for update in depsgraph.updates:
        if isinstance(update.id, (bpy.types.Material, bpy.types.NodeTree)):
            _materials_touched = True
        if not update.is_updated_geometry:
            continue
        updated = update.id
        mesh = updated if isinstance(updated, bpy.types.Mesh) else None
        obj = updated.original if isinstance(updated, bpy.types.Object) else None
        if obj is not None and obj.type == 'MESH':
            mesh = obj.data
        if mesh is not None:
            editing = [owner for owner in getattr(bpy.context, "objects_in_mode", ())
                       if owner.type == 'MESH' and owner.data == mesh]
            for owner in editing:
                if len(owner.tl_layers):
                    mark_preview_dirty(owner.name)
            if not editing:
                refresh_mesh_geometry(mesh)
                for name in list(_checked):
                    owner = bpy.data.objects.get(name)
                    if owner is None or owner.data == mesh:
                        _checked.discard(name)


@persistent
def pack_previews(*_):
    for obj in bpy.data.objects:
        if obj.tl_preview and obj.tl_preview.is_dirty:
            obj.tl_preview.pack()


def preview_handlers():
    h = bpy.app.handlers
    return ((h.load_post, on_reload), (h.undo_post, on_undo), (h.redo_post, on_undo),
            (h.depsgraph_update_post, on_depsgraph), (h.save_pre, pack_previews))


# ---------------------------------------------------------------------------
# Solid view can only show images: find one that stands for a material
# ---------------------------------------------------------------------------

def base_source(mat):
    """(the socket holding the material's colour, its image if that is all it is)."""
    principled, fallback = find_shader(mat.node_tree) if mat.node_tree else (None, None)
    socket = principled.inputs['Base Color'] if principled else fallback
    if socket is None or not socket.is_linked:
        return socket, None
    link = socket.links[0]
    node = link.from_node
    if node.type == 'TEX_IMAGE' and node.image and link.from_socket.name == 'Color':
        vector = node.inputs['Vector']
        if not vector.is_linked or vector.links[0].from_node.type in {'TEX_COORD', 'UVMAP'}:
            return socket, node.image
    return socket, None


def needs_swatch(mat):
    socket, image = base_source(mat)
    return socket is not None and socket.is_linked and image is None


def material_look(mat):
    """(colour, image) that stands in for a material in the Solid-mode preview."""
    socket, image = base_source(mat)
    if socket is not None and not socket.is_linked:
        return tuple(socket.default_value[:3]), None
    image = image or mat.get("tl_swatch")
    if image and image.size[0]:
        return None, image
    return tuple(mat.diffuse_color[:3]), None


# A swatch is a Cycles bake, which would freeze Blender. It runs in a second,
# windowless Blender instead. That one stays open for a while, because starting
# it takes far longer than baking the small image.

_swatch_jobs = {}  # material name_full -> wanted bake
_worker = None     # the second Blender
_sent = None       # (name_full, job) it is working on
WORKER_IDLE = 600.0  # seconds without work before it is closed

SWATCH_SCRIPT = """
import json
import os
import sys
import traceback
import bpy


def clear():
    data = bpy.data
    images = [i for i in data.images if i.type not in {"RENDER_RESULT", "COMPOSITING"}]
    data.batch_remove([*data.objects, *data.meshes, *data.materials, *data.node_groups,
                       *data.textures, *images])


def bake(source, name, result):
    with bpy.data.libraries.load(source) as (found, wanted):
        wanted.materials = [name]
    mat = wanted.materials[0]
    mesh = bpy.data.meshes.new("Swatch")
    corners = [(0, 0), (1, 0), (1, 1), (0, 1)]
    mesh.from_pydata([(x, y, 0) for x, y in corners], [], [(0, 1, 2, 3)])
    uv = mesh.uv_layers.new(name="UVMap")
    for i, corner in enumerate(corners):
        uv.uv[i].vector = corner
    mesh.materials.append(mat)
    obj = bpy.data.objects.new("Swatch", mesh)
    scene = bpy.context.scene
    scene.collection.objects.link(obj)
    image = bpy.data.images.new("Swatch", 256, 256, alpha=False)
    target = mat.node_tree.nodes.new("ShaderNodeTexImage")
    target.image = image
    mat.node_tree.nodes.active = target
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 1
    bpy.ops.object.bake(type="EMIT", uv_layer="UVMap", use_clear=True, margin=4,
                        target="IMAGE_TEXTURES", save_mode="INTERNAL")
    image.filepath_raw = result
    image.file_format = "PNG"
    image.save()


clear()
for line in sys.stdin:  # ends when the main Blender closes the pipe
    job = json.loads(line)
    error = ""
    try:
        bake(job["source"], job["name"], job["result"])
    except Exception:
        error = traceback.format_exc()
    clear()
    with open(job["result"] + ".tmp", "w") as file:
        file.write(error)
    os.replace(job["result"] + ".tmp", job["result"] + ".done")
"""


def write_swatch_source(mat, path):
    """Save a copy of the material that emits its colour. Returns the copy's name."""
    temp = mat.copy()
    try:
        tree = temp.node_tree
        remove_stack_nodes(tree)
        socket = base_source(temp)[0]
        emit = tree.nodes.new('ShaderNodeEmission')
        if socket.is_linked:
            tree.links.new(socket.links[0].from_socket, emit.inputs['Color'])
        else:  # a plain colour that only had layers painted over it
            emit.inputs['Color'].default_value = (*socket.default_value[:3], 1.0)
        tree.links.new(emit.outputs[0], output_node(tree).inputs['Surface'])
        bpy.data.libraries.write(path, {temp}, path_remap='ABSOLUTE', fake_user=True)
        return temp.name
    finally:
        bpy.data.materials.remove(temp)


def drop_swatch(job):
    shutil.rmtree(job["folder"], ignore_errors=True)


def start_worker():
    global _worker
    folder = tempfile.mkdtemp(prefix="stampify_worker_")
    script = os.path.join(folder, "worker.py")
    with open(script, "w", encoding="utf-8") as file:
        file.write(SWATCH_SCRIPT)
    log = open(os.path.join(folder, "log.txt"), "w")
    try:
        process = subprocess.Popen(
            [bpy.app.binary_path, "--background", "--factory-startup",
             "--python-exit-code", "1", "--python", script],
            stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, text=True)
    except OSError:
        log.close()
        shutil.rmtree(folder, ignore_errors=True)
        raise
    _worker = {"process": process, "log": log, "folder": folder, "used": time.monotonic()}


def stop_worker():
    global _worker, _sent
    worker, _worker = _worker, None
    if _sent:
        drop_swatch(_sent[1])
        _sent = None
    if worker:
        process = worker["process"]
        if process.poll() is None:
            process.kill()
            process.wait()
        try:
            process.stdin.close()
        except OSError:
            pass
        worker["log"].close()
        shutil.rmtree(worker["folder"], ignore_errors=True)


def cancel_swatches():
    stop_worker()
    while _swatch_jobs:
        drop_swatch(_swatch_jobs.popitem()[1])


def set_thumbnail(image, pixels, width, height):
    """Show these pixels as the image's icon straight away."""
    preview = image.preview_ensure()
    pixels = pixels.reshape(height, width, 4)
    for kind, size in (("image", 128), ("icon", 32)):
        xs, ys = (np.arange(size) * n // size for n in (width, height))
        setattr(preview, kind + "_size", (size, size))
        getattr(preview, kind + "_pixels_float").foreach_set(
            pixels[ys[:, None], xs].astype(np.float32).ravel())


def color_swatch(mat, color):
    """A plain-colour material only needs a filled square for its thumbnail."""
    state = repr(tuple(round(float(c), 5) for c in color))
    image = mat.get("tl_swatch")
    if image and mat.get("tl_swatch_state") == state:
        return
    if image is None:
        image = bpy.data.images.new(f"TL Swatch {mat.name}", 32, 32, alpha=False)
    width, height = image.size
    rgba = np.append(linear_to_srgb(np.array(color)), 1.0).astype(np.float32)
    pixels = np.tile(rgba, width * height)
    image.pixels.foreach_set(pixels)
    image.update()
    image.pack()
    set_thumbnail(image, pixels, width, height)
    mat["tl_swatch"] = image
    mat["tl_swatch_state"] = state


def material_icon(layout, mat):
    """Icon of a material's flat colour image, or 0 while there is none."""
    if not mat.node_tree:
        return 0
    image = base_source(mat)[1] or mat.get("tl_swatch")
    return layout.icon(image) if image and image.size[0] else 0


def source_icon(layout, source):
    if isinstance(source, bpy.types.Material):
        return material_icon(layout, source)
    return layout.icon(source) if source else 0


def make_swatch(mat, force=False):
    """Start making a material's small colour image, where it needs one."""
    socket, picture = base_source(mat) if mat.node_tree else (None, None)
    if socket is None or picture is not None:
        return  # an image material is shown with its own image
    if not socket.is_linked:
        color_swatch(mat, tuple(socket.default_value[:3]))
        return
    state = color_signature(mat)
    if not force and mat.get("tl_swatch") and mat.get("tl_swatch_state") == state:
        return
    key = mat.name_full
    job = _swatch_jobs.get(key)
    if job and not force and job["state"] == state:
        return  # already on its way
    folder = tempfile.mkdtemp(prefix="stampify_")
    source = os.path.join(folder, "material.blend")
    try:
        name = write_swatch_source(mat, source)
    except (OSError, RuntimeError) as exc:
        shutil.rmtree(folder, ignore_errors=True)
        print(f"Texture Layers: no preview image for {mat.name} ({exc})")
        return
    old = _swatch_jobs.pop(key, None)
    if old and not (_sent and _sent[1] is old):
        drop_swatch(old)  # never started, and now out of date
    _swatch_jobs[key] = {"folder": folder, "state": state, "source": source, "name": name,
                         "result": os.path.join(folder, "swatch.png")}
    if not bpy.app.timers.is_registered(swatch_timer):
        bpy.app.timers.register(swatch_timer, first_interval=0.05, persistent=True)


def use_swatch(mat, path):
    """Copy the baked file into the material's packed swatch image."""
    baked = bpy.data.images.load(path)
    try:
        width, height = baked.size
        pixels = np.empty(width * height * 4, np.float32)
        baked.pixels.foreach_get(pixels)
    finally:
        bpy.data.images.remove(baked)
    image = mat.get("tl_swatch")
    if image is None:
        image = bpy.data.images.new(f"TL Swatch {mat.name}", width, height, alpha=False)
    if tuple(image.size) != (width, height):
        image.scale(width, height)  # it was a plain-colour square before
    image.pixels.foreach_set(pixels)
    image.update()
    image.pack()
    set_thumbnail(image, pixels, width, height)
    mat["tl_swatch"] = image
    _pixels.pop(image.name_full, None)


def finish_swatch(key, job, error):
    """Use a finished bake, unless a newer one has been asked for since."""
    if _swatch_jobs.get(key) is not job:
        drop_swatch(job)
        return
    del _swatch_jobs[key]
    mat = next((m for m in bpy.data.materials if m.name_full == key), None)
    try:
        if mat is not None:
            if error or not os.path.isfile(job["result"]):
                print(error)
                print(f"Texture Layers: no preview image for {mat.name}")
            else:
                use_swatch(mat, job["result"])
                mat["tl_swatch_state"] = job["state"]  # saved: no bake on reopening
                _done.clear()
                _preview_jobs.clear()
                _dirty.add(None)
    except Exception:
        traceback.print_exc()
    finally:
        drop_swatch(job)
    redraw_views()


def swatch_timer():
    global _sent
    if _processing or _drag is not None:
        return 0.2
    if _sent:
        key, job = _sent
        done = job["result"] + ".done"
        if os.path.isfile(done):
            with open(done, errors="replace") as file:
                error = file.read()
            _sent = None
            _worker["used"] = time.monotonic()
            finish_swatch(key, job, error)
        elif _worker["process"].poll() is not None:
            with open(_worker["log"].name, errors="replace") as file:
                error = file.read()[-2000:] or "the background Blender stopped"
            _sent = None
            stop_worker()
            finish_swatch(key, job, error)
        else:
            return 0.1
    if _swatch_jobs:
        key, job = next(iter(_swatch_jobs.items()))
        try:
            if _worker and _worker["process"].poll() is not None:
                stop_worker()
            if _worker is None:
                start_worker()
            _worker["process"].stdin.write(
                json.dumps({k: job[k] for k in ("source", "name", "result")}) + "\n")
            _worker["process"].stdin.flush()
            _sent = key, job
        except OSError as exc:
            stop_worker()
            finish_swatch(key, job, str(exc))
        return 0.1
    if _worker and time.monotonic() - _worker["used"] < WORKER_IDLE:
        return 0.2
    stop_worker()
    return None


# ---------------------------------------------------------------------------
# Noticing edits to source materials
# ---------------------------------------------------------------------------

_signatures = {}   # material name -> state the layers were built from
_changing = {}     # material name -> newest state, waiting for the edit to settle
_materials_touched = True  # set by on_depsgraph()


def node_signature(tree, nodes=None, seen=()):
    """A value that changes when anything affecting the material's look changes."""
    ours = {STACK_NODE, PREVIEW_NODE, GEOMETRY_NODE}
    base = {p.identifier for p in bpy.types.ShaderNode.bl_rna.properties} - {'mute'}

    def plain(value):
        if isinstance(value, bpy.types.ID):
            return value.name_full
        if isinstance(value, bpy.types.ColorRamp):
            return [value.interpolation, value.color_mode,
                    [(e.position, tuple(e.color)) for e in value.elements]]
        if isinstance(value, bpy.types.CurveMapping):
            return [[tuple(p.location) for p in c.points] for c in value.curves]
        if isinstance(value, (bool, int, float, str)) or value is None:
            return value
        try:
            return tuple(value)
        except TypeError:
            return ""

    rows = []
    for node in tree.nodes if nodes is None else nodes:
        if node.name in ours:
            continue
        row = [node.name, node.bl_idname]
        row += [plain(getattr(node, p.identifier)) for p in node.bl_rna.properties
                if p.identifier not in base]
        row += [plain(s.default_value) for s in (*node.inputs, *node.outputs)
                if hasattr(s, "default_value") and (s.is_output or not s.is_linked)]
        inner = getattr(node, "node_tree", None)  # edits inside a node group count too
        if inner is not None and inner.name_full not in seen:
            row.append(node_signature(inner, seen=(*seen, inner.name_full)))
        rows.append(repr(row))
    included = None if nodes is None else {node.name for node in nodes}
    links = [(l.from_node.name, l.from_socket.identifier, l.to_node.name, l.to_socket.identifier)
             for l in tree.links if l.from_node.name not in ours and l.to_node.name not in ours
             and (included is None or {l.from_node.name, l.to_node.name} <= included)]
    text = repr((sorted(rows), sorted(links)))
    return hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()


def color_signature(mat):
    """Signature of only what feeds the material's colour, which is all a swatch shows."""
    socket = base_source(mat)[0]
    queue, found = [link.from_node for link in socket.links], {}
    while queue:
        node = queue.pop()
        if node.name not in found:
            found[node.name] = node
            queue += [link.from_node for s in node.inputs for link in s.links]
    return node_signature(mat.node_tree, list(found.values()))


def used_materials():
    found = {item.material for s in bpy.data.scenes for item in s.tl_settings.materials}
    found.update(l.material for o in bpy.data.objects for l in o.tl_layers if l.kind == 'MATERIAL')
    found.discard(None)
    return found


def watch_materials():
    """Rebuild the layers of any source material that has been edited."""
    global _materials_touched
    if _processing:
        return
    used = [mat for mat in used_materials() if mat.node_tree]
    names = {mat.name_full for mat in used}
    for name in [name for name in _changing if name not in names]:
        del _changing[name]
    if not (_materials_touched or _changing or not names <= _signatures.keys()):
        return
    _materials_touched = False
    changed = []
    for mat in used:
        name, state = mat.name_full, node_signature(mat.node_tree)
        if name not in _signatures or state == _signatures[name]:
            _signatures[name] = state
            _changing.pop(name, None)
        elif _changing.get(name) == state:  # unchanged since the last look
            _signatures[name] = state
            del _changing[name]
            changed.append(mat)
        else:
            _changing[name] = state
    if not changed:
        return
    tasks = []
    changed_set = set(changed)
    for mat in changed:
        if base_source(mat)[1] is None:
            tasks.append((f"Updating material thumbnail: {mat.name}",
                          lambda mat=mat: _refresh_material(mat)))
    for obj in bpy.data.objects:
        if any(l.kind == 'MATERIAL' and l.material in changed_set for l in obj.tl_layers):
            tasks.append((f"Updating material layers: {obj.name}",
                          lambda obj=obj: sync(obj)))
    if tasks:
        queue_processing(tasks)
    else:
        redraw_views()


class TEXLAYERS_OT_swatch(Operator):
    """Update the Solid view image of a material"""
    bl_idname = "texlayers.swatch"
    bl_label = "Update Material Preview"
    bl_options = {'INTERNAL'}

    material: StringProperty()

    def execute(self, context):
        mat = bpy.data.materials.get(self.material)
        if mat is None or context.mode != 'OBJECT':
            return {'CANCELLED'}
        make_swatch(mat, force=True)
        _done.clear()
        _preview_jobs.clear()
        _dirty.clear()
        _dirty.add(None)
        return {'FINISHED'}


def _reload_image_file(image):
    if image is None or image.source != 'FILE' or not image.filepath or image.library:
        return "skipped"
    path = bpy.path.abspath(image.filepath)
    if not os.path.isfile(path):
        return "missing"
    was_packed = bool(image.packed_file)
    if was_packed:
        image.unpack(method='REMOVE')
    image.reload()
    if was_packed:
        image.pack()
    try:
        image.preview_ensure()
    except (AttributeError, RuntimeError):
        pass
    return "reloaded"


def _refresh_material(material, force=False):
    if material is None:
        return
    make_swatch(material, force=force)


class TEXLAYERS_OT_refresh(Operator):
    """Refresh all source images, materials, layer stacks, and Solid previews."""
    bl_idname = "texlayers.refresh"
    bl_label = "Refresh Everything"
    bl_options = {'INTERNAL'}

    def execute(self, context):
        if _processing:
            return {'CANCELLED'}
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        s = context.scene.tl_settings

        # Remove dead library references before collecting the work queue.
        for items, name in ((s.library, "image"), (s.materials, "material")):
            for i in reversed(range(len(items))):
                if getattr(items[i], name) is None:
                    items.remove(i)

        materials = list(used_materials())
        images = {item.image for item in s.library if item.image}
        images.update(l.image for o in bpy.data.objects for l in o.tl_layers
                      if l.kind == 'IMAGE' and l.image)
        images.update(n.image for mat in materials if mat and mat.node_tree
                      for n in mat.node_tree.nodes if n.type == 'TEX_IMAGE' and n.image)
        images.discard(None)
        objects = [obj for obj in bpy.data.objects
                   if obj.type == 'MESH' and len(obj.tl_layers)]

        stats = {'reloaded': 0, 'missing': 0}
        tasks = []

        def clear_caches():
            _surfaces.clear()
            _charts.clear()
            _outline_cache.clear()
            _signatures.clear()
            _changing.clear()
            reset_preview_cache()

        tasks.append(("Clearing caches", clear_caches))

        for image in sorted(images, key=lambda item: item.name_full):
            def reload_one(image=image):
                result = _reload_image_file(image)
                if result == 'reloaded':
                    stats['reloaded'] += 1
                elif result == 'missing':
                    stats['missing'] += 1
            tasks.append((f"Reloading texture: {image.name}", reload_one))

        for material in sorted(materials, key=lambda item: item.name_full):
            tasks.append((f"Refreshing material: {material.name}",
                          lambda material=material: _refresh_material(material, force=True)))

        for obj in objects:
            tasks.append((f"Updating layers: {obj.name}", lambda obj=obj: sync(obj)))

        for scene in bpy.data.scenes:
            for item in scene.tl_settings.library:
                if item.image:
                    tasks.append((f"Updating thumbnail: {item.image.name}",
                                  lambda image=item.image: image.preview_ensure()))

        def finish_refresh():
            reset_preview_cache()
            redraw_views()
            missing_note = f", {stats['missing']} missing file(s) kept from the .blend" if stats['missing'] else ""
            print(f"Texture Layers: refreshed {stats['reloaded']} image(s) and {len(materials)} material(s){missing_note}")
        tasks.append(("Finishing refresh", finish_refresh))

        if not queue_processing(tasks):
            self.report({'WARNING'}, "Another Texture Layers operation is already running")
            return {'CANCELLED'}
        self.report({'INFO'}, f"Refreshing {len(images)} image(s), {len(materials)} material(s), and {len(objects)} object(s)")
        return {'FINISHED'}

class TEXLAYERS_OT_edit_nodes(Operator):
    """Open this material in a Shader Editor"""
    bl_idname = "texlayers.edit_nodes"
    bl_label = "Open in Shader Editor"
    bl_options = {'INTERNAL'}

    material: StringProperty()

    def execute(self, context):
        mat = bpy.data.materials.get(self.material)
        if mat is None:
            return {'CANCELLED'}
        wm = context.window_manager
        area = next((a for w in wm.windows for a in w.screen.areas
                     if a.type == 'NODE_EDITOR' and a.ui_type == 'ShaderNodeTree'), None)
        if area is None:
            bpy.ops.wm.window_new()
            area = wm.windows[-1].screen.areas[0]
            area.ui_type = 'ShaderNodeTree'
        space = area.spaces.active
        space.pin = True
        space.node_tree = mat.node_tree
        area.tag_redraw()
        return {'FINISHED'}


# ---------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------

def redraw_views(self=None, context=None):
    """Request an explicit redraw of all 3D views and their visible regions."""
    wm = bpy.context.window_manager
    for window in (wm.windows if wm else []):
        screen = getattr(window, "screen", None)
        if screen is None:
            continue
        for area in screen.areas:
            if area.type != 'VIEW_3D':
                continue
            try:
                area.tag_redraw()
            except (AttributeError, RuntimeError, ReferenceError):
                pass
            # Tag the window region as well: generated-image GPU textures are
            # refreshed on the actual 3D region draw, not just sidebar updates.
            for region in area.regions:
                if region.type == 'WINDOW':
                    try:
                        region.tag_redraw()
                    except (AttributeError, RuntimeError, ReferenceError):
                        pass


def _deferred_preview_redraw():
    redraw_views()
    return None


def queue_preview_redraw():
    """Redraw now and once more after Blender has uploaded the new image."""
    redraw_views()
    try:
        if not bpy.app.timers.is_registered(_deferred_preview_redraw):
            bpy.app.timers.register(_deferred_preview_redraw, first_interval=0.05)
    except (AttributeError, RuntimeError, ValueError):
        # Registration can fail during shutdown; the immediate redraw remains.
        pass


_pending_layer_sync = {}  # object name -> (due time, rebuild flag)
_LAYER_SYNC_DELAY = 0.22
_LAYER_SYNC_INTERVAL = 0.06


def queue_layer_sync(obj, rebuild=False):
    """Coalesce rapid panel edits and apply them after the user pauses typing."""
    if _processing or obj is None or getattr(obj, "type", None) != 'MESH':
        return
    name = obj.name_full
    previous = _pending_layer_sync.get(name)
    needs_rebuild = bool(rebuild or (previous and previous[1]))
    _pending_layer_sync[name] = (time.monotonic() + _LAYER_SYNC_DELAY, needs_rebuild)
    if not bpy.app.timers.is_registered(layer_sync_timer):
        bpy.app.timers.register(layer_sync_timer, first_interval=_LAYER_SYNC_DELAY)
    redraw_views()


def layer_sync_timer():
    """Apply at most one coalesced layer update per tick."""
    if not _pending_layer_sync:
        return None
    if _processing:
        return _LAYER_SYNC_INTERVAL

    now = time.monotonic()
    ready = [(due, name, rebuild) for name, (due, rebuild) in _pending_layer_sync.items()
             if due <= now]
    if not ready:
        return max(0.02, min(due for due, _ in _pending_layer_sync.values()) - now)

    _due, name, rebuild = min(ready)
    _pending_layer_sync.pop(name, None)
    obj = bpy.data.objects.get(name)
    if obj is not None and obj.type == 'MESH':
        try:
            sync(obj, rebuild=rebuild)
        except Exception:
            traceback.print_exc()
    redraw_views()
    return _LAYER_SYNC_INTERVAL if _pending_layer_sync else None


def on_structure(self, context):
    if not _processing:
        queue_layer_sync(self.id_data, rebuild=True)


def on_values(self, context):
    if not _processing:
        queue_layer_sync(self.id_data, rebuild=False)


def on_mapping(self, context):
    self.welds = "auto"
    self.chart_radius = 0.0
    on_values(self, context)


def quad_angle(quad):
    """Heading of the layer's own +X side on its chart, in radians."""
    q = np.asarray(quad, np.float64).reshape(4, 2)
    x = (q[1] - q[0]) + (q[2] - q[3])
    return math.atan2(float(x[1]), float(x[0]))


def turn_base(obj, original):
    """(chart, shape) on the plain unfolding, wide enough to rotate the layer on."""
    shown = chart_of(obj, original)
    plain = original.copy()
    plain.welds = ()
    center = plain.quad.mean(0)
    radius = (np.linalg.norm(center)
              + np.linalg.norm(plain.quad - center, axis=1).max()) * 1.2 + 1e-4
    plain.chart_radius = max(plain.chart_radius, float(radius))
    chart = chart_of(obj, plain)
    plain.quad = np.array([carry(shown, chart, q) for q in plain.quad])
    plain.welds = None
    return chart, plain


def turned(obj, base, angle):
    """The layer of a `turn_base` rotated about its centre, ready to draw."""
    chart, plain = base
    shape = plain.copy()
    shape.quad = transformed(plain.quad, angle)
    return close_corners(obj, chart, shape)


def get_layer_turn(layer):
    return quad_angle(layer.quad) if layer.wrapped else 0.0


def set_layer_turn(layer, value):
    obj = layer.id_data
    if _processing or _crop is not None or _drag is not None or not layer.wrapped:
        return
    delta = math.remainder(value - get_layer_turn(layer), math.tau)
    if abs(delta) < 1e-7:
        return
    base = turn_base(obj, stored_shape(layer))
    apply_shape(bpy.context, obj, layer, turned(obj, base, delta))


class TEXLAYERS_PG_group(PropertyGroup):
    uid: StringProperty()
    visible: BoolProperty(name="Visible", default=True, update=on_structure)
    expanded: BoolProperty(name="Expanded", default=True)


class TEXLAYERS_PG_layer(PropertyGroup):
    uid: StringProperty()
    group: StringProperty(options={'HIDDEN'})     # uid of its group, "" for none
    picked: BoolProperty(options={'HIDDEN'})      # part of a Shift-click selection
    kind: EnumProperty(items=[('IMAGE', "Texture", ""), ('MATERIAL', "Material", "")],
                       update=on_structure)
    image: PointerProperty(name="Image", type=bpy.types.Image, update=on_structure)
    material: PointerProperty(name="Material", type=bpy.types.Material, update=on_structure)
    tile: BoolProperty(name="Tile", update=on_structure,
                       description="Repeat the texture inside the layer")
    tile_x: FloatProperty(name="Tile Size X", default=25.0, min=1.0, soft_max=200.0,
                          subtype='PERCENTAGE', update=on_values)
    tile_y: FloatProperty(name="Tile Size Y", default=25.0, min=1.0, soft_max=200.0,
                          subtype='PERCENTAGE', update=on_values)
    offset_x: FloatProperty(name="Offset X", soft_min=-1.0, soft_max=1.0, update=on_values)
    offset_y: FloatProperty(name="Offset Y", soft_min=-1.0, soft_max=1.0, update=on_values)
    rotation: FloatProperty(name="Tile Rotation", subtype='ANGLE', update=on_values)
    turn: FloatProperty(name="Rotation", subtype='ANGLE', get=get_layer_turn,
                        set=set_layer_turn, description="Rotation of the whole layer")
    visible: BoolProperty(name="Visible", default=True, update=on_structure)
    blend: EnumProperty(name="Blend", update=on_structure, items=[
        (i, i.title(), "") for i in
        ('MIX', 'MULTIPLY', 'OVERLAY', 'SCREEN', 'ADD', 'DARKEN', 'LIGHTEN', 'COLOR')])
    opacity: FloatProperty(name="Opacity", default=1.0, min=0.0, max=1.0,
                           subtype='FACTOR', update=on_values)
    anchor: FloatVectorProperty(size=3)
    anchor_normal: FloatVectorProperty(size=3, default=(0, 0, 1))
    anchor_right: FloatVectorProperty(size=3, default=(1, 0, 0))
    # Persistent barycentric binding: keeps the layer attached to its original
    # mesh triangle even when Blender restarts and in-memory caches are empty.
    anchor_face_index: IntProperty(default=-1, options={'HIDDEN'})
    anchor_vertices: IntVectorProperty(size=3, default=(-1, -1, -1), options={'HIDDEN'})
    anchor_weights: FloatVectorProperty(size=3, default=(1.0, 0.0, 0.0), options={'HIDDEN'})
    chart_radius: FloatProperty(default=0.0, min=0.0, options={'HIDDEN'})
    space: FloatVectorProperty(size=3, default=(1, 1, 1))
    quad: FloatVectorProperty(size=8)
    wrapped: BoolProperty()
    mapping: EnumProperty(name="Mapping", default='AUTO', update=on_mapping, items=[
        ('AUTO', "Auto", "Project over holes and steps, otherwise wrap around corners"),
        ('WRAP', "Wrap", "Follow the surface around its edges and corners"),
        ('PROJECT', "Project", "Lay the image straight over holes, steps and raised parts")])
    welds: StringProperty(default="auto", options={'HIDDEN'})
    corners: FloatVectorProperty(size=12)   # layers saved by versions 1 and 2
    flip_x: BoolProperty(name="Flip X", update=on_values)
    flip_y: BoolProperty(name="Flip Y", update=on_values)
    crop: FloatVectorProperty(size=4, default=FULL_CROP, options={'HIDDEN'})
    bake_id: IntProperty()


class TEXLAYERS_PG_folder(PropertyGroup):
    uid: StringProperty()
    parent: StringProperty()      # uid of the folder it is in, "" for the top level
    expanded: BoolProperty(name="Expanded", default=True)


class TEXLAYERS_PG_item(PropertyGroup):
    image: PointerProperty(type=bpy.types.Image)
    folder: StringProperty(options={'HIDDEN'})
    picked: BoolProperty(options={'HIDDEN'})      # part of a Shift-click selection


class TEXLAYERS_PG_material(PropertyGroup):
    material: PointerProperty(type=bpy.types.Material)
    folder: StringProperty(options={'HIDDEN'})
    picked: BoolProperty(options={'HIDDEN'})


def on_preview_resolution_changed(self, context):
    """Invalidate generated Solid/Texture previews when their resolution changes."""
    _done.clear()
    _preview_jobs.clear()
    for obj in bpy.data.objects:
        if obj.type == 'MESH' and obj.tl_preview:
            try:
                obj.tl_preview.gl_free()
            except (AttributeError, RuntimeError, ReferenceError):
                pass
    _dirty.clear()
    _dirty.update(obj.name for obj in bpy.data.objects
                  if obj.type == 'MESH' and len(obj.tl_layers))
    redraw_views()


class TEXLAYERS_PG_settings(PropertyGroup):
    library: CollectionProperty(type=TEXLAYERS_PG_item)
    library_index: IntProperty(min=-1)
    texture_folders: CollectionProperty(type=TEXLAYERS_PG_folder)
    folder_selected: StringProperty()
    scroll: IntProperty(min=0)
    thumb_size: FloatProperty(
        name="Thumbnail Size", default=100.0, min=50.0, max=250.0, subtype='PERCENTAGE',
        description="Size of the textures shown in this list")
    materials: CollectionProperty(type=TEXLAYERS_PG_material)
    material_index: IntProperty(min=-1)
    material_folders: CollectionProperty(type=TEXLAYERS_PG_folder)
    material_folder_selected: StringProperty()
    material_scroll: IntProperty(min=0)
    material_thumb_size: FloatProperty(
        name="Thumbnail Size", default=100.0, min=50.0, max=250.0, subtype='PERCENTAGE',
        description="Size of the materials shown in this list")
    material_search: StringProperty(name="Search", options={'TEXTEDIT_UPDATE'},
                                    description="Show materials whose name contains this")
    search: StringProperty(name="Search", options={'TEXTEDIT_UPDATE'},
                           description="Show textures whose name contains this")
    size: FloatProperty(name="Size", default=35.0, min=1.0, soft_max=100.0, max=500.0,
                        subtype='PERCENTAGE',
                        description="Size of a new layer, relative to the object's largest side")
    snap_surface: BoolProperty(
        name="Snap Handles to Surface", default=True,
        description="Constrain dragged handles to the mesh surface; when disabled, handles move in the current face plane")
    snap_verts: BoolProperty(
        name="Snap to Vertices", default=True,
        description="When surface snapping is enabled, dragged handles also snap to nearby visible mesh vertices")
    snap_edges: BoolProperty(
        name="Snap to Edges", default=True,
        description="When surface snapping is enabled, the corner dots and the layer's centre also snap to nearby visible mesh edges")
    preview_resolution: EnumProperty(
        name="Preview Resolution", default='1080',
        items=[
            ('512', "512 x 512", "Fast, low-memory preview"),
            ('1024', "1024 x 1024", "Square preview"),
            ('1080', "1080 x 1080", "Full HD square preview"),
            ('2048', "2048 x 2048", "High-resolution square preview"),
            ('4096', "4096 x 4096", "Very high-resolution square preview"),
        ],
        description="Resolution of the generated image used by Solid View with Color set to Texture",
        update=on_preview_resolution_changed)
    resolution: EnumProperty(name="Resolution", default='2048', items=[
        (str(s), f"{s} x {s}", "") for s in (512, 1024, 2048, 4096, 8192)]
        + [('CUSTOM', "Custom", "Set the width and height yourself")])
    width: IntProperty(name="Width", default=2048, min=16, max=16384, subtype='PIXEL')
    height: IntProperty(name="Height", default=2048, min=16, max=16384, subtype='PIXEL')


def active_layer(obj):
    if obj and obj.type == 'MESH' and 0 <= obj.tl_active < len(obj.tl_layers):
        return obj.tl_layers[obj.tl_active]
    return None


def selected_group(obj):
    if obj is None or obj.type != 'MESH' or not obj.tl_active_group:
        return None
    return next((g for g in obj.tl_groups if g.uid == obj.tl_active_group), None)


def chosen_layers(obj):
    """uids of the highlighted layers: the Shift-clicked ones, else the active one."""
    layer = active_layer(obj)
    if layer is None:
        return []
    if layer.picked:
        return [other.uid for other in obj.tl_layers if other.picked]
    return [layer.uid]


def on_active_layer(obj, context):
    layer = active_layer(obj)
    if layer is None or not layer.picked:  # selected some other way: drop the old picks
        for other in obj.tl_layers:
            if other.picked:
                other.picked = False
    if layer is not None:
        obj.tl_active_group = ""
        group = group_of(layer)
        if group:
            group.expanded = True  # never leave the selected layer out of sight
    redraw_views()


def tidy_groups(obj, joining=()):
    """Keep each group's layers next to each other and remove empty groups.

    `joining` layers come to where their group already is, not the other way round.
    """
    active = active_layer(obj)
    active = active.uid if active else None
    layers = [(layer.uid, layer.group) for layer in obj.tl_layers]
    order, done = [], set()
    for uid, group in layers:
        if uid in done:
            continue
        if not group:
            members = [uid]
        elif uid in joining and any(g == group and u not in joining for u, g in layers):
            continue  # placed when the loop reaches the group itself
        else:
            members = [u for u, g in layers if g == group]
        order += members
        done.update(members)
    for target, uid in enumerate(order):
        current = next(i for i, layer in enumerate(obj.tl_layers) if layer.uid == uid)
        if current != target:
            obj.tl_layers.move(current, target)
    used = {layer.group for layer in obj.tl_layers}
    for i in reversed(range(len(obj.tl_groups))):
        if obj.tl_groups[i].uid not in used:
            obj.tl_groups.remove(i)
    if obj.tl_active_group and selected_group(obj) is None:
        obj.tl_active_group = ""
    if active:
        obj.tl_active = next(i for i, layer in enumerate(obj.tl_layers) if layer.uid == active)


def layer_by_uid(obj, uid):
    return next((l for l in obj.tl_layers if l.uid == uid), None)


def library_of(settings, kind):
    """(entries, index property, search property) of one list."""
    if kind == 'MATERIAL':
        return settings.materials, "material_index", "material_search"
    return settings.library, "library_index", "search"


def selected_source(scene, kind):
    s = scene.tl_settings
    items, index_name, _ = library_of(s, kind)
    index = getattr(s, index_name)
    if not 0 <= index < len(items):
        return None
    return items[index].material if kind == 'MATERIAL' else items[index].image


# ---------------------------------------------------------------------------
# The texture and material lists: a small file system
# ---------------------------------------------------------------------------

def folders_of(settings, kind):
    """(folders, selected-folder property, scroll property) of one list."""
    if kind == 'MATERIAL':
        return settings.material_folders, "material_folder_selected", "material_scroll"
    return settings.texture_folders, "folder_selected", "scroll"


def entry_name(kind, item):
    return item.material.name if kind == 'MATERIAL' and item.material else item.name


def selected_folder(settings, kind):
    folders, selected_name, _ = folders_of(settings, kind)
    uid = getattr(settings, selected_name)
    return next((f for f in folders if f.uid == uid), None) if uid else None


def chosen_entries(settings, kind):
    """Indices of the highlighted files: the Shift-clicked ones, else the active one."""
    items, index_name, _ = library_of(settings, kind)
    index = getattr(settings, index_name)
    if not 0 <= index < len(items):
        return []
    if items[index].picked:
        return [i for i, item in enumerate(items) if item.picked]
    return [index]


def clear_list_selection(settings, kind):
    """Deselect files and folders. True if anything was selected."""
    _, index_name, _ = library_of(settings, kind)
    _, selected_name, _ = folders_of(settings, kind)
    changed = False
    if getattr(settings, index_name) >= 0:
        setattr(settings, index_name, -1)
        changed = True
    if getattr(settings, selected_name):
        setattr(settings, selected_name, "")
        changed = True
    return changed


def natural_key(name):
    """Sort "tile2" before "tile10", ignoring case."""
    return [int(part) if i % 2 else part
            for i, part in enumerate(re.split(r"(\d+)", name.lower()))]


def tree_rows(entries, folders, query="", columns=1):
    """The list as shown, top to bottom: folders first, then files, by name.

    entries are (name, folder uid), folders are (uid, parent uid, name, expanded).
    Gives ('folder', uid, depth, open) and ('files', [entry indices], depth) rows.
    """
    query = query.lower()
    known = {folder[0] for folder in folders}
    inside, files = {}, {}
    for uid, parent, name, expanded in folders:
        inside.setdefault(parent if parent in known else "", []).append((uid, name, expanded))
    for index, (name, folder) in enumerate(entries):
        files.setdefault(folder if folder in known else "", []).append((name, index))

    def walk(parent, depth, matched):
        rows = []
        for uid, name, expanded in sorted(inside.get(parent, ()), key=lambda f: natural_key(f[1])):
            hit = matched or bool(query and query in name.lower())
            opened = expanded or bool(query)  # a search looks inside closed folders
            content = walk(uid, depth + 1, hit) if opened else []
            if query and not hit and not content:
                continue
            rows.append(('folder', uid, depth, opened))
            rows += content
        shown = [index for name, index in
                 sorted(files.get(parent, ()), key=lambda f: natural_key(f[0]))
                 if matched or query in name.lower()]
        for first in range(0, len(shown), columns):
            rows.append(('files', shown[first:first + columns], depth))
        return rows

    return walk("", 0, False)


def scroll_window(heights, scroll, limit):
    """(first row shown, one past the last, furthest the list can scroll)."""
    furthest, total = len(heights), 0
    while furthest and total + heights[furthest - 1] <= limit:
        furthest -= 1
        total += heights[furthest]
    furthest = max(0, min(furthest, len(heights) - 1))
    first = max(0, min(scroll, furthest))
    end, used = first, 0
    while end < len(heights) and (end == first or used + heights[end] <= limit):
        used += heights[end]
        end += 1
    return first, end, furthest


def thumbnail_scale(settings, kind):
    """Height of a file row in UI units."""
    size = settings.material_thumb_size if kind == 'MATERIAL' else settings.thumb_size
    return 0.5 + size / 100.0


def list_layout(settings, kind):
    """(rows, height of each row) of one list as it stands."""
    items, _, search_name = library_of(settings, kind)
    folders = folders_of(settings, kind)[0]
    rows = tree_rows([(entry_name(kind, item), item.folder) for item in items],
                     [(f.uid, f.parent, f.name, f.expanded) for f in folders],
                     getattr(settings, search_name))
    scale = thumbnail_scale(settings, kind)
    return rows, [1 if row[0] == 'folder' else scale for row in rows]


def scroll_list(settings, kind, step):
    """Scroll one list. False when all of it already fits."""
    scroll_name = folders_of(settings, kind)[2]
    _, heights = list_layout(settings, kind)
    first, _, furthest = scroll_window(heights, getattr(settings, scroll_name), LIBRARY_HEIGHT)
    if not furthest:
        return False
    setattr(settings, scroll_name, max(0, min(first + step, furthest)))
    return True


def open_folder(folders, uid):
    """Expand a folder and everything it is inside."""
    by_uid = {f.uid: f for f in folders}
    seen = set()
    while uid in by_uid and uid not in seen:
        seen.add(uid)
        by_uid[uid].expanded = True
        uid = by_uid[uid].parent


def reveal(settings, kind, index=None, folder=None):
    """Open folders and scroll so that a file or folder is on screen."""
    items = library_of(settings, kind)[0]
    folders, _, scroll_name = folders_of(settings, kind)
    if folder is None:
        open_folder(folders, items[index].folder)
    else:
        found = next((f for f in folders if f.uid == folder), None)
        if found:
            open_folder(folders, found.parent)
    rows, heights = list_layout(settings, kind)
    place = next((i for i, row in enumerate(rows)
                  if (row[0] == 'folder' and row[1] == folder)
                  or (row[0] == 'files' and index in row[1])), None)
    if place is None:
        return
    first, end, _ = scroll_window(heights, getattr(settings, scroll_name), LIBRARY_HEIGHT)
    if not first <= place < end:
        setattr(settings, scroll_name, place)


def folder_and_below(folders, uid):
    """uids of a folder and every folder inside it."""
    found = {uid}
    while True:
        more = {f.uid for f in folders if f.parent in found} - found
        if not more:
            return found
        found |= more


def folder_path(folders, folder):
    by_uid = {f.uid: f for f in folders}
    names, seen = [], set()
    while folder is not None and folder.uid not in seen:
        seen.add(folder.uid)
        names.append(folder.name)
        folder = by_uid.get(folder.parent)
    return " / ".join(reversed(names))


def add_folder(folders, parent, name, reuse=False):
    """uid of a new folder, or with `reuse` of the one already there by that name."""
    siblings = {f.name: f.uid for f in folders if f.parent == parent}
    if reuse and name in siblings:
        return siblings[name]
    label, number = name, 2
    while label in siblings:
        label = f"{name} {number}"
        number += 1
    folder = folders.add()
    folder.uid = "F" + uuid.uuid4().hex[:8]
    folder.parent = parent
    folder.name = label
    return folder.uid


def scan_folder(path, limit=MAX_FOLDER_IMAGES):
    """[(folder names from the chosen one down, file)] for every image, or None if too many."""
    top = os.path.basename(os.path.normpath(path)) or path
    found = []
    for current, folders, files in os.walk(path):
        folders[:] = sorted((f for f in folders if not f.startswith(".")), key=natural_key)
        below = os.path.relpath(current, path)
        names = [top] + ([] if below == os.curdir else below.split(os.sep))
        for name in sorted(files, key=natural_key):
            if not name.startswith(".") and name.lower().endswith(IMAGE_EXTENSIONS):
                found.append((names, os.path.join(current, name)))
                if len(found) > limit:
                    return None
    return found


# ---------------------------------------------------------------------------
# Creating and transforming layers
# ---------------------------------------------------------------------------

def add_layer(context, obj, source, point, normal, view_up, view_right):
    """Create a layer centred on a world-space surface point, upright in the current view."""
    settings = context.scene.tl_settings
    try:
        uv_name = bake_uv_map(context, obj)
        obj.data.uv_layers.active = obj.data.uv_layers[uv_name]
    except RuntimeError as exc:
        print(f"Texture Layers: no preview UV map ({exc})")
    follow_geometry(obj)
    mw = obj.matrix_world
    inv = mw.inverted_safe()
    space = Vector([abs(v) or 1.0 for v in mw.to_scale()])
    hit = surface_of(obj, space).nearest(times(inv @ point, space))
    if hit is None:
        return None
    anchor, n = hit[0], hit[1]

    up = times(inv.to_3x3() @ view_up, space)
    right = times(inv.to_3x3() @ view_right, space)
    right -= n * right.dot(n)
    if right.length < 1e-3:
        right = up.cross(n)
    right.normalize()

    size = (max(obj.dimensions) or 1.0) * settings.size / 100.0
    is_material = isinstance(source, bpy.types.Material)
    iw, ih = (1, 1) if is_material else (max(1, v) for v in source.size)
    width, height = (size, size * ih / iw) if iw >= ih else (size * iw / ih, size)
    quad = [((su - 0.5) * width, (sv - 0.5) * height) for su, sv in CORNER_UVS]

    with suspended():
        layer = obj.tl_layers.add()
        layer.uid = "L" + uuid.uuid4().hex[:8]
        if is_material:
            layer.name = source.name
            layer.kind = 'MATERIAL'
            layer.material = source
        else:
            layer.name = next((i.name for i in settings.library if i.image == source), source.name)
            layer.image = source
        # Seen from behind (flipped normals, negative scale) the image would be upside down.
        layer.flip_y = n.cross(right).dot(up) < 0
        write_shape(layer, Shape(over(anchor, space), n, right, quad, space,
                                 anchor_face_index=hit[2]))
        bind_layer_anchor(obj, layer, preferred_face=hit[2])
        obj.tl_layers.move(len(obj.tl_layers) - 1, 0)
        obj.tl_active = 0
    # Preserve the current composite immediately; do not expose the newly
    # selected source Image Texture node while the new composite is pending.
    hold_preview_node(obj)
    # Schedule one stack rebuild after the placement event. Rapid Shift-clicks
    # are coalesced into a single update instead of rebuilding the stack for
    # every click, and Blender gets a redraw before the work begins.
    queue_layer_sync(obj, rebuild=True)
    return obj.tl_layers[0]


def edge_corners(edge):
    return edge, (edge + 1) % 4


def shape_of(layer):
    """The shape to show: the dragged one while a handle is held."""
    if _drag and _drag["uid"] == layer.uid:
        return _drag["shape"].copy()
    return layer_shape(layer)


def apply_shape(context, obj, layer, shape, live=False):
    """Use a new shape if its corners form a usable quad. `live` leaves the image alone."""
    global _drag
    center = shape.quad.mean(0)
    if not is_convex([tuple(p - center) for p in shape.quad]):
        return False
    if live:
        _drag = {"uid": layer.uid, "shape": shape.copy()}
    else:
        with suspended():
            write_shape(layer, shape)
            bind_layer_anchor(obj, layer, preferred_face=shape.anchor_face_index)
        sync(obj, rebuild=False)
    redraw_views()
    return True


def transformed(quad, angle=0.0, scale=1.0):
    """Corners rotated / scaled about their centre."""
    center = quad.mean(0)
    c, s = math.cos(angle), math.sin(angle)
    return (quad - center) @ np.array(((c, s), (-s, c))) * scale + center


def surface_along(surface, point, normal, limit):
    """(location, face) where the line through `point` along `normal` meets a face
    turned that way, whichever is nearest. None if there is none within `limit`."""
    if not len(surface.tri_face):
        return None
    direction = np.array(normal, np.float64)
    facing = surface.normal_array @ direction
    ids = np.flatnonzero(facing[surface.tri_face] > 0.5)
    corners = surface.tri_co[ids]
    a, e1, e2 = corners[:, 0], corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    p = np.cross(direction, e2)
    det = (e1 * p).sum(1)
    usable = np.abs(det) > 1e-12
    det = np.where(usable, det, 1.0)
    offset = np.array(point, np.float64) - a
    u = (offset * p).sum(1) / det
    q = np.cross(offset, e1)
    v = (q @ direction) / det
    t = (e2 * q).sum(1) / det
    hits = np.flatnonzero(usable & (u >= -1e-5) & (v >= -1e-5) & (u + v <= 1 + 1e-5)
                          & (np.abs(t) <= limit))
    if not len(hits):
        return None
    best = hits[np.argmin(np.abs(t[hits]))]
    return (Vector(np.array(point, np.float64) + direction * t[best]),
            int(surface.tri_face[ids[best]]))


def moved(obj, shape, point):
    """Carry the layer to another spot on the surface, keeping its shape and heading."""
    surface = surface_of(obj, shape.space)
    hit = surface.nearest(times(obj.matrix_world.inverted_safe() @ point, shape.space))
    location, normal, face = hit
    if normal.dot(shape.normal) < 0.5 and is_projected(surface, shape):
        # Crossing the side of a hole or step: keep facing the same way, and hold
        # on to the floor or rim rather than the side itself.
        reach = layer_reach(shape.quad)
        depth = (surface.tri_co[surface.face_tris[face]].reshape(-1, 3)
                 @ np.array(shape.normal))
        if np.ptp(depth) <= 0.5 * reach:
            found = surface_along(surface, location, shape.normal, reach)
            if found:
                location, face = found
                normal = surface.normals[face]
    right = shape.normal.rotation_difference(normal) @ shape.right
    right -= normal * right.dot(normal)
    right.normalize()
    return Shape(over(location, shape.space), normal, right,
                 shape.quad - shape.quad.mean(0), shape.space,
                 anchor_face_index=face, mapping=shape.mapping)


# ---------------------------------------------------------------------------
# Operators: image library
# ---------------------------------------------------------------------------

def import_image(settings, path, folder=None):
    """Load an image and list it; `folder` also moves an entry that was already listed."""
    image = bpy.data.images.load(path, check_existing=True)
    if not image.size[0]:
        raise RuntimeError("not a readable image")
    if not image.packed_file:
        image.pack()  # keep the texture inside the .blend
    image.preview_ensure()
    index = next((i for i, item in enumerate(settings.library) if item.image == image), None)
    if index is None:
        item = settings.library.add()
        item.image = image
        item.name = os.path.basename(path) or image.name
        index = len(settings.library) - 1
    if folder is not None:
        settings.library[index].folder = folder
    return index


class TEXLAYERS_OT_import(Operator, ImportHelper):
    """Import one or more images into the list, or into the selected folder"""
    bl_idname = "texlayers.import_images"
    bl_label = "Import Textures"
    bl_options = {'REGISTER', 'UNDO'}

    files: CollectionProperty(type=bpy.types.OperatorFileListElement,
                              options={'HIDDEN', 'SKIP_SAVE'})
    directory: StringProperty(subtype='DIR_PATH', options={'HIDDEN'})
    filter_glob: StringProperty(default=";".join("*" + e for e in IMAGE_EXTENSIONS),
                                options={'HIDDEN'})

    def execute(self, context):
        settings = context.scene.tl_settings
        target = selected_folder(settings, 'TEXTURE')
        target = target.uid if target else None
        names = [f.name for f in self.files if f.name]
        paths = [os.path.join(self.directory, n) for n in names] or [self.filepath]
        added, last = 0, None
        for path in paths:
            try:
                last = import_image(settings, path, target)
            except RuntimeError as exc:
                self.report({'WARNING'}, f"Could not load {path}: {exc}")
                continue
            added += 1
        if not added:
            return {'CANCELLED'}
        clear_list_selection(settings, 'TEXTURE')
        select_only(context, 'TEXTURE')
        settings.library_index = last
        settings.library[last].picked = False
        reveal(settings, 'TEXTURE', index=last)
        redraw_views()
        self.report({'INFO'}, f"Imported {added} image(s)")
        return {'FINISHED'}


class TEXLAYERS_OT_import_folder(Operator):
    """Select a folder and import it, keeping its folders and files as they are"""
    bl_idname = "texlayers.import_folder"
    bl_label = "Import Folder"
    bl_options = {'REGISTER', 'UNDO'}

    directory: StringProperty(subtype='DIR_PATH', options={'HIDDEN', 'SKIP_SAVE'})
    filename: StringProperty(subtype='FILE_NAME', options={'HIDDEN', 'SKIP_SAVE'})
    dirs: CollectionProperty(type=bpy.types.OperatorFileListElement,
                             options={'HIDDEN', 'SKIP_SAVE'})  # folders selected in the browser
    filter_folder: BoolProperty(default=True, options={'HIDDEN'})

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def chosen_folders(self, path):
        """The folders selected inside `path`, or `path` itself if none is."""
        names = [entry.name for entry in self.dirs] or [self.filename]
        chosen = [os.path.normpath(os.path.join(path, name)) for name in names
                  if name.rstrip("/\\") not in ("", ".", "..")]
        return [folder for folder in chosen if os.path.isdir(folder)] or [path]

    def execute(self, context):
        path = bpy.path.abspath(self.directory) if self.directory else ""
        if not os.path.isdir(path):
            self.report({'WARNING'}, "Choose a folder")
            return {'CANCELLED'}
        found = []
        for folder in self.chosen_folders(path):
            images = scan_folder(folder, MAX_FOLDER_IMAGES - len(found))
            if images is None:
                found = None
                break
            found += images
        if found is None:
            self.report({'ERROR'}, f"More than {MAX_FOLDER_IMAGES} images in there. "
                                   "Choose a smaller folder")
            return {'CANCELLED'}
        if not found:
            self.report({'WARNING'}, "No images in that folder")
            return {'CANCELLED'}
        settings = context.scene.tl_settings
        target = selected_folder(settings, 'TEXTURE')
        target = target.uid if target else ""
        made = {}      # folder names from the top -> uid
        added, failed, top = 0, 0, None
        window_manager = context.window_manager
        window_manager.progress_begin(0, len(found))
        for count, (names, file) in enumerate(found):
            window_manager.progress_update(count)
            # A folder is only made once one of its images has loaded.
            try:
                index = import_image(settings, file)
            except RuntimeError as exc:
                print(f"Stampify: could not load {file}: {exc}")
                failed += 1
                continue
            parent = target
            for depth in range(len(names)):
                key = tuple(names[:depth + 1])
                if key not in made:
                    made[key] = add_folder(settings.texture_folders, parent, names[depth],
                                           reuse=True)
                parent = made[key]
            settings.library[index].folder = parent
            added += 1
            top = made[tuple(names[:1])]
        window_manager.progress_end()
        if not added:
            self.report({'WARNING'}, "None of the images could be loaded")
            return {'CANCELLED'}
        clear_list_selection(settings, 'TEXTURE')
        select_only(context, 'TEXTURE')
        settings.folder_selected = top
        open_folder(settings.texture_folders, top)
        reveal(settings, 'TEXTURE', folder=top)
        redraw_views()
        note = f", {failed} could not be read" if failed else ""
        self.report({'WARNING' if failed else 'INFO'}, f"Imported {added} image(s){note}")
        return {'FINISHED'}


_material_choices = []


_all_material_choices = []  # Blender needs the strings kept alive


def material_choices(self, context):
    listed = {item.material for item in context.scene.tl_settings.materials}
    _material_choices[:] = [(m.name, m.name, "") for m in bpy.data.materials
                            if not m.is_grease_pencil and m not in listed]
    return _material_choices


class TEXLAYERS_OT_add_material(Operator):
    """Add a material that already exists in this file to the list"""
    bl_idname = "texlayers.add_material"
    bl_label = "Add Project Material"
    bl_options = {'REGISTER', 'UNDO'}
    bl_property = "material"

    material: EnumProperty(name="Material", items=material_choices)

    def invoke(self, context, event):
        if not material_choices(self, context):
            self.report({'INFO'}, "Every material in this file is already listed")
            return {'CANCELLED'}
        context.window_manager.invoke_search_popup(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        mat = bpy.data.materials.get(self.material)
        if mat is None:
            return {'CANCELLED'}
        if not mat.node_tree:
            mat.use_nodes = True
        make_swatch(mat)
        s = context.scene.tl_settings
        target = selected_folder(s, 'MATERIAL')
        item = s.materials.add()
        item.material = mat
        item.name = mat.name
        item.folder = target.uid if target else ""
        select_only(context, 'MATERIAL')
        clear_list_selection(s, 'MATERIAL')
        s.material_index = len(s.materials) - 1
        reveal(s, 'MATERIAL', index=s.material_index)
        redraw_views()
        return {'FINISHED'}


def all_material_choices(self, context):
    _all_material_choices[:] = [(m.name, m.name, "") for m in bpy.data.materials
                                if not m.is_grease_pencil]
    return _all_material_choices


class TEXLAYERS_OT_set_layer_material(Operator):
    """Choose the material of the selected layer"""
    bl_idname = "texlayers.set_layer_material"
    bl_label = "Layer Material"
    bl_options = {'REGISTER', 'UNDO'}
    bl_property = "material"

    material: EnumProperty(name="Material", items=all_material_choices)

    @classmethod
    def poll(cls, context):
        return active_layer(context.active_object) is not None

    def invoke(self, context, event):
        context.window_manager.invoke_search_popup(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        mat = bpy.data.materials.get(self.material)
        layer = active_layer(context.active_object)
        if mat is None or layer is None:
            return {'CANCELLED'}
        if not mat.node_tree:
            mat.use_nodes = True
        make_swatch(mat)
        layer.material = mat
        return {'FINISHED'}


class TEXLAYERS_OT_library_remove(Operator):
    """Remove the selected files, or the selected folder and its contents, from the list. Layers using them are kept"""
    bl_idname = "texlayers.library_remove"
    bl_label = "Remove From List"
    bl_options = {'REGISTER', 'UNDO'}

    kind: EnumProperty(items=KINDS, options={'HIDDEN', 'SKIP_SAVE'})

    def execute(self, context):
        s = context.scene.tl_settings
        items = library_of(s, self.kind)[0]
        folders = folders_of(s, self.kind)[0]
        folder = selected_folder(s, self.kind)
        gone = set()
        if folder:
            gone = folder_and_below(folders, folder.uid)
            doomed = [i for i, item in enumerate(items) if item.folder in gone]
        else:
            doomed = chosen_entries(s, self.kind)
        if not doomed and not gone:
            return {'CANCELLED'}
        clear_list_selection(s, self.kind)
        for i in sorted(doomed, reverse=True):
            items.remove(i)
        for i in reversed(range(len(folders))):
            if folders[i].uid in gone:
                folders.remove(i)
        redraw_views()
        return {'FINISHED'}


# ---------------------------------------------------------------------------
# Operators: placing and dragging
# ---------------------------------------------------------------------------

def region_under_mouse(window, x, y):
    """(area, region) of a 3D viewport under the cursor, ignoring sidebars and headers."""
    def inside(r):
        return r.width > 1 and r.height > 1 and r.x <= x < r.x + r.width and r.y <= y < r.y + r.height

    for area in window.screen.areas:
        if area.type != 'VIEW_3D':
            continue
        if any(r.type != 'WINDOW' and inside(r) for r in area.regions):
            return None
        for region in area.regions:
            if region.type == 'WINDOW' and inside(region):
                return area, region
    return None


class TEXLAYERS_OT_place(Operator):
    """Click on a mesh to place the selected texture or material. Shift-click places several"""
    bl_idname = "texlayers.place"
    bl_label = "Apply to Mesh"
    bl_options = {'REGISTER', 'UNDO'}

    kind: EnumProperty(items=KINDS, options={'HIDDEN', 'SKIP_SAVE'})

    def invoke(self, context, event):
        if _processing or selected_source(context.scene, self.kind) is None:
            return {'CANCELLED'}
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        self.placed = 0
        context.window.cursor_modal_set('EYEDROPPER')
        context.workspace.status_text_set(
            "Click a mesh to apply  |  Shift-click: place several  |  Esc / RMB: stop")
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def finish(self, context):
        context.window.cursor_modal_restore()
        context.workspace.status_text_set(None)
        if self.placed:
            select_only(context, 'LAYER')
        redraw_views()
        return {'FINISHED'} if self.placed else {'CANCELLED'}

    def cancel(self, context):
        self.finish(context)

    def modal(self, context, event):
        if selected_source(context.scene, self.kind) is None:
            return self.finish(context)
        if event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
            return self.finish(context)
        if event.type != 'LEFTMOUSE' or event.value != 'PRESS' or event.alt:
            return {'PASS_THROUGH'}
        found = region_under_mouse(context.window, event.mouse_x, event.mouse_y)
        if not found:
            return {'PASS_THROUGH'}
        area, region = found
        space = area.spaces.active
        rv3d = getattr(region, "data", None) or space.region_3d
        coord = (event.mouse_x - region.x, event.mouse_y - region.y)
        hit = scene_raycast(context, *view_ray(region, rv3d, coord))
        source = selected_source(context.scene, self.kind)
        if not hit or source is None:
            return {'PASS_THROUGH'}
        obj, point, normal = hit
        if obj.library or obj.data.library:
            self.report({'WARNING'}, "Linked objects cannot be edited")
            return {'RUNNING_MODAL'}

        if isinstance(source, bpy.types.Material):
            make_swatch(source)
        for other in context.selected_objects:
            other.select_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj
        add_layer(context, obj, source, point, normal,
                  rv3d.view_rotation @ Vector((0, 1, 0)),
                  rv3d.view_rotation @ Vector((1, 0, 0)))
        self.placed += 1
        if space.shading.type == 'WIREFRAME':
            space.shading.type = 'SOLID'
        if space.shading.type == 'SOLID':
            space.shading.color_type = 'TEXTURE'
        redraw_views()
        return {'RUNNING_MODAL'} if event.shift else self.finish(context)


def area_shows_tab(area):
    """True when this 3D viewport's sidebar is showing the Stampify tab."""
    if area is None or area.type != 'VIEW_3D' or not area.spaces.active.show_region_ui:
        return False
    sidebar = next((r for r in area.regions if r.type == 'UI'), None)
    return (sidebar is not None and sidebar.width > 1
            # Where Blender cannot say which tab is up, an open sidebar counts.
            and getattr(sidebar, "active_panel_category", "Stampify") == "Stampify")


def tab_state():
    """Is the tab showing in any 3D viewport? None if there is no viewport to judge by."""
    wm = bpy.context.window_manager
    areas = [area for window in (wm.windows if wm else [])
             for area in window.screen.areas if area.type == 'VIEW_3D']
    # A maximised file browser hides every viewport: that is not closing the tab.
    return any(map(area_shows_tab, areas)) if areas else None


def deselect_everything():
    """Clear the selected layer, texture and material."""
    for obj in bpy.data.objects:
        if obj.type == 'MESH' and not obj.library and len(obj.tl_layers):
            if obj.tl_active >= 0:
                obj.tl_active = -1
            if obj.tl_active_group:
                obj.tl_active_group = ""
    for scene in bpy.data.scenes:
        if scene.library:
            continue
        for kind, _, _ in KINDS:
            clear_list_selection(scene.tl_settings, kind)
    redraw_views()


def select_only(context, kind):
    """Only one sort of thing stays selected: 'TEXTURE', 'MATERIAL' or 'LAYER'."""
    settings = context.scene.tl_settings
    for other, _, _ in KINDS:
        if other != kind:
            clear_list_selection(settings, other)
    if kind != 'LAYER':
        for obj in context.scene.objects:
            if obj.type == 'MESH' and not obj.library and len(obj.tl_layers):
                if obj.tl_active >= 0:
                    obj.tl_active = -1
                if obj.tl_active_group:
                    obj.tl_active_group = ""


class TEXLAYERS_OT_click_layer(Operator):
    """Click a layer on the active mesh to select it, while the Stampify tab is open"""
    bl_idname = "texlayers.click_layer"
    bl_label = "Select Clicked Layer"
    bl_options = {'INTERNAL'}

    def invoke(self, context, event):
        obj = selected_mesh(context)
        if (obj and context.mode == 'OBJECT' and context.region_data is not None
                and len(obj.tl_layers) and area_shows_tab(context.area)):
            ray = view_ray(context.region, context.region_data,
                           (event.mouse_region_x, event.mouse_region_y))
            hit = scene_raycast(context, *ray)
            if hit and hit[0] == obj:
                index = layer_at_surface_point(obj, hit[1])
                if index is not None:
                    select_only(context, 'LAYER')
                    for other in obj.tl_layers:  # a click on the mesh picks just one
                        if other.picked:
                            other.picked = False
                    if index != obj.tl_active:
                        obj.tl_active = index
                    redraw_views()
                    if (handle_target(context) and bpy.ops.texlayers.drag_handle(
                            'INVOKE_DEFAULT', handle=MOVE_HANDLE) == {'RUNNING_MODAL'}):
                        return {'FINISHED'}
        return {'PASS_THROUGH'}  # Blender's own click selection still runs


def close_corners(obj, chart, shape):
    """Turn a quad made on the plain unfolding `chart` into the one that gets drawn."""
    if is_projected(chart.surface, shape) != chart.projected:
        # The new outline reaches (or leaves) a hole or step: convert the corners.
        shape.welds = None
        drawn = chart_of(obj, shape)
        shape.quad = np.array([carry(chart, drawn, q) for q in shape.quad])
        return shape
    shape.welds = corners_touched(chart, shape.quad)
    if shape.welds:
        drawn = chart_of(obj, shape)
        shape.quad = np.array([carry(chart, drawn, q) for q in shape.quad])
    return shape


class TEXLAYERS_OT_drag(Operator):
    """Drag to stretch or move. Hold Shift for precision, Ctrl to rotate"""
    bl_idname = "texlayers.drag_handle"
    bl_label = "Drag Texture Handle"
    bl_options = {'REGISTER', 'UNDO', 'INTERNAL'}

    handle: IntProperty()  # 0-3 corners, 4 move, 5-8 complete layer sides

    def invoke(self, context, event):
        global _drag
        if _processing:
            return {'CANCELLED'}
        if self.handle == MOVE_HANDLE and event.alt:  # leave Alt-navigation alone
            return {'CANCELLED', 'PASS_THROUGH'}
        obj = context.active_object
        layer = active_layer(obj)
        if layer is None or not layer.wrapped or context.region_data is None:
            return {'CANCELLED'}
        _drag = None
        self.turn, self.turn_from, self.turn_last = None, None, None
        self.obj_name, self.uid = obj.name, layer.uid
        self.shape = layer_shape(layer)
        region, rv3d = context.region, context.region_data
        mouse = Vector((event.mouse_region_x, event.mouse_region_y))
        self.start = mouse
        self.virtual, self.previous = mouse.copy(), mouse.copy()
        self.moving = self.handle != MOVE_HANDLE
        self.pending, self.busy_until = None, 0.0
        settings = context.scene.tl_settings
        self.vertex_index = (ScreenVertexIndex(context, obj)
                             if settings.snap_surface
                             and (settings.snap_verts or settings.snap_edges) else None)
        # Start with a local chart. It grows only toward the face the user
        # actually drags onto, avoiding unrelated opposite cube faces.
        shown = chart_of(obj, self.shape, reach=1.2)
        self.shape.chart_radius = shown.radius
        # A drag is worked out on the plain unfolding; corners are closed after.
        # Moving keeps the layer's own shape, so only reshaping needs converting.
        if self.handle == MOVE_HANDLE and context.scene.tl_settings.snap_surface:
            chart = self.chart = shown
        else:
            plain = self.shape.copy()
            plain.welds = ()
            chart = self.chart = chart_of(obj, plain)
            self.shape.quad = np.array([carry(shown, chart, q) for q in self.shape.quad])
            self.shape.welds = None

        def on_screen(point):
            world = obj.matrix_world @ chart.to_surface(point)
            return view3d_utils.location_3d_to_region_2d(region, rv3d, world)

        quad = self.shape.quad
        center = quad.mean(0)
        self.center_screen = on_screen(center)
        self.edge_index = -1
        self.edge_t = 0.5
        self.center, self.center_offset = center, None
        if self.handle == MOVE_HANDLE:
            # Hold the layer by the spot that was pressed.
            self.grab = center
            hit = object_raycast(context, obj, *view_ray(region, rv3d, mouse))
            if hit:
                xy = chart.locate(obj.matrix_world.inverted_safe() @ hit[0], near=center)
                if xy is not None:
                    self.grab = xy
            # The centre can only snap if it is in view.
            if self.center_screen:
                seen = object_raycast(context, obj, *view_ray(region, rv3d, self.center_screen))
                middle = obj.matrix_world @ chart.to_surface(center)
                if seen and (seen[0] - middle).length < 0.02 * (max(obj.dimensions) or 1.0):
                    self.center_offset = self.center_screen - mouse
        elif self.handle < MOVE_HANDLE:
            self.grab = quad[self.handle].copy()
        else:
            self.edge_index = self.handle - EDGE_HANDLE
            if not 0 <= self.edge_index < 4:
                return {'CANCELLED'}
            a, b = (quad[i] for i in edge_corners(self.edge_index))
            # One target spans the complete layer edge, including any folds.
            # Sample the full curved-on-surface outline to find the grab parameter.
            best = None
            for t in np.linspace(0.0, 1.0, 65):
                point = a + (b - a) * t
                screen = on_screen(point)
                if screen is not None and (best is None or (screen - mouse).length < best[0]):
                    best = (screen - mouse).length, float(t), point
            if best:
                self.edge_t, self.grab = best[1], best[2]
            else:
                self.grab = a.lerp(b, self.edge_t)
        self.last = self.grab
        screen = on_screen(self.grab)
        # Remember where the handle was grabbed, so it does not jump.
        self.offset = screen - mouse if screen else Vector((0, 0))
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def run_update(self, context, obj, layer):
        global _drag
        started = time.monotonic()
        try:
            self.update(context, obj, layer, *self.pending)
        except Exception:
            traceback.print_exc()
            _drag = None
            return False
        self.pending = None
        self.busy_until = time.monotonic() + (time.monotonic() - started)
        return True

    def end_cursor(self, context):
        if self.handle == MOVE_HANDLE and self.moving:
            context.window.cursor_modal_restore()

    def modal(self, context, event):
        global _drag
        obj = bpy.data.objects.get(self.obj_name)
        layer = layer_by_uid(obj, self.uid) if obj else None
        if layer is None or event.type in {'ESC', 'RIGHTMOUSE'}:
            _drag = None  # nothing was written to the layer yet
            self.end_cursor(context)
            redraw_views()
            return {'CANCELLED'}
        if event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
            if self.pending:
                self.run_update(context, obj, layer)
            self.end_cursor(context)
            if not _drag:
                return {'CANCELLED'}  # a plain click: nothing changed
            # Only now is the image updated.
            shape = shape_of(layer)
            _drag = None
            apply_shape(context, obj, layer, shape)
            return {'FINISHED'}
        mouse_moved = event.type == 'MOUSEMOVE'
        ctrl_changed = event.type in {'LEFT_CTRL', 'RIGHT_CTRL'}
        if mouse_moved:
            mouse = Vector((event.mouse_region_x, event.mouse_region_y))
            self.virtual += (mouse - self.previous) * (PRECISION if event.shift else 1.0)
            self.previous = mouse
            if not self.moving:
                if (mouse - self.start).length < DRAG_PIXELS * context.preferences.system.ui_scale:
                    return {'RUNNING_MODAL'}
                self.moving = True
                context.window.cursor_modal_set('SCROLL_XY')
        if mouse_moved or (ctrl_changed and self.moving):
            ctrl = event.value != 'RELEASE' if ctrl_changed else event.ctrl
            self.pending = self.virtual.copy(), ctrl, event.shift
            # On heavy meshes, skip mouse moves instead of falling behind.
            if ctrl_changed or time.monotonic() >= self.busy_until:
                if not self.run_update(context, obj, layer):
                    self.end_cursor(context)
                    return {'CANCELLED'}
        return {'RUNNING_MODAL'}

    def cancel(self, context):
        global _drag
        _drag = None
        self.end_cursor(context)

    def update(self, context, obj, layer, mouse, ctrl, fine):
        region, rv3d = context.region, context.region_data
        settings = context.scene.tl_settings
        mw = obj.matrix_world
        inv = mw.inverted_safe()
        chart = self.chart
        shape = self.shape.copy()
        shape.chart_radius = chart.radius

        def snap_target(coord):
            """Vertex or edge point for a dot handle. A vertex in range wins."""
            if (fine or not settings.snap_surface or coord is None
                    or not (settings.snap_verts or settings.snap_edges)):
                return None
            ui_scale = context.preferences.system.ui_scale
            if self.vertex_index is None:
                self.vertex_index = ScreenVertexIndex(context, obj)
            target = None
            if settings.snap_verts:
                target = self.vertex_index.nearest(
                    context, obj, coord, VERTEX_SNAP_PIXELS * ui_scale)
            if target is None and settings.snap_edges:
                target = self.vertex_index.nearest_edge(
                    context, obj, coord, EDGE_SNAP_PIXELS * ui_scale)
            return target

        corner = self.handle < MOVE_HANDLE
        coord = mouse + self.offset
        origin, direction = view_ray(region, rv3d, coord)
        hit = object_raycast(context, obj, origin, direction) if settings.snap_surface else None

        if ctrl:  # rotate the whole layer about its centre
            if self.turn is None:
                self.turn = turn_base(obj, layer_shape(layer))
            base_chart, plain = self.turn
            center = plain.quad.mean(0)
            near = center if self.turn_last is None else self.turn_last
            # The mouse itself, not the grabbed handle, steers the rotation.
            origin, direction = view_ray(region, rv3d, mouse)
            hit = object_raycast(context, obj, origin, direction)
            xy = base_chart.locate(inv @ hit[0], near=near) if hit else None
            if xy is None:
                xy = base_chart.ray_plane(near, inv @ origin,
                                          (inv.to_3x3() @ direction).normalized())
            if xy is None:
                return
            self.turn_last = xy
            arm = xy - center
            size = np.linalg.norm(plain.quad - center, axis=1).max()
            if np.linalg.norm(arm) < 0.05 * size:
                return  # too close to the centre to give a steady angle
            heading = math.atan2(float(arm[1]), float(arm[0]))
            if self.turn_from is None:
                self.turn_from = heading  # no jump when Ctrl goes down
            apply_shape(context, obj, layer,
                        turned(obj, self.turn, heading - self.turn_from), live=True)
            return
        self.turn_from = None

        if self.handle == MOVE_HANDLE:
            if settings.snap_surface:
                middle = (snap_target(mouse + self.center_offset)
                          if self.center_offset is not None else None)
                if middle is not None:
                    apply_shape(context, obj, layer, moved(obj, self.shape, middle), live=True)
                elif hit:
                    # Keep the pressed spot under the mouse.
                    carried = moved(obj, self.shape, hit[0])
                    carried.quad += self.center - self.grab
                    drawn = chart_of(obj, carried)
                    center = carried.quad.mean(0)
                    if drawn.covers(center):  # root the layer at its centre again
                        carried = moved(obj, carried, mw @ drawn.to_surface(center))
                    apply_shape(context, obj, layer, carried, live=True)
            else:
                # With surface snapping disabled, translate the quad in its
                # existing chart plane instead of re-projecting it to the mesh.
                plane_xy = chart.ray_plane(
                    self.grab, inv @ origin,
                    (inv.to_3x3() @ direction).normalized())
                if plane_xy is not None:
                    shape.quad += plane_xy - self.grab
                    apply_shape(context, obj, layer, close_corners(obj, self.chart, shape), live=True)
            return

        target = snap_target(coord) if corner else None
        if target is None and hit:
            target = hit[0]
        xy = chart.locate(inv @ target, near=self.last) if target is not None else None
        if xy is None and target is not None:
            expanded = expand_chart_for_point(chart, self.shape, inv @ target)
            if expanded is not chart:
                # The root-first/minimax unfolding chooses paths independently
                # of the final radius. Every face already in the old chart keeps
                # exactly the same coordinates, so keep the live quad/grab point
                # untouched and only replace the chart with its larger superset.
                self.chart = chart = expanded
                self.shape.chart_radius = expanded.radius
                shape.chart_radius = expanded.radius
                xy = chart.locate(inv @ target, near=self.last)
        if xy is None:  # off the mesh: carry on in the plane of the last face
            xy = chart.ray_plane(self.last, inv @ origin, (inv.to_3x3() @ direction).normalized())
        if xy is None:
            return
        self.last = xy

        if corner:
            shape.quad[self.handle] = xy
        else:
            # Translate the complete edge rigidly in chart space. Both endpoints
            # receive exactly the same displacement, independent of where along
            # the edge the user grabbed it. Surface snapping applies to the grab
            # point; snapping each endpoint separately would deform the edge.
            ends = list(edge_corners(self.edge_index))
            delta = xy - self.grab
            shape.quad[ends] += delta
        apply_shape(context, obj, layer, close_corners(obj, self.chart, shape), live=True)


# ---------------------------------------------------------------------------
# Operators: layer list
# ---------------------------------------------------------------------------

class LayerOperator:
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return active_layer(context.active_object) is not None


# ---------------------------------------------------------------------------
# Cropping: a red rectangle picks the part of the texture or material in use
# ---------------------------------------------------------------------------

def crop_session(obj, layer):
    """Everything needed to crop a layer. Nothing on the layer is changed."""
    original = stored_shape(layer)
    shown = chart_of(obj, original)
    plain = original.copy()
    plain.welds, plain.chart_radius = (), 0.0
    plain.mapping = 'PROJECT' if shown.projected else 'WRAP'
    chart = chart_of(obj, plain)
    plain.quad = np.array([carry(shown, chart, q) for q in original.quad])
    old = flip_rect(tuple(layer.crop), layer.flip_x, layer.flip_y)
    frame = crop_frame(plain.quad, old,
                       (layer.tile_x, layer.tile_y) if layer.tile else None)
    frame_shape = plain.copy()
    frame_shape.quad = frame_points(frame, rect_corners(FULL_CROP))
    return {"obj": obj.name, "uid": layer.uid, "plain": plain, "mapping": original.mapping,
            "frame": frame, "frame_shape": frame_shape, "old": old, "box": list(old),
            "chart": chart_of(obj, frame_shape)}


def commit_crop(obj, layer, session):
    """Store the crop. The session must no longer be the active one."""
    old, new = session["old"], tuple(session["box"])
    if max(abs(a - b) for a, b in zip(old, new)) < 1e-6:
        return
    shape = None
    if not layer.tile:  # trim the layer to the box, leaving the picture in place
        plain = session["plain"]
        shape = plain.copy()
        shape.quad = cropped_quad(plain.quad, session["frame"], old, new)
        shape.mapping = session["mapping"]
        ref = chart_of(obj, plain)
        shape = close_corners(obj, ref, shape)
    with suspended():
        layer.crop = flip_rect(new, layer.flip_x, layer.flip_y)
        if shape is None:  # same layer size; the tiles keep their texture scale
            layer.tile_x *= (new[2] - new[0]) / (old[2] - old[0])
            layer.tile_y *= (new[3] - new[1]) / (old[3] - old[1])
        else:
            write_shape(layer, shape)
            bind_layer_anchor(obj, layer, preferred_face=shape.anchor_face_index)


def end_crop():
    """Drop the session and its overlay. Returns the session, or None."""
    global _crop
    session, _crop = _crop, None
    if session:
        handle = session.get("draw")
        if handle:
            bpy.types.SpaceView3D.draw_handler_remove(handle, 'WINDOW')
        if bpy.context.window:
            bpy.context.window.cursor_modal_restore()
        workspace = bpy.context.workspace
        if workspace:
            workspace.status_text_set(None)
        _outline_cache.clear()
    return session


def crop_screen(context, region, rv3d):
    """2D outline segments and handle dots of the session in the current region."""
    session = _crop
    obj = bpy.data.objects.get(session["obj"]) if session else None
    layer = layer_by_uid(obj, session["uid"]) if obj else None
    if layer is None or rv3d is None:
        return None
    box_shape = session["plain"].copy()
    box_shape.quad = frame_points(session["frame"], rect_corners(session["box"]))
    box = display_of(context, obj, layer, box_shape)
    full = display_of(context, obj, layer, session["frame_shape"])
    if not box or not full:
        return None

    return (screen_lines(region, rv3d, box[1]),
            [view3d_utils.location_3d_to_region_2d(region, rv3d, p) for p in box[0]],
            screen_lines(region, rv3d, full[1]))


def draw_handles(context, sides, dots, color, hover, faint=()):
    """Outline and corner dots in screen space, on top of everything."""
    scale = context.preferences.system.ui_scale
    line = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
    fill = gpu.shader.from_builtin('UNIFORM_COLOR')
    gpu.state.blend_set('ALPHA')

    def stroke(sides, color, width):
        points = [(p.x, p.y, 0.0) for side in sides for segment in side for p in segment]
        if points:
            batch = batch_for_shader(line, 'LINES', {"pos": points})
            line.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
            line.uniform_float("lineWidth", width * scale)
            line.uniform_float("color", color)
            batch.draw(line)

    stroke(faint, (*color, 0.35), 1.0)
    stroke(sides, (*color, 1.0), 2.5)
    for index, side in enumerate(sides):
        if hover == EDGE_HANDLE + index:
            stroke([side], (1.0, 1.0, 1.0, 1.0), 4.0)
    for index, dot in enumerate(dots[:4]):
        if dot is None:
            continue
        radius = 7.0 * scale
        ring = [(dot.x + math.cos(a) * radius, dot.y + math.sin(a) * radius, 0.0)
                for a in np.linspace(0.0, math.tau, 21)]
        points = [p for a, b in zip(ring, ring[1:]) for p in ((dot.x, dot.y, 0.0), a, b)]
        fill.uniform_float("color", (1.0, 1.0, 1.0, 0.9) if hover == index else (*color, 1.0))
        batch_for_shader(fill, 'TRIS', {"pos": points}).draw(fill)
    gpu.state.blend_set('NONE')


def screen_lines(region, rv3d, sides):
    result = []
    for side in sides:
        segments = [(view3d_utils.location_3d_to_region_2d(region, rv3d, a),
                     view3d_utils.location_3d_to_region_2d(region, rv3d, b)) for a, b in side]
        result.append([(a, b) for a, b in segments if a is not None and b is not None])
    return result


def draw_crop():
    context = bpy.context
    shown = (crop_screen(context, context.region, context.region_data)
             if _crop else None)
    if shown:
        sides, dots, full = shown
        draw_handles(context, sides, dots, CROP_RED, _crop.get("hover"), full)


class TEXLAYERS_OT_crop(LayerOperator, Operator):
    """Crop the texture or material of the selected layer. Enter applies, Esc cancels"""
    bl_idname = "texlayers.crop"
    bl_label = "Crop Layer"

    def invoke(self, context, event):
        global _crop
        obj = context.active_object
        layer = active_layer(obj)
        if _crop is not None or layer is None or not layer.wrapped or not drawable(layer):
            return {'CANCELLED'}
        if context.mode != 'OBJECT':
            return {'CANCELLED'}
        _crop = crop_session(obj, layer)
        _crop["draw"] = bpy.types.SpaceView3D.draw_handler_add(
            draw_crop, (), 'WINDOW', 'POST_PIXEL')
        self.drag = None
        context.workspace.status_text_set(
            "Drag red corners or sides, or inside to move  |  Shift: precision  |  "
            "Enter: apply  |  Esc / RMB: cancel")
        sync(obj, rebuild=True)  # show the whole source to pick from
        context.window_manager.modal_handler_add(self)
        redraw_views()
        return {'RUNNING_MODAL'}

    def source_point(self, context, obj, region, rv3d, coord):
        """Mouse position as layer coordinates of the whole source."""
        chart = _crop["chart"]
        inv = obj.matrix_world.inverted_safe()
        origin, direction = view_ray(region, rv3d, coord)
        hit = object_raycast(context, obj, origin, direction)
        xy = chart.locate(inv @ hit[0], near=self.last) if hit else None
        if xy is None:  # off the mesh: carry on in the plane of the last face
            xy = chart.ray_plane(self.last, inv @ origin,
                                 (inv.to_3x3() @ direction).normalized())
        if xy is None:
            return None
        self.last = xy
        start, x, y = _crop["frame"]
        return float((xy - start) @ x / (x @ x)), float((xy - start) @ y / (y @ y))

    def pick(self, context, region, rv3d, coord):
        """Handle under the mouse: 0-3 corners, 4 move, 5-8 sides."""
        shown = crop_screen(context, region, rv3d)
        if not shown:
            return None
        sides, dots, _ = shown
        scale = context.preferences.system.ui_scale
        mouse = Vector(coord)
        near = [((dot - mouse).length, i) for i, dot in enumerate(dots[:4]) if dot is not None]
        if near and min(near)[0] < 15 * scale:
            return min(near)[1]
        best = None
        for edge, segments in enumerate(sides):
            for a, b in segments:
                delta = b - a
                length = delta.length_squared
                t = min(1.0, max(0.0, (mouse - a).dot(delta) / length)) if length else 0.0
                gap = (a.lerp(b, t) - mouse).length
                if gap <= 10 * scale and (best is None or gap < best[0]):
                    best = gap, EDGE_HANDLE + edge
        if best:
            return best[1]
        obj = bpy.data.objects.get(_crop["obj"])
        x0, y0, x1, y1 = _crop["box"]
        start, x, y = _crop["frame"]
        self.last = start + x * (x0 + x1) / 2 + y * (y0 + y1) / 2
        point = self.source_point(context, obj, region, rv3d, coord)
        if point and x0 <= point[0] <= x1 and y0 <= point[1] <= y1:
            return MOVE_HANDLE
        return None

    def press(self, context, obj, region, rv3d, coord):
        handle = self.pick(context, region, rv3d, coord)
        if handle is None:
            return
        x0, y0, x1, y1 = box = tuple(_crop["box"])
        if handle < MOVE_HANDLE:
            at = rect_corners(box)[handle]
        elif handle == MOVE_HANDLE:
            at = (x0 + x1) / 2, (y0 + y1) / 2
        else:
            at = (((x0 + x1) / 2, y0), (x1, (y0 + y1) / 2),
                  ((x0 + x1) / 2, y1), (x0, (y0 + y1) / 2))[handle - EDGE_HANDLE]
        start, x, y = _crop["frame"]
        self.last = start + x * at[0] + y * at[1]
        point = self.source_point(context, obj, region, rv3d, coord)
        if point is not None:
            self.drag = handle, region, rv3d, box, point, (at[0] - point[0], at[1] - point[1])
            self.virtual = Vector((coord[0] + region.x, coord[1] + region.y))
            self.previous = self.virtual.copy()
            _crop["hover"] = handle

    def move(self, context, obj, event):
        handle, region, rv3d, box, start, offset = self.drag
        mouse = Vector((event.mouse_x, event.mouse_y))
        self.virtual += (mouse - self.previous) * (PRECISION if event.shift else 1.0)
        self.previous = mouse
        coord = (self.virtual.x - region.x, self.virtual.y - region.y)
        point = self.source_point(context, obj, region, rv3d, coord)
        if point is None:
            return
        x0, y0, x1, y1 = box
        if handle == MOVE_HANDLE:
            dx = min(max(point[0] - start[0], -x0), 1.0 - x1)
            dy = min(max(point[1] - start[1], -y0), 1.0 - y1)
            _crop["box"] = [x0 + dx, y0 + dy, x1 + dx, y1 + dy]
            return
        u, v = point[0] + offset[0], point[1] + offset[1]
        # Which sides of the rectangle this handle carries.
        left, right = handle in {0, 3, 8}, handle in {1, 2, 6}
        bottom, top = handle in {0, 1, 5}, handle in {2, 3, 7}
        if left:
            x0 = min(max(u, 0.0), x1 - CROP_MIN)
        if right:
            x1 = max(min(u, 1.0), x0 + CROP_MIN)
        if bottom:
            y0 = min(max(v, 0.0), y1 - CROP_MIN)
        if top:
            y1 = max(min(v, 1.0), y0 + CROP_MIN)
        _crop["box"] = [x0, y0, x1, y1]

    def hover(self, context, event):
        """Light up the handle under the mouse."""
        handle = None
        found = region_under_mouse(context.window, event.mouse_x, event.mouse_y)
        if found:
            area, region = found
            rv3d = getattr(region, "data", None) or area.spaces.active.region_3d
            handle = self.pick(context, region, rv3d,
                               (event.mouse_x - region.x, event.mouse_y - region.y))
        context.window.cursor_modal_set('SCROLL_XY' if handle == MOVE_HANDLE else 'DEFAULT')
        if handle != _crop.get("hover"):
            _crop["hover"] = handle
            redraw_views()

    def finish(self, context, apply):
        session = end_crop()
        obj = bpy.data.objects.get(session["obj"]) if session else None
        layer = layer_by_uid(obj, session["uid"]) if obj else None
        if layer is None:
            return {'CANCELLED'}
        if apply:
            commit_crop(obj, layer, session)
        sync(obj, rebuild=True)
        redraw_views()
        return {'FINISHED'} if apply else {'CANCELLED'}

    def cancel(self, context):
        self.finish(context, False)

    def modal(self, context, event):
        obj = bpy.data.objects.get(_crop["obj"]) if _crop else None
        if obj is None or layer_by_uid(obj, _crop["uid"]) is None:
            end_crop()
            return {'CANCELLED'}
        kind, pressed = event.type, event.value == 'PRESS'
        if kind in {'RET', 'NUMPAD_ENTER'} and pressed:
            return self.finish(context, True)
        if kind in {'ESC', 'RIGHTMOUSE'} and pressed:
            return self.finish(context, False)
        if kind == 'LEFTMOUSE':
            if event.value == 'RELEASE':
                self.drag = None
                return {'RUNNING_MODAL'}
            if event.alt:
                return {'PASS_THROUGH'}
            found = region_under_mouse(context.window, event.mouse_x, event.mouse_y)
            if found and pressed:
                area, region = found
                rv3d = getattr(region, "data", None) or area.spaces.active.region_3d
                self.press(context, obj, region, rv3d,
                           (event.mouse_x - region.x, event.mouse_y - region.y))
            return {'RUNNING_MODAL'}
        if kind == 'MOUSEMOVE' and self.drag:
            self.move(context, obj, event)
            redraw_views()
            return {'RUNNING_MODAL'}
        if kind == 'MOUSEMOVE':
            self.hover(context, event)
        # Keep viewport navigation working; hold back everything that edits.
        if (kind in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE', 'MIDDLEMOUSE', 'MOUSEROTATE', 'HOME'}
                or kind.startswith(('WHEEL', 'TRACKPAD', 'NDOF', 'NUMPAD_', 'TIMER'))
                or (kind == 'Z' and not (event.ctrl or event.oskey))):
            return {'PASS_THROUGH'}
        return {'RUNNING_MODAL'}


class TEXLAYERS_OT_reset_crop(LayerOperator, Operator):
    """Use the whole texture or material again"""
    bl_idname = "texlayers.reset_crop"
    bl_label = "Reset Crop"

    def execute(self, context):
        obj = context.active_object
        layer = active_layer(obj)
        if _crop is not None or not layer.wrapped:
            return {'CANCELLED'}
        session = crop_session(obj, layer)
        session["box"] = list(FULL_CROP)
        commit_crop(obj, layer, session)
        sync(obj, rebuild=True)
        redraw_views()
        return {'FINISHED'}

_last_click = (None, 0.0)


def double_click(context, event, key):
    global _last_click
    now = time.monotonic()
    wait = max(0.4, context.preferences.inputs.mouse_double_click_time / 1000)
    double = event.value == 'DOUBLE_CLICK' or (_last_click[0] == key and now - _last_click[1] < wait)
    _last_click = (None, 0.0) if double else (key, now)
    return double


class TEXLAYERS_OT_select_item(Operator):
    """Select this file. Shift-click to select several, right-click for options"""
    bl_idname = "texlayers.select_item"
    bl_label = "Select"
    bl_options = {'UNDO'}

    kind: EnumProperty(items=KINDS, options={'HIDDEN', 'SKIP_SAVE'})
    index: IntProperty()
    extend: BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def invoke(self, context, event):
        self.extend = event.shift
        double = not self.extend and double_click(context, event, (self.kind, self.index))
        self.execute(context)
        if double:
            bpy.ops.texlayers.rename_item('INVOKE_DEFAULT', kind=self.kind, index=self.index)
        return {'FINISHED'}

    def execute(self, context):
        s = context.scene.tl_settings
        items, index_name, _ = library_of(s, self.kind)
        if not 0 <= self.index < len(items):
            return {'CANCELLED'}
        current = getattr(s, index_name)
        valid = 0 <= current < len(items)
        if not self.extend or not valid:
            for item in items:
                item.picked = False
        select_only(context, self.kind)
        setattr(s, folders_of(s, self.kind)[1], "")
        if not self.extend:
            setattr(s, index_name, self.index)
        else:
            if valid:
                items[current].picked = True
            item = items[self.index]
            item.picked = not item.picked
            if item.picked:
                setattr(s, index_name, self.index)
            elif current == self.index:
                setattr(s, index_name,
                        next((i for i, other in enumerate(items) if other.picked), -1))
        redraw_views()
        return {'FINISHED'}


class TEXLAYERS_OT_select_folder(Operator):
    """Select this folder. New imports go into it. Right-click for options"""
    bl_idname = "texlayers.select_folder"
    bl_label = "Select Folder"
    bl_options = {'UNDO'}

    kind: EnumProperty(items=KINDS, options={'HIDDEN', 'SKIP_SAVE'})
    uid: StringProperty()

    def invoke(self, context, event):
        double = double_click(context, event, (self.kind, self.uid))
        self.execute(context)
        if double:
            bpy.ops.texlayers.rename_item('INVOKE_DEFAULT', kind=self.kind, folder=self.uid)
        return {'FINISHED'}

    def execute(self, context):
        s = context.scene.tl_settings
        select_only(context, self.kind)
        clear_list_selection(s, self.kind)
        setattr(s, folders_of(s, self.kind)[1], self.uid)
        redraw_views()
        return {'FINISHED'}


class TEXLAYERS_OT_rename_item(Operator):
    """Rename. A material is renamed itself; a texture or folder only gets a new list name"""
    bl_idname = "texlayers.rename_item"
    bl_label = "Rename"
    bl_options = {'REGISTER', 'UNDO'}

    kind: EnumProperty(items=KINDS, options={'HIDDEN', 'SKIP_SAVE'})
    index: IntProperty(options={'HIDDEN', 'SKIP_SAVE'})
    folder: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})  # set when renaming a folder
    new_name: StringProperty(name="Name")

    def target(self, context):
        s = context.scene.tl_settings
        if self.folder:
            return next((f for f in folders_of(s, self.kind)[0] if f.uid == self.folder), None)
        items = library_of(s, self.kind)[0]
        return items[self.index] if 0 <= self.index < len(items) else None

    def invoke(self, context, event):
        item = self.target(context)
        if item is None:
            return {'CANCELLED'}
        self.new_name = item.name if self.folder else entry_name(self.kind, item)
        return context.window_manager.invoke_props_dialog(self, width=260)

    def draw(self, context):
        column = self.layout.column()
        column.activate_init = True
        column.prop(self, "new_name", text="")

    def execute(self, context):
        item = self.target(context)
        if item is None or not self.new_name:
            return {'CANCELLED'}
        mat = item.material if self.kind == 'MATERIAL' and not self.folder else None
        if mat:
            if mat.library:
                self.report({'WARNING'}, "Linked materials cannot be renamed")
                return {'CANCELLED'}
            old = mat.name
            mat.name = self.new_name
            for obj in bpy.data.objects:
                for layer in obj.tl_layers:
                    if layer.material == mat and layer.name == old:
                        layer.name = mat.name
            _signatures.pop(old, None)
        item.name = mat.name if mat else self.new_name
        redraw_views()
        return {'FINISHED'}


class TEXLAYERS_OT_new_folder(Operator):
    """Group the selected files into a new group. With a group selected, make a group inside it"""
    bl_idname = "texlayers.new_folder"
    bl_label = "New Group"
    bl_options = {'REGISTER', 'UNDO'}

    kind: EnumProperty(items=KINDS, options={'HIDDEN', 'SKIP_SAVE'})

    def execute(self, context):
        s = context.scene.tl_settings
        items = library_of(s, self.kind)[0]
        folders = folders_of(s, self.kind)[0]
        chosen = chosen_entries(s, self.kind)
        if chosen:  # next to the files, or at the top when they come from several folders
            parents = {items[i].folder for i in chosen}
            parent = parents.pop() if len(parents) == 1 else ""
        else:
            current = selected_folder(s, self.kind)
            parent = current.uid if current else ""
        uid = add_folder(folders, parent, "New Group")
        for i in chosen:
            items[i].folder = uid
            items[i].picked = False
        clear_list_selection(s, self.kind)
        setattr(s, folders_of(s, self.kind)[1], uid)
        reveal(s, self.kind, folder=uid)
        redraw_views()
        return {'FINISHED'}


class TEXLAYERS_OT_ungroup_entries(Operator):
    """Take the selected files out of their folder, or dissolve the selected folder. Nothing is deleted"""
    bl_idname = "texlayers.ungroup_entries"
    bl_label = "Ungroup"
    bl_options = {'REGISTER', 'UNDO'}

    kind: EnumProperty(items=KINDS, options={'HIDDEN', 'SKIP_SAVE'})

    def execute(self, context):
        s = context.scene.tl_settings
        items = library_of(s, self.kind)[0]
        folders = folders_of(s, self.kind)[0]
        parents = {f.uid: f.parent for f in folders}
        folder = selected_folder(s, self.kind)
        if folder:
            uid, parent = folder.uid, folder.parent
            for item in items:
                if item.folder == uid:
                    item.folder = parent
            for other in folders:
                if other.parent == uid:
                    other.parent = parent
            clear_list_selection(s, self.kind)
            folders.remove(next(i for i, f in enumerate(folders) if f.uid == uid))
        else:
            moving = [i for i in chosen_entries(s, self.kind) if items[i].folder]
            if not moving:
                return {'CANCELLED'}
            for i in moving:
                items[i].folder = parents.get(items[i].folder, "")
        redraw_views()
        return {'FINISHED'}


def move_choices(context, kind):
    s = context.scene.tl_settings
    folders = folders_of(s, kind)[0]
    current = selected_folder(s, kind)
    blocked = folder_and_below(folders, current.uid) if current else set()
    paths = sorted(((folder_path(folders, f), f.uid) for f in folders if f.uid not in blocked),
                   key=lambda pair: natural_key(pair[0]))
    return [("NONE", "Top Level", "")] + [(uid, path, "") for path, uid in paths]


_move_choices = {'TEXTURE': [], 'MATERIAL': []}   # Blender needs these strings to stay alive


def texture_move_choices(self, context):
    _move_choices['TEXTURE'][:] = move_choices(context, 'TEXTURE')
    return _move_choices['TEXTURE']


def material_move_choices(self, context):
    _move_choices['MATERIAL'][:] = move_choices(context, 'MATERIAL')
    return _move_choices['MATERIAL']


def move_selection(context, kind, choice):
    s = context.scene.tl_settings
    items = library_of(s, kind)[0]
    folders = folders_of(s, kind)[0]
    target = "" if choice == "NONE" else choice
    folder = selected_folder(s, kind)
    if folder:
        if target in folder_and_below(folders, folder.uid):
            return {'CANCELLED'}
        folder.parent = target
        reveal(s, kind, folder=folder.uid)
    else:
        chosen = chosen_entries(s, kind)
        if not chosen:
            return {'CANCELLED'}
        for i in chosen:
            items[i].folder = target
        reveal(s, kind, index=chosen[0])
    redraw_views()
    return {'FINISHED'}


class TEXLAYERS_OT_move_textures(Operator):
    """Move the selected textures or folder into another folder"""
    bl_idname = "texlayers.move_textures"
    bl_label = "Move to Folder"
    bl_options = {'REGISTER', 'UNDO'}

    folder: EnumProperty(name="Folder", items=texture_move_choices)

    def execute(self, context):
        return move_selection(context, 'TEXTURE', self.folder)


class TEXLAYERS_OT_move_materials(Operator):
    """Move the selected materials or folder into another folder"""
    bl_idname = "texlayers.move_materials"
    bl_label = "Move to Folder"
    bl_options = {'REGISTER', 'UNDO'}

    folder: EnumProperty(name="Folder", items=material_move_choices)

    def execute(self, context):
        return move_selection(context, 'MATERIAL', self.folder)


class TEXLAYERS_OT_scroll_list(Operator):
    """Scroll the list"""
    bl_idname = "texlayers.scroll_list"
    bl_label = "Scroll"
    bl_options = {'INTERNAL'}

    kind: EnumProperty(items=KINDS, options={'HIDDEN', 'SKIP_SAVE'})
    step: IntProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def execute(self, context):
        scroll_list(context.scene.tl_settings, self.kind, self.step)
        redraw_views()
        return {'FINISHED'}


class TEXLAYERS_OT_wheel_list(Operator):
    """Mouse wheel over a texture or material list scrolls that list"""
    bl_idname = "texlayers.wheel_list"
    bl_label = "Scroll List"
    bl_options = {'INTERNAL'}

    step: IntProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def invoke(self, context, event):
        # The button under the mouse says which list, if any, is being pointed at.
        button = getattr(context, "button_operator", None)
        if (button is not None and area_shows_tab(context.area)
                and button.bl_rna.identifier.startswith("TEXLAYERS_OT_")):
            kind = getattr(button, "kind", None) or getattr(button, "target", None)
            if (kind in {'TEXTURE', 'MATERIAL'}
                    and scroll_list(context.scene.tl_settings, kind, self.step)):
                context.region.tag_redraw()
                return {'FINISHED'}
        return {'PASS_THROUGH'}  # the sidebar scrolls as usual


class TEXLAYERS_OT_select(Operator):
    """Select this layer. Shift-click to select several, right-click for options"""
    bl_idname = "texlayers.select"
    bl_label = "Select Layer"
    bl_options = {'UNDO'}

    index: IntProperty()
    extend: BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def invoke(self, context, event):
        self.extend = event.shift
        double = not self.extend and double_click(
            context, event, (context.active_object.name, self.index))
        self.execute(context)
        if double:
            bpy.ops.texlayers.rename('INVOKE_DEFAULT', index=self.index)
        return {'FINISHED'}

    def execute(self, context):
        obj = context.active_object
        if not 0 <= self.index < len(obj.tl_layers):
            return {'CANCELLED'}
        select_only(context, 'LAYER')
        current = active_layer(obj)
        if not self.extend or current is None:
            for other in obj.tl_layers:
                other.picked = False
        if not self.extend:
            obj.tl_active = self.index
        else:
            if current is not None:
                current.picked = True
            layer = obj.tl_layers[self.index]
            layer.picked = not layer.picked
            if layer.picked:
                obj.tl_active = self.index
            elif current is not None and current.uid == layer.uid:
                obj.tl_active = next(
                    (i for i, other in enumerate(obj.tl_layers) if other.picked), -1)
        redraw_views()
        return {'FINISHED'}


class TEXLAYERS_OT_select_group(Operator):
    """Select this group. Right-click for options, double-click to rename"""
    bl_idname = "texlayers.select_group"
    bl_label = "Select Group"
    bl_options = {'UNDO'}

    uid: StringProperty()

    def invoke(self, context, event):
        double = double_click(context, event, (context.active_object.name, self.uid))
        self.execute(context)
        if double:
            bpy.ops.texlayers.rename_group('INVOKE_DEFAULT', uid=self.uid)
        return {'FINISHED'}

    def execute(self, context):
        obj = context.active_object
        select_only(context, 'LAYER')
        obj.tl_active = -1
        obj.tl_active_group = self.uid
        redraw_views()
        return {'FINISHED'}


class TEXLAYERS_OT_rename_group(Operator):
    """Rename the group"""
    bl_idname = "texlayers.rename_group"
    bl_label = "Rename Group"
    bl_options = {'REGISTER', 'UNDO'}

    uid: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    new_name: StringProperty(name="Name")

    def target(self, context):
        obj = context.active_object
        return next((g for g in obj.tl_groups if g.uid == self.uid), None) if obj else None

    def invoke(self, context, event):
        group = self.target(context)
        if group is None:
            return {'CANCELLED'}
        self.new_name = group.name
        return context.window_manager.invoke_props_dialog(self, width=260)

    def draw(self, context):
        column = self.layout.column()
        column.activate_init = True  # start typing straight away
        column.prop(self, "new_name", text="")

    def execute(self, context):
        group = self.target(context)
        if group is None or not self.new_name:
            return {'CANCELLED'}
        group.name = self.new_name
        redraw_views()
        return {'FINISHED'}


class TEXLAYERS_OT_group_layers(Operator):
    """Put the selected layers into a new group (Shift-click layers to select several)"""
    bl_idname = "texlayers.group_layers"
    bl_label = "Group Layers"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return active_layer(context.active_object) is not None

    def execute(self, context):
        obj = context.active_object
        uids = set(chosen_layers(obj))
        group = obj.tl_groups.add()
        group.uid = "G" + uuid.uuid4().hex[:8]
        numbers = {g.name for g in obj.tl_groups}
        number = 1
        while f"Group {number}" in numbers:
            number += 1
        group.name = f"Group {number}"
        uid = group.uid
        for layer in obj.tl_layers:
            if layer.uid in uids:
                layer.group = uid
        obj.tl_active = -1
        tidy_groups(obj)
        obj.tl_active_group = uid
        sync(obj)
        redraw_views()
        return {'FINISHED'}


class TEXLAYERS_OT_ungroup(Operator):
    """Dissolve the selected group, or take the selected layers out of their group"""
    bl_idname = "texlayers.ungroup"
    bl_label = "Ungroup"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        layer = active_layer(obj)
        return selected_group(obj) is not None or bool(layer and layer.group)

    def execute(self, context):
        obj = context.active_object
        group = selected_group(obj)
        uids = set(chosen_layers(obj))
        for layer in obj.tl_layers:
            if (group and layer.group == group.uid) or layer.uid in uids:
                layer.group = ""
        tidy_groups(obj)
        sync(obj)
        redraw_views()
        return {'FINISHED'}


def move_layers(obj, target):
    """Move the selected layers into the group with uid `target`, "" for none."""
    chosen = set(chosen_layers(obj))
    moving = [layer.uid for layer in obj.tl_layers
              if layer.uid in chosen and layer.group != target]
    if not moving:
        return False
    for layer in obj.tl_layers:
        if layer.uid in moving:
            layer.group = target
    tidy_groups(obj, joining=moving)
    group = next((g for g in obj.tl_groups if g.uid == target), None)
    if group:
        group.expanded = True
    sync(obj)
    redraw_views()
    return True


_group_choices = []   # Blender needs these strings to stay alive


def group_choices(self, context):
    obj = context.active_object
    _group_choices[:] = [("NONE", "None", "")] + [(g.uid, g.name, "") for g in obj.tl_groups]
    return _group_choices


class TEXLAYERS_OT_move_to_group(Operator):
    """Move the selected layers into another group"""
    bl_idname = "texlayers.move_to_group"
    bl_label = "Move to Group"
    bl_options = {'REGISTER', 'UNDO'}

    group: EnumProperty(name="Group", items=group_choices)

    @classmethod
    def poll(cls, context):
        return active_layer(context.active_object) is not None

    def execute(self, context):
        target = "" if self.group == "NONE" else self.group
        moved_any = move_layers(context.active_object, target)
        return {'FINISHED'} if moved_any else {'CANCELLED'}


class TEXLAYERS_OT_rename(Operator):
    """Rename the layer"""
    bl_idname = "texlayers.rename"
    bl_label = "Rename Layer"
    bl_options = {'REGISTER', 'UNDO'}

    index: IntProperty(options={'HIDDEN'})
    new_name: StringProperty(name="Name")

    def invoke(self, context, event):
        self.new_name = context.active_object.tl_layers[self.index].name
        return context.window_manager.invoke_props_dialog(self, width=260)

    def draw(self, context):
        column = self.layout.column()
        column.activate_init = True  # start typing straight away
        column.prop(self, "new_name", text="")

    def execute(self, context):
        obj = context.active_object
        if not (obj and 0 <= self.index < len(obj.tl_layers) and self.new_name):
            return {'CANCELLED'}
        obj.tl_layers[self.index].name = self.new_name
        redraw_views()
        return {'FINISHED'}


def open_layer_menu(context, event):
    """Select the layer under the mouse on the active mesh and open its menu."""
    obj = selected_mesh(context)
    if (obj and context.mode == 'OBJECT' and context.region_data is not None
            and _crop is None and len(obj.tl_layers) and area_shows_tab(context.area)):
        ray = view_ray(context.region, context.region_data,
                       (event.mouse_region_x, event.mouse_region_y))
        hit = scene_raycast(context, *ray)
        if hit and hit[0] == obj:
            index = layer_at_surface_point(obj, hit[1])
            if index is not None:
                select_only(context, 'LAYER')
                # Right-clicking part of a multi-selection keeps it.
                if obj.tl_layers[index].uid not in chosen_layers(obj):
                    for other in obj.tl_layers:
                        other.picked = False
                obj.tl_active = index
                obj.tl_active_group = ""
                redraw_views()
                bpy.ops.wm.call_menu(name="TEXLAYERS_MT_layer")
                return True
    return False


class TEXLAYERS_OT_deselect(Operator):
    """Clear the selection"""
    bl_idname = "texlayers.deselect"
    bl_label = "Deselect"
    bl_options = {'UNDO'}

    target: EnumProperty(default='ALL', options={'HIDDEN', 'SKIP_SAVE'}, items=[
        ('ALL', "All", ""), ('LAYER', "Layer", ""), ('TEXTURE', "Texture", ""),
        ('MATERIAL', "Material", "")])

    def invoke(self, context, event):
        # One handler for right-click: a layer gets its menu, anywhere else deselects.
        if self.target == 'ALL' and open_layer_menu(context, event):
            return {'CANCELLED'}  # the click is used up; no undo step
        # With nothing selected, let right-click open Blender's own menu.
        return {'FINISHED'} if self.execute(context) == {'FINISHED'} else {'PASS_THROUGH'}

    def execute(self, context):
        changed = False
        obj = context.active_object
        if self.target in {'ALL', 'LAYER'} and (active_layer(obj) is not None
                                                or selected_group(obj) is not None):
            obj.tl_active = -1
            obj.tl_active_group = ""
            changed = True
        s = context.scene.tl_settings
        for kind, _, _ in KINDS:
            if self.target in {'ALL', kind} and clear_list_selection(s, kind):
                changed = True
        if not changed:
            return {'CANCELLED'}
        redraw_views()
        return {'FINISHED'}


class LayerOrGroupOperator:
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return active_layer(obj) is not None or selected_group(obj) is not None


class TEXLAYERS_OT_remove(LayerOrGroupOperator, Operator):
    """Delete the selected layers, or the selected group with everything in it"""
    bl_idname = "texlayers.remove"
    bl_label = "Delete Layer"

    def execute(self, context):
        obj = context.active_object
        group = selected_group(obj)
        uids = set(chosen_layers(obj))
        if group:
            uids = {layer.uid for layer in obj.tl_layers if layer.group == group.uid}
        first = obj.tl_active
        obj.tl_active = -1
        for i in reversed(range(len(obj.tl_layers))):
            if obj.tl_layers[i].uid in uids:
                obj.tl_layers.remove(i)
        tidy_groups(obj)
        if not group:  # carry on with the layer that took its place
            obj.tl_active = max(0, min(first, len(obj.tl_layers) - 1))
        sync(obj)
        redraw_views()
        return {'FINISHED'}


class TEXLAYERS_OT_reorder(LayerOrGroupOperator, Operator):
    """Move the layer or group up or down the stack"""
    bl_idname = "texlayers.reorder"
    bl_label = "Reorder Layer"

    step: IntProperty(default=-1)

    def execute(self, context):
        obj = context.active_object
        layers = obj.tl_layers
        groups = [layer.group for layer in layers]
        group = selected_group(obj)
        if group:  # the whole block swaps places with its neighbour
            first = groups.index(group.uid)
            size = groups.count(group.uid)
            beside = first - 1 if self.step < 0 else first + size
            if not 0 <= beside < len(layers):
                return {'CANCELLED'}
            other = groups.count(groups[beside]) if groups[beside] else 1
            for k in range(other):
                if self.step < 0:
                    layers.move(first - other, first + size - 1)
                else:
                    layers.move(first + size + k, first + k)
        else:
            index = obj.tl_active
            own = groups[index]
            new = index + self.step
            if not 0 <= new < len(layers):
                return {'CANCELLED'}
            if own and groups[new] != own:
                return {'CANCELLED'}  # stays inside its group
            if not own and groups[new]:  # step over a whole group
                new = index + self.step * groups.count(groups[new])
            layers.move(index, new)
            obj.tl_active = new
        sync(obj)
        redraw_views()
        return {'FINISHED'}


class TEXLAYERS_OT_duplicate(LayerOperator, Operator):
    """Copy the selected layer"""
    bl_idname = "texlayers.duplicate"
    bl_label = "Duplicate Layer"

    def execute(self, context):
        obj = context.active_object
        index = obj.tl_active
        with suspended():
            new = obj.tl_layers.add()
            src = obj.tl_layers[index]  # fetch after add(): the collection may have moved
            for key in ("group", "kind", "mapping", "image", "material", "tile", "tile_x", "tile_y", "offset_x",
                        "offset_y", "rotation", "visible", "blend", "opacity", "flip_x", "flip_y", "crop"):
                setattr(new, key, getattr(src, key))
            new.uid = "L" + uuid.uuid4().hex[:8]
            new.name = src.name + " copy"
            shape = layer_shape(src)
            shape.quad += (shape.quad[2] - shape.quad[0]) * 0.1
            shape.welds = None
            write_shape(new, shape)
            bind_layer_anchor(obj, new)
            obj.tl_layers.move(len(obj.tl_layers) - 1, index)
            obj.tl_active = index
        sync(obj)
        redraw_views()
        return {'FINISHED'}


# ---------------------------------------------------------------------------
# Right-click menus on the list rows
# ---------------------------------------------------------------------------

# The button that was right-clicked -> what kind of row it is.
ROW_BUTTONS = {"TEXLAYERS_OT_select_item": 'ENTRY', "TEXLAYERS_OT_select_folder": 'FOLDER',
               "TEXLAYERS_OT_deselect": 'SPACE', "TEXLAYERS_OT_select": 'LAYER',
               "TEXLAYERS_OT_select_group": 'GROUP'}


class TEXLAYERS_OT_row_action(Operator):
    """Do this to the row that was right-clicked, or to the selection it is part of"""
    bl_idname = "texlayers.row_action"
    bl_label = "Stampify Menu"
    bl_options = {'UNDO', 'INTERNAL'}

    row: EnumProperty(items=[(k, k.title(), "") for k in ROW_BUTTONS.values()],
                      options={'HIDDEN', 'SKIP_SAVE'})
    action: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    kind: EnumProperty(items=KINDS, options={'HIDDEN', 'SKIP_SAVE'})
    index: IntProperty(options={'HIDDEN', 'SKIP_SAVE'})
    uid: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})     # folder or group clicked
    target: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})  # group to move layers into

    def select(self, context):
        """Select the clicked row, keeping a multi-selection it belongs to."""
        s = context.scene.tl_settings
        obj = context.active_object
        if self.row in {'ENTRY', 'FOLDER'}:
            select_only(context, self.kind)
        elif self.row in {'LAYER', 'GROUP'}:
            select_only(context, 'LAYER')
        if self.row == 'ENTRY':
            items, index_name, _ = library_of(s, self.kind)
            if not 0 <= self.index < len(items):
                return False
            if self.index not in chosen_entries(s, self.kind):
                for item in items:
                    item.picked = False
            setattr(s, folders_of(s, self.kind)[1], "")
            setattr(s, index_name, self.index)
            if self.action in {'IMPORT', 'IMPORT_FOLDER', 'ADD_MATERIAL'}:
                folder = items[self.index].folder  # import next to the clicked file
                clear_list_selection(s, self.kind)
                setattr(s, folders_of(s, self.kind)[1], folder)
        elif self.row == 'FOLDER':
            if not any(f.uid == self.uid for f in folders_of(s, self.kind)[0]):
                return False
            clear_list_selection(s, self.kind)
            setattr(s, folders_of(s, self.kind)[1], self.uid)
        elif self.row == 'SPACE':
            clear_list_selection(s, self.kind)
        elif self.row == 'LAYER':
            if obj is None or not 0 <= self.index < len(obj.tl_layers):
                return False
            if obj.tl_layers[self.index].uid not in chosen_layers(obj):
                for other in obj.tl_layers:
                    other.picked = False
            obj.tl_active = self.index
        elif self.row == 'GROUP':
            if obj is None or not any(g.uid == self.uid for g in obj.tl_groups):
                return False
            obj.tl_active = -1
            obj.tl_active_group = self.uid
        return True

    def execute(self, context):
        if not self.select(context):
            return {'CANCELLED'}
        ops, ask = bpy.ops.texlayers, 'INVOKE_DEFAULT'
        layers = self.row in {'LAYER', 'GROUP'}
        action = self.action
        if action == 'APPLY':
            ops.place(ask, kind=self.kind)
        elif action == 'IMPORT':
            ops.import_images(ask)
        elif action == 'IMPORT_FOLDER':
            ops.import_folder(ask)
        elif action == 'ADD_MATERIAL':
            ops.add_material(ask)
        elif action == 'REMOVE':
            ops.library_remove(kind=self.kind)
        elif action == 'GROUP':
            if layers:
                ops.group_layers()
            else:
                ops.new_folder(kind=self.kind)
        elif action == 'UNGROUP':
            if layers:
                ops.ungroup()
            else:
                ops.ungroup_entries(kind=self.kind)
        elif action in {'UP', 'DOWN'}:
            step = -1 if action == 'UP' else 1
            if ops.reorder.poll():
                ops.reorder(step=step)
        elif action == 'MOVE':
            move_layers(context.active_object, self.target)
        elif action == 'EDIT_MATERIAL':
            # The layer's own material is the imported one, not a copy of it.
            layer = active_layer(context.active_object)
            if layer and layer.material:
                ops.edit_nodes(material=layer.material.name)
        elif action == 'CROP':
            ops.crop(ask)
        elif action == 'RESET_CROP':
            ops.reset_crop()
        elif action == 'DUPLICATE':
            ops.duplicate()
        elif action == 'DELETE':
            ops.remove()
        redraw_views()
        return {'FINISHED'}


def row_item(layout, row, action, text, icon='NONE', enabled=True, **properties):
    line = layout.row()
    line.enabled = enabled
    op = line.operator("texlayers.row_action", text=text, icon=icon)
    op.row, op.action = row, action
    for name, value in properties.items():
        setattr(op, name, value)


def import_items(layout, row, kind, **properties):
    if kind == 'MATERIAL':
        row_item(layout, row, 'ADD_MATERIAL', "Add Project Material", 'ADD',
                 kind=kind, **properties)
    else:
        row_item(layout, row, 'IMPORT', "Import Textures", 'ADD', kind=kind, **properties)
        row_item(layout, row, 'IMPORT_FOLDER', "Import Folder", 'NEWFOLDER',
                 kind=kind, **properties)


def rename_item(layout, idname, **properties):
    op = layout.operator(idname, text="Rename", icon='GREASEPENCIL')
    for name, value in properties.items():
        setattr(op, name, value)


def library_menu(layout, context, row, button):
    """Menu of a texture or material, of one of their folders, or of the blank space."""
    s = context.scene.tl_settings
    kind = button.target if row == 'SPACE' else button.kind
    if kind not in {'TEXTURE', 'MATERIAL'}:
        return
    items = library_of(s, kind)[0]
    layout.separator()
    if row == 'ENTRY':
        index = button.index
        if not 0 <= index < len(items):
            return
        chosen = chosen_entries(s, kind)
        targets = chosen if index in chosen else [index]
        several = len(targets) > 1
        word = "materials" if kind == 'MATERIAL' else "textures"
        layout.label(text=f"{len(targets)} {word}" if several else entry_name(kind, items[index]))
        source = items[index].material if kind == 'MATERIAL' else items[index].image
        props = {'kind': kind, 'index': index}
        row_item(layout, row, 'APPLY', "Add to Mesh", 'EYEDROPPER', source is not None, **props)
        if not several:
            rename_item(layout, "texlayers.rename_item", kind=kind, index=index)
        row_item(layout, row, 'GROUP', "Group", 'GROUP', **props)
        row_item(layout, row, 'UNGROUP', "Ungroup", 'UNLINKED',
                 any(items[i].folder for i in targets), **props)
        row_item(layout, row, 'REMOVE', "Remove From List", 'TRASH', **props)
        layout.separator()
        import_items(layout, row, kind, index=index)
    elif row == 'FOLDER':
        folder = next((f for f in folders_of(s, kind)[0] if f.uid == button.uid), None)
        if folder is None:
            return
        layout.label(text=folder.name)
        rename_item(layout, "texlayers.rename_item", kind=kind, folder=folder.uid)
        props = {'kind': kind, 'uid': folder.uid}
        row_item(layout, row, 'GROUP', "New Group Inside", 'GROUP', **props)
        row_item(layout, row, 'UNGROUP', "Ungroup", 'UNLINKED', **props)
        row_item(layout, row, 'REMOVE', "Remove Group and Contents", 'TRASH', **props)
        layout.separator()
        import_items(layout, row, kind, uid=folder.uid)
    elif row == 'SPACE':
        import_items(layout, row, kind)
        row_item(layout, row, 'GROUP', "New Empty Group", 'GROUP', kind=kind)


def layer_menu(layout, context, row, button):
    """Menu of a layer or of a layer group."""
    obj = context.active_object
    if obj is None or obj.type != 'MESH':
        return
    layout.separator()
    if row == 'LAYER':
        index = button.index
        if not 0 <= index < len(obj.tl_layers):
            return
        layer = obj.tl_layers[index]
        chosen = chosen_layers(obj)
        uids = set(chosen) if layer.uid in chosen else {layer.uid}
        several = len(uids) > 1
        props = {'index': index}
        layout.label(text=f"{len(uids)} layers" if several else layer.name)
        if not several:
            if layer.kind == 'MATERIAL' and layer.material:
                row_item(layout, row, 'EDIT_MATERIAL', "Edit Material", 'NODETREE', **props)
            usable = layer.wrapped and drawable(layer) and context.mode == 'OBJECT'
            row_item(layout, row, 'CROP', "Crop", 'SELECT_SET', usable, **props)
            if tuple(layer.crop) != FULL_CROP:
                row_item(layout, row, 'RESET_CROP', "Reset Crop", 'LOOP_BACK', usable, **props)
            rename_item(layout, "texlayers.rename", index=index)
            row_item(layout, row, 'DUPLICATE', "Duplicate", 'DUPLICATE', **props)
            row_item(layout, row, 'UP', "Move Up", 'TRIA_UP', **props)
            row_item(layout, row, 'DOWN', "Move Down", 'TRIA_DOWN', **props)
            layout.separator()
        row_item(layout, row, 'GROUP', "Group", 'GROUP', **props)
        row_item(layout, row, 'UNGROUP', "Ungroup", 'UNLINKED',
                 any(other.group for other in obj.tl_layers if other.uid in uids), **props)
        if len(obj.tl_groups):
            layout.context_pointer_set("tl_row_layer", layer)
            layout.menu("TEXLAYERS_MT_move_to", icon='FORWARD')
        layout.separator()
        row_item(layout, row, 'DELETE', "Delete", 'TRASH', **props)
    else:
        group = next((g for g in obj.tl_groups if g.uid == button.uid), None)
        if group is None:
            return
        props = {'uid': group.uid}
        layout.label(text=group.name)
        rename_item(layout, "texlayers.rename_group", uid=group.uid)
        row_item(layout, row, 'UP', "Move Up", 'TRIA_UP', **props)
        row_item(layout, row, 'DOWN', "Move Down", 'TRIA_DOWN', **props)
        row_item(layout, row, 'UNGROUP', "Ungroup", 'UNLINKED', **props)
        layout.separator()
        row_item(layout, row, 'DELETE', "Delete Group and Layers", 'TRASH', **props)


def draw_row_menu(self, context):
    """Adds our actions to Blender's right-click menu when it is opened on a row."""
    button = getattr(context, "button_operator", None)
    if button is None:
        return
    row = ROW_BUTTONS.get(button.bl_rna.identifier)
    if row in {'LAYER', 'GROUP'}:
        layer_menu(self.layout, context, row, button)
    elif row:
        library_menu(self.layout, context, row, button)


class TEXLAYERS_MT_layer(Menu):
    """The layer list's right-click menu, opened from the 3D viewport."""
    bl_idname = "TEXLAYERS_MT_layer"
    bl_label = "Layer"

    def draw(self, context):
        obj = context.active_object
        if active_layer(obj) is not None:
            layer_menu(self.layout, context, 'LAYER', SimpleNamespace(index=obj.tl_active))


class TEXLAYERS_MT_move_to(Menu):
    bl_idname = "TEXLAYERS_MT_move_to"
    bl_label = "Move to Group"

    def draw(self, context):
        obj = context.active_object
        layer = getattr(context, "tl_row_layer", None)
        index = next((i for i, other in enumerate(obj.tl_layers)
                      if layer is not None and other.uid == layer.uid), None)
        if index is None:
            return
        for uid, name in [("", "None")] + [(g.uid, g.name) for g in obj.tl_groups]:
            row_item(self.layout, 'LAYER', 'MOVE', name, index=index, target=uid)


# ---------------------------------------------------------------------------
# Baking
# ---------------------------------------------------------------------------

def uvs_unusable(mesh, name):
    """True if a UV map leaves the 0-1 square or clearly overlaps itself."""
    mesh.calc_loop_triangles()
    data = mesh.uv_layers[name].uv
    uv = np.empty(len(data) * 2, np.float32)
    data.foreach_get("vector", uv)
    uv = uv.reshape(-1, 2)
    if len(uv) == 0 or uv.min() < -0.001 or uv.max() > 1.001:
        return True
    loops = np.empty(len(mesh.loop_triangles) * 3, np.int32)
    mesh.loop_triangles.foreach_get("loops", loops)
    t = uv[loops].reshape(-1, 3, 2)
    a, b = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    area = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() / 2
    return area < 1e-8 or area > 1.001


def bake_uv_map(context, obj):
    """Name of the UV map to bake into, unwrapping a new one when needed."""
    mesh = obj.data
    render = next((l.name for l in mesh.uv_layers if l.active_render), None)
    if render and not uvs_unusable(mesh, render):
        return render
    for layer in mesh.uv_layers:  # reuse an earlier bake unwrap so older bakes stay valid
        if layer.name.startswith(BAKE_UV) and not uvs_unusable(mesh, layer.name):
            return layer.name
    previous = mesh.uv_layers.active.name if mesh.uv_layers.active else None
    layer = mesh.uv_layers.new(name=BAKE_UV, do_init=False)
    if layer is None:
        raise RuntimeError("The mesh already has the maximum number of UV maps")
    name = layer.name
    mesh.uv_layers.active = mesh.uv_layers[name]
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.reveal()
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.smart_project(island_margin=0.005)
    bpy.ops.object.mode_set(mode='OBJECT')
    if previous:
        mesh.uv_layers.active = mesh.uv_layers[previous]
    return name


def run_bake(context, obj, images, uv_name):
    """Bake each channel of the layered material into its image."""
    scene = context.scene
    old_engine = scene.render.engine
    old_selected = list(context.selected_objects)
    old_hide_render = obj.hide_render
    try:
        for other in old_selected:
            other.select_set(False)
        obj.hide_render = False
        obj.select_set(True)
        context.view_layer.objects.active = obj
        scene.render.engine = 'CYCLES'
        old_samples = scene.cycles.samples
        scene.cycles.samples = 1
        try:
            for name, image in images.items():
                bake_channel(obj, name, image, uv_name)
        finally:
            scene.cycles.samples = old_samples
    finally:
        obj.hide_render = old_hide_render
        scene.render.engine = old_engine
        for other in old_selected:
            other.select_set(True)


def bake_channel(obj, name, image, uv_name):
    temp = []
    try:
        for mat in object_materials(obj):
            tree = mat.node_tree
            out = output_node(tree)
            source = out.inputs['Surface'].links[0].from_socket
            target = tree.nodes.new('ShaderNodeTexImage')
            target.image = image
            added = [target]
            temp.append((tree, out, source, added, tree.nodes.active))
            if name != "Normal":  # Blender's normal bake reads the shader itself
                emit = tree.nodes.new('ShaderNodeEmission')
                added.append(emit)
                tree.links.new(tree.nodes.get(STACK_NODE).outputs[name], emit.inputs['Color'])
                tree.links.new(emit.outputs[0], out.inputs['Surface'])
            for node in tree.nodes:
                node.select = False
            target.select = True
            tree.nodes.active = target
        result = bpy.ops.object.bake(
            type='NORMAL' if name == "Normal" else 'EMIT', uv_layer=uv_name, use_clear=True,
            target='IMAGE_TEXTURES', save_mode='INTERNAL', use_selected_to_active=False,
            margin=max(4, max(image.size) // 128))
        if 'FINISHED' not in result:
            raise RuntimeError("Blender did not finish the bake")
    finally:
        for tree, out, source, added, active in temp:
            tree.links.new(source, out.inputs['Surface'])
            for node in added:
                tree.nodes.remove(node)
            tree.nodes.active = active


def use_baked(mat, images, uv_name, default_uv, bake_id):
    """Plug the baked maps into the material, remembering what was there."""
    tree = mat.node_tree
    target = color_input(mat)
    owner = target.node
    stack = tree.nodes.get(STACK_NODE)
    record = {"id": bake_id, "nodes": [], "channels": []}
    uv = None
    if uv_name != default_uv:
        uv = tree.nodes.new('ShaderNodeUVMap')
        uv.uv_map = uv_name
        uv.location = stack.location.x - 520, stack.location.y + 300
        record["nodes"].append(uv.name)
    pending = []
    for row, (name, image) in enumerate(images.items()):
        in_name = "Base Color" if name == "Color" else name
        socket = target if name == "Color" else owner.inputs[in_name]
        inp = stack.inputs[in_name]
        source = None
        if inp.is_linked and not inp.links[0].from_node.name.startswith(GEOMETRY_NODE):
            source = [inp.links[0].from_node.name, inp.links[0].from_socket.identifier]
        value = None
        if name == "Color":
            value = list(inp.default_value)
        elif name != "Normal":
            value = inp.default_value
        record["channels"].append([in_name, source, value])
        tex = tree.nodes.new('ShaderNodeTexImage')
        tex.name = tex.label = f"TL_Baked_{bake_id}_{name}"
        tex.image = image
        tex.location = stack.location.x - 300, stack.location.y + 300 - row * 280
        record["nodes"].append(tex.name)
        if uv:
            tree.links.new(uv.outputs[0], tex.inputs['Vector'])
        output = tex.outputs['Color']
        if name == "Normal":
            normal_map = tree.nodes.new('ShaderNodeNormalMap')
            normal_map.uv_map = uv_name
            normal_map.location = tex.location.x + 260, tex.location.y - 60
            tree.links.new(output, normal_map.inputs['Color'])
            record["nodes"].append(normal_map.name)
            output = normal_map.outputs[0]
        pending.append((output, socket))
    remove_stack(mat)
    for output, socket in pending:
        tree.links.new(output, socket)
    history = json.loads(mat.get("tl_history", "[]"))
    history.append(record)
    mat["tl_history"] = json.dumps(history)


def restore_material(mat, bake_id):
    history = json.loads(mat.get("tl_history", "[]"))
    if not history or history[-1]["id"] != bake_id:
        return
    record = history.pop()
    remove_stack(mat)
    tree = mat.node_tree
    target = color_input(mat)
    owner = target.node
    # Bakes made by earlier versions only stored the colour channel.
    channels = record.get("channels") or [["Base Color", record["src"], record["color"]]]
    for in_name, source, value in channels:
        socket = target if in_name == "Base Color" else owner.inputs[in_name]
        for link in list(socket.links):
            tree.links.remove(link)
        if value is not None:
            socket.default_value = value
        if source:
            node = tree.nodes.get(source[0])
            if node:
                tree.links.new(socket_by_id(node.outputs, source[1]), socket)
    for name in record.get("nodes") or [record["tex"], record["uv"]]:
        node = tree.nodes.get(name) if name else None
        if node:
            tree.nodes.remove(node)
    mat["tl_history"] = json.dumps(history)


class TEXLAYERS_OT_bake(Operator):
    """Flatten all visible layers into images and plug them into the material"""
    bl_idname = "texlayers.bake"
    bl_label = "Bake Layers to Material"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return bool(obj and obj.type == 'MESH' and any(drawable(l) for l in obj.tl_layers))

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.tl_settings
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        context.window.cursor_set('WAIT') if context.window else None
        images = {}
        try:
            sync(obj)
            targets = [color_input(m) for m in object_materials(obj)]
            if any(t is None for t in targets):
                raise RuntimeError("A material has no colour input to bake into")
            if not obj.visible_get():
                raise RuntimeError("The object is hidden")
            obj.select_set(True)
            default_uv = next((l.name for l in obj.data.uv_layers if l.active_render), None)
            uv_name = bake_uv_map(context, obj)
            if settings.resolution == 'CUSTOM':
                width, height = settings.width, settings.height
            else:
                width = height = int(settings.resolution)
            wanted = [("Color", "baked")]
            if (any(drawable(l) and l.kind == 'MATERIAL' for l in obj.tl_layers)
                    and all(t.node.type == 'BSDF_PRINCIPLED' for t in targets)):
                wanted += [("Roughness", "rough"), ("Metallic", "metal"), ("Normal", "normal")]
            for name, suffix in wanted:
                image = bpy.data.images.new(f"{obj.name}_{suffix}", width, height, alpha=False)
                if name != "Color":
                    image.colorspace_settings.name = 'Non-Color'
                images[name] = image
            run_bake(context, obj, images, uv_name)
            for image in images.values():
                image.pack()
        except RuntimeError as exc:
            for image in images.values():
                bpy.data.images.remove(image)
            self.report({'ERROR'}, f"Bake failed: {exc}")
            return {'CANCELLED'}
        finally:
            context.window.cursor_set('DEFAULT') if context.window else None

        obj.tl_bake_id += 1
        # A mesh that had no UVs at all gets the new map as its render map automatically.
        default_uv = default_uv or uv_name
        for mat in object_materials(obj):
            use_baked(mat, images, uv_name, default_uv, obj.tl_bake_id)
        with suspended():
            for layer in obj.tl_layers:
                if drawable(layer):
                    layer.visible = False
                    layer.bake_id = obj.tl_bake_id
        sync(obj)
        obj.data.uv_layers.active = obj.data.uv_layers[uv_name]
        for mat in object_materials(obj):
            mat.node_tree.nodes.active = mat.node_tree.nodes[f"TL_Baked_{obj.tl_bake_id}_Color"]
        redraw_views()
        self.report({'INFO'}, f"Baked {len(images)} map(s) using UV map '{uv_name}'")
        return {'FINISHED'}


class TEXLAYERS_OT_unbake(Operator):
    """Remove the last baked texture and bring its layers back for editing"""
    bl_idname = "texlayers.unbake"
    bl_label = "Undo Last Bake"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return bool(obj and obj.type == 'MESH' and obj.tl_bake_id > 0)

    def execute(self, context):
        obj = context.active_object
        ensure_materials(obj)
        for mat in object_materials(obj):
            restore_material(mat, obj.tl_bake_id)
        with suspended():
            for layer in obj.tl_layers:
                if layer.bake_id == obj.tl_bake_id:
                    layer.visible = True
                    layer.bake_id = 0
        obj.tl_bake_id -= 1
        sync(obj)
        redraw_views()
        return {'FINISHED'}


# ---------------------------------------------------------------------------
# Viewport handles and outline
# ---------------------------------------------------------------------------

_outline_cache = {}


def selected_mesh(context):
    obj = context.active_object
    return obj if obj and obj.type == 'MESH' and obj.select_get() else None


def handle_target(context):
    if _processing or _crop is not None:  # cropping draws its own red handles
        return None
    obj = selected_mesh(context)
    if not obj or context.mode != 'OBJECT':
        return None
    layer = active_layer(obj)
    if layer is None or not layer.wrapped or not drawable(layer) or not obj.visible_get():
        return None
    return obj, layer


def join_steps(sides):
    """Run the outline down the side of each hole or step, so that it stays unbroken."""
    for number, segments in enumerate(sides):
        after = sides[(number + 1) % len(sides)]
        following = segments[1:] + after[:1]
        joined = []
        for index, segment in enumerate(segments):
            joined.append(segment)
            if index < len(following):
                end, start = segment[1], following[index][0]
                if (start - end).length > 1e-5:
                    joined.append((end, start))
        segments[:] = joined


def display_of(context, obj, layer, shape=None):
    """World-space corner/move handles and complete, fold-spanning edge lines."""
    shape = shape or shape_of(layer)
    key = (obj.name, layer.uid, shape.key(), shape.quad.tobytes(), shape.welds, len(obj.modifiers),
           tuple(v for row in obj.matrix_world for v in row))
    cached = _outline_cache.get(key)
    if cached is not None:
        return cached
    chart = chart_of(obj, shape)
    if not len(chart.used):
        return None
    mw = obj.matrix_world
    evaluated = obj.evaluated_get(context.evaluated_depsgraph_get()) if obj.modifiers else None

    def world(local):
        if evaluated:
            found, location, _, _ = evaluated.closest_point_on_mesh(local)
            if found:
                local = location
        return mw @ local

    q = shape.quad
    flat = list(q) + [q.mean(0)]
    handles = [world(chart.to_surface(point)) for point in flat]
    sides = []

    for side in range(4):
        a, b = q[side], q[(side + 1) % 4]
        # Subdivide only for drawing so the line follows the mesh through folds.
        # The hit target and drag operation still represent this entire side.
        render_cuts = sorted({0.0, 1.0,
                              *(round(float(t), 7) for t in chart.crossings(a, b)),
                              *(k / 16 for k in range(1, 16))})
        segments = []
        for t0, t1 in zip(render_cuts, render_cuts[1:]):
            if t1 - t0 < 1e-5:
                continue
            p0, p1 = a + (b - a) * t0, a + (b - a) * t1
            triangle, _, where = chart.probe((p0 + p1) / 2)
            if where == 'gap':  # keep the outline on the torn edge
                ends = chart.to_surface(p0), chart.to_surface(p1)
            else:
                ends = chart.extrapolate(triangle, p0), chart.extrapolate(triangle, p1)
            segments.append((world(ends[0]), world(ends[1])))
        sides.append(segments)

    if chart.projected:
        join_steps(sides)
    result = (handles, sides)
    if len(_outline_cache) > 8:
        _outline_cache.clear()
    _outline_cache[key] = result
    return result

_lit = {}  # region pointer -> handle under the mouse there


def light(context, handle, on):
    key = context.region.as_pointer()
    if on:
        _lit[key] = handle
    elif _lit.get(key) == handle:
        del _lit[key]


def draw_outline():
    context = bpy.context
    target = handle_target(context)
    if not target or not context.space_data.overlay.show_overlays:
        return
    shown = display_of(context, *target)
    if not shown:
        return
    region, rv3d = context.region, context.region_data
    dots = [view3d_utils.location_3d_to_region_2d(region, rv3d, p) for p in shown[0][:4]]
    draw_handles(context, screen_lines(region, rv3d, shown[1]), dots, HANDLE_BLUE,
                 _lit.get(region.as_pointer()))


def near_edge(context, edge, location):
    """Is the mouse on the complete side of the outline, away from corner dots?"""
    target = handle_target(context)
    shown = display_of(context, *target) if target else None
    if not shown or edge < 0 or edge >= 4:
        return False
    handles, sides = shown
    region, rv3d = context.region, context.region_data
    scale = context.preferences.system.ui_scale
    mouse = Vector(location)

    def on_screen(point):
        return view3d_utils.location_3d_to_region_2d(region, rv3d, point)

    for point in handles[:4]:
        screen = on_screen(point)
        if screen and (screen - mouse).length < 15 * scale:
            return False
    for start, end in sides[edge]:
        a, b = on_screen(start), on_screen(end)
        if a is None or b is None:
            continue
        delta = b - a
        length = delta.length_squared
        t = min(1.0, max(0.0, (mouse - a).dot(delta) / length)) if length else 0.0
        if (a.lerp(b, t) - mouse).length <= 9 * scale:
            return True
    return False


class TEXLAYERS_GT_corner(Gizmo):
    """Hit target of one corner dot; `draw_outline` does the drawing."""
    bl_idname = "TEXLAYERS_GT_corner"
    __slots__ = ("corner",)

    def test_select(self, context, location):
        target = handle_target(context)
        shown = display_of(context, *target) if target else None
        if not shown:
            return -1
        screen = view3d_utils.location_3d_to_region_2d(
            context.region, context.region_data, shown[0][self.corner])
        reach = 15 * context.preferences.system.ui_scale
        return 0 if screen and (screen - Vector(location)).length < reach else -1

    def draw(self, context):
        light(context, self.corner, self.is_highlight)


class TEXLAYERS_GT_edge(Gizmo):
    """One draggable target for an entire layer side, even across multiple folds."""
    bl_idname = "TEXLAYERS_GT_edge"
    __slots__ = ("edge",)

    def test_select(self, context, location):
        return 0 if near_edge(context, self.edge, location) else -1

    def draw(self, context):
        light(context, EDGE_HANDLE + self.edge, self.is_highlight)

def over_body(context, location):
    """Is the mouse inside the selected layer, away from its corners and sides?"""
    target = handle_target(context)
    shown = display_of(context, *target) if target else None
    if not shown:
        return False
    obj, layer = target
    region, rv3d = context.region, context.region_data
    mouse = Vector(location)
    for point in shown[0][:4]:
        screen = view3d_utils.location_3d_to_region_2d(region, rv3d, point)
        if screen and (screen - mouse).length < 15 * context.preferences.system.ui_scale:
            return False
    if any(near_edge(context, edge, location) for edge in range(4)):
        return False
    hit = scene_raycast(context, *view_ray(region, rv3d, location))
    if not hit or hit[0] != obj:
        return False
    index = layer_at_surface_point(obj, hit[1])
    return index is not None and obj.tl_layers[index].uid == layer.uid


class TEXLAYERS_GT_body(Gizmo):
    """Press and drag anywhere on the layer to move it."""
    bl_idname = "TEXLAYERS_GT_body"

    def test_select(self, context, location):
        return 0 if over_body(context, location) else -1

    def draw(self, context):
        pass


class TEXLAYERS_GGT_handles(GizmoGroup):
    bl_idname = "TEXLAYERS_GGT_handles"
    bl_label = "Texture Layer Handles"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'WINDOW'
    bl_options = {'3D', 'DEPTH_3D', 'PERSISTENT', 'SHOW_MODAL_ALL'}

    @classmethod
    def poll(cls, context):
        return handle_target(context) is not None

    def setup(self, context):
        for i in range(4):
            gz = self.gizmos.new("TEXLAYERS_GT_corner")
            gz.corner = i
            gz.use_draw_modal = True
            gz.target_set_operator("texlayers.drag_handle").handle = i

        # Exactly one invisible hit target per complete side of the quad.
        for edge in range(4):
            gz = self.gizmos.new("TEXLAYERS_GT_edge")
            gz.edge = edge
            gz.use_draw_modal = True
            gz.target_set_operator("texlayers.drag_handle").handle = EDGE_HANDLE + edge

        body = self.gizmos.new("TEXLAYERS_GT_body")
        body.target_set_operator("texlayers.drag_handle").handle = MOVE_HANDLE

    def draw_prepare(self, context):
        target = handle_target(context)
        shown = display_of(context, *target) if target else None
        if not shown:
            for gz in self.gizmos:
                gz.hide = True
            return
        sides = shown[1]
        for index, gz in enumerate(self.gizmos):
            gz.hide = 4 <= index < 8 and (index - 4 >= len(sides) or not sides[index - 4])

# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

class SidebarPanel:
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Stampify"


def tree_row(layout, depth):
    """A full-width row, indented like a file in a folder.

    Fixed-width parts keep their size; the name button takes all the rest, so
    the highlight of a selected row reaches across the list.
    """
    row = layout.row(align=True)
    if depth:
        indent = row.row(align=True)
        indent.alignment = 'LEFT'
        indent.ui_units_x = depth
        for _ in range(depth):
            indent.label(text="", icon='BLANK1')
    return row


def layer_row(layout, depth):
    """(left part, right part) of a row in the layers list."""
    row = layout.row()
    left = tree_row(row, depth)
    right = row.row(align=True)
    right.alignment = 'RIGHT'
    right.ui_units_x = 2  # bake mark and eye; the rest belongs to the name
    return left, right


def draw_tree(layout, settings, kind):
    """The folders and files that are scrolled into view."""
    items = library_of(settings, kind)[0]
    folders, selected_name, scroll_name = folders_of(settings, kind)
    by_uid = {f.uid: f for f in folders}
    marked_folder = getattr(settings, selected_name)
    chosen = set(chosen_entries(settings, kind))
    scale = thumbnail_scale(settings, kind)
    rows, heights = list_layout(settings, kind)
    first, end, furthest = scroll_window(heights, getattr(settings, scroll_name), LIBRARY_HEIGHT)

    def thumbnail(where, i):
        source = items[i].material if kind == 'MATERIAL' else items[i].image
        icon = source_icon(where, source)
        cell = where.column()
        cell.ui_units_x = scale  # as wide as the thumbnail, no wider
        if icon:
            cell.template_icon(icon_value=icon, scale=scale)
        else:
            cell.scale_y = scale
            cell.label(text="", icon='MATERIAL')

    def name_button(where, i):
        marked = i in chosen
        op = where.operator("texlayers.select_item", text=entry_name(kind, items[i]),
                            emboss=marked, depress=marked)
        op.kind, op.index = kind, i

    column = layout.column(align=True)
    for row_data in rows[first:end]:
        if row_data[0] == 'folder':
            _, uid, depth, opened = row_data
            folder = by_uid[uid]
            row = tree_row(column, depth)
            row.prop(folder, "expanded", text="", emboss=False,
                     icon='DOWNARROW_HLT' if opened else 'RIGHTARROW')
            marked = uid == marked_folder
            op = row.operator("texlayers.select_folder", text=folder.name, icon='FILE_FOLDER',
                              emboss=marked, depress=marked)
            op.kind, op.uid = kind, uid
        else:
            _, indices, depth = row_data
            row = tree_row(column, depth + 1)  # past the folder arrows
            thumbnail(row, indices[0])
            name = row.column(align=True)
            name.scale_y = scale
            name_button(name, indices[0])

    # Blank space: clicking it deselects. A scrolled list keeps its height.
    blank = int(LIBRARY_HEIGHT - sum(heights[first:end])) if furthest else max(
        2, int(4 - sum(heights)))
    empty = not len(items) and not len(folders)
    for n in range(max(0, blank)):
        hint = "Right-click to import" if empty and n == 0 else " "
        column.operator("texlayers.deselect", text=hint, emboss=False).target = kind

    if furthest:
        bar = layout.row(align=True)
        for icon, step, usable in (('TRIA_UP', -3, first > 0), ('TRIA_DOWN', 3, first < furthest)):
            button = bar.row(align=True)
            button.enabled = usable
            op = button.operator("texlayers.scroll_list", text="", icon=icon)
            op.kind, op.step = kind, step
        bar.label(text=f"{first + 1}-{end} of {len(rows)} rows")


def draw_library(layout, context, kind):
    """One list of textures or materials: search, size and tree."""
    s = context.scene.tl_settings
    search_name = library_of(s, kind)[2]
    layout.prop(s, search_name, text="", icon='VIEWZOOM')
    layout.prop(s, "material_thumb_size" if kind == 'MATERIAL' else "thumb_size", slider=True)
    draw_tree(layout.box(), s, kind)

    source = selected_source(context.scene, kind)
    icon = source_icon(layout, source) if source else 0
    if icon:
        layout.template_icon(icon_value=icon, scale=6.0)


class TEXLAYERS_PT_images(SidebarPanel, Panel):
    bl_label = "Textures"

    def draw(self, context):
        layout = self.layout
        draw_processing_status(layout)
        if not _processing:
            layout.operator("texlayers.refresh", text="Refresh All", icon='FILE_REFRESH')
        draw_library(layout, context, 'TEXTURE')


class TEXLAYERS_PT_materials(SidebarPanel, Panel):
    bl_label = "Materials"

    def draw(self, context):
        draw_processing_status(self.layout)
        if _swatch_jobs:
            self.layout.label(text="Updating material thumbnail...", icon='SORTTIME')
        draw_library(self.layout, context, 'MATERIAL')


def material_to_edit(context):
    mat = selected_source(context.scene, 'MATERIAL')
    if mat is None:
        layer = active_layer(selected_mesh(context))
        mat = layer.material if layer and layer.kind == 'MATERIAL' else None
    return mat


class TEXLAYERS_PT_edit_material(SidebarPanel, Panel):
    bl_label = "Edit Material"
    bl_parent_id = "TEXLAYERS_PT_materials"

    @classmethod
    def poll(cls, context):
        return material_to_edit(context) is not None

    def draw(self, context):
        layout = self.layout
        draw_processing_status(layout)
        mat = material_to_edit(context)
        layout.prop(mat, "name", text="")
        layout.operator("texlayers.edit_nodes", icon='NODETREE').material = mat.name
        tree = mat.node_tree
        out = output_node(tree) if tree else None
        if out:
            # The same controls as the Material tab's Surface section.
            layout.template_node_view(tree, out, out.inputs['Surface'])


class TEXLAYERS_PT_layers(SidebarPanel, Panel):
    bl_label = "Layers"

    @classmethod
    def poll(cls, context):
        return selected_mesh(context) is not None

    def draw(self, context):
        layout = self.layout
        draw_processing_status(layout)
        obj = context.active_object
        s = context.scene.tl_settings
        rows = layout.box().column(align=True)
        groups = {g.uid: g for g in obj.tl_groups}
        chosen = set(chosen_layers(obj))
        previous = ""
        for index, item in enumerate(obj.tl_layers):
            group = groups.get(item.group)
            if group and item.group != previous:  # the group's own row, above its layers
                head, eye = layer_row(rows, 0)
                head.prop(group, "expanded", text="", emboss=False,
                          icon='DOWNARROW_HLT' if group.expanded else 'RIGHTARROW')
                marked = group.uid == obj.tl_active_group
                head.operator("texlayers.select_group", text=group.name, icon='FILE_FOLDER',
                              emboss=marked, depress=marked).uid = group.uid
                eye.prop(group, "visible", text="", emboss=False,
                          icon='HIDE_OFF' if group.visible else 'HIDE_ON')
            previous = item.group
            if group and not group.expanded:
                continue
            selected = item.uid in chosen
            line, eye = layer_row(rows, 2 if group else 0)
            if group:
                line.active = eye.active = group.visible
            icon = source_icon(layout, source_of(item)) if source_of(item) else 0
            look = {"icon_value": icon} if icon else {"icon": 'MATERIAL'}
            line.operator("texlayers.select", text=item.name, **look,
                          emboss=selected, depress=selected).index = index
            if item.bake_id:
                eye.label(text="", icon='RENDER_STILL')
            eye.prop(item, "visible", text="", emboss=False,
                      icon='HIDE_OFF' if item.visible else 'HIDE_ON')
        # Blank rows: clicking the empty part of the list deselects.
        for _ in range(max(2, 4 - len(obj.tl_layers))):
            rows.operator("texlayers.deselect", text=" ", emboss=False).target = 'LAYER'
        layout.prop(s, "size", text="New Layer Size")
        layout.prop(s, "snap_surface")
        snap_column = layout.column()
        snap_column.enabled = s.snap_surface
        snap_column.prop(s, "snap_verts")
        snap_column.prop(s, "snap_edges")
        preview_box = layout.box()
        preview_box.label(text="Solid View Preview", icon='IMAGE_DATA')
        preview_box.prop(s, "preview_resolution", text="Resolution")

        group = selected_group(obj)
        if group:
            layout.box().prop(group, "name", text="")
            return
        layer = active_layer(obj)
        if not layer:
            return
        box = layout.box()
        box.prop(layer, "name", text="")
        if len(obj.tl_groups):
            current = group_of(layer)
            box.operator_menu_enum("texlayers.move_to_group", "group",
                                   text=f"Group: {current.name if current else 'None'}")
        if layer.kind == 'MATERIAL':
            box.operator("texlayers.set_layer_material", icon='MATERIAL',
                         text=layer.material.name if layer.material else "Choose Material")
        else:
            box.prop(layer, "image", text="")
        box.row(align=True).prop(layer, "mapping", expand=True)
        box.prop(layer, "blend")
        box.prop(layer, "opacity")
        row = box.row(align=True)
        row.prop(layer, "flip_x", toggle=True)
        row.prop(layer, "flip_y", toggle=True)
        if cropping(layer):
            box.label(text="Cropping: Enter applies, Esc cancels", icon='SELECT_SET')
        row = box.row()
        row.enabled = layer.wrapped and not cropping(layer)
        row.prop(layer, "turn")
        box.prop(layer, "tile")
        if layer.tile:
            column = box.column(align=True)
            column.prop(layer, "tile_x")
            column.prop(layer, "tile_y")
            column.prop(layer, "offset_x")
            column.prop(layer, "offset_y")
            column.prop(layer, "rotation")
        hints = box.column(align=True)
        hints.scale_y = 0.7
        hints.label(text="Blue dot: stretch corner")
        hints.label(text="Blue edge: stretch the entire side, including folds")
        hints.label(text="Drag inside the layer: move it")
        hints.label(text="Shift while dragging: precision")
        hints.label(text="Ctrl while dragging: rotate")
        hints.label(text="Right-click the layer (mesh or list): menu")
        hints.label(text="Right-click elsewhere in viewport: deselect")


class TEXLAYERS_PT_bake(SidebarPanel, Panel):
    bl_label = "Bake"

    @classmethod
    def poll(cls, context):
        return selected_mesh(context) is not None

    def draw(self, context):
        layout = self.layout
        draw_processing_status(layout)
        s = context.scene.tl_settings
        layout.prop(s, "resolution")
        if s.resolution == 'CUSTOM':
            size = layout.column(align=True)
            size.prop(s, "width")
            size.prop(s, "height")
        col = layout.column()
        col.scale_y = 1.5
        col.operator("texlayers.bake", icon='RENDER_STILL')
        layout.operator("texlayers.unbake", icon='LOOP_BACK')


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

@persistent
def refresh_previews(_=None):
    cancel_swatches()
    """Prepare legacy layers gradually after loading a file.

    Blender makes list thumbnails itself, in the background, when they are first shown.
    """
    tasks = []
    for obj in bpy.data.objects:
        if obj.type == 'MESH' and len(obj.tl_layers):
            if any(layer.wrapped and not has_valid_anchor_binding(obj, layer) for layer in obj.tl_layers):
                def bind_loaded(obj=obj):
                    if obj.mode != 'OBJECT':
                        return
                    for layer in obj.tl_layers:
                        if layer.wrapped and not has_valid_anchor_binding(obj, layer):
                            bind_layer_anchor(obj, layer)
                tasks.append((f"Binding layer anchors: {obj.name}", bind_loaded))
            if any(not layer.wrapped for layer in obj.tl_layers):
                tasks.append((f"Preparing layers: {obj.name}", lambda obj=obj: sync(obj)))
    queue_processing(tasks)


_had_mesh = False
_had_tab = False
_checked = set()  # objects whose layers match their mesh since its last change
_ticks = 0
_stuck = set()  # (object, layer uid) that could not be bound or wrapped


def needs_binding(obj, layer):
    return (layer.wrapped and (obj.name, layer.uid) not in _stuck
            and not has_valid_anchor_binding(obj, layer))


def bind_missing_anchors(obj):
    for layer in obj.tl_layers:
        if needs_binding(obj, layer) and not bind_layer_anchor(obj, layer):
            _stuck.add((obj.name, layer.uid))


def prepare_layers(obj):
    sync(obj)
    _stuck.update((obj.name, layer.uid) for layer in obj.tl_layers if not layer.wrapped)


def reanchor_layer_after_edit(layer, obj, old_surface, new_co):
    """Carry the layer anchor with its original triangle after Edit Mode transforms."""
    if not len(new_co):
        return False
    space = Vector(layer.space)
    mesh = obj.data

    # Preferred path: persistent face/triangle binding. Unlike the old cache-only
    # approach, this also works after reopening a .blend or switching workspaces.
    if has_valid_anchor_binding(obj, layer):
        vertex_ids = np.asarray(layer.anchor_vertices, dtype=np.int32)
        weights = np.asarray(layer.anchor_weights, dtype=np.float64)
        if (len(vertex_ids) == 3 and np.all(np.isfinite(weights))
                and abs(float(weights.sum())) > 1e-10
                and np.max(vertex_ids) < len(new_co)):
            weights = weights / weights.sum()
            current = new_co[vertex_ids] * np.asarray(space, np.float64)
            a, b, c = (Vector(point) for point in current)
            new_normal = (b - a).cross(c - a)
            old_normal = Vector(layer.anchor_normal)
            if new_normal.length > 1e-10 and old_normal.length > 1e-10:
                new_normal.normalize()
                old_normal.normalize()
                if new_normal.dot(old_normal) < 0.0:
                    new_normal.negate()
                rotation = old_normal.rotation_difference(new_normal)
                right = rotation @ Vector(layer.anchor_right)
                normal = rotation @ Vector(layer.anchor_normal)
                right -= new_normal * right.dot(new_normal)
                if right.length < 1e-9:
                    right = new_normal.orthogonal()
                right.normalize()
                anchor = Vector(weights @ current)
                layer.anchor = over(anchor, space)
                layer.anchor_normal = normal.normalized()
                layer.anchor_right = right
                return True

    # Compatibility fallback for older layers that have no persistent binding.
    if old_surface is None:
        return False
    old_anchor = times(Vector(layer.anchor), space)
    hit = old_surface.nearest(old_anchor)
    if hit is None:
        return False
    location, old_normal, face = hit
    if face >= len(mesh.polygons):
        return False
    old_loop = old_surface.faces[face]
    new_loop = tuple(int(v) for v in mesh.polygons[face].vertices)
    if len(old_loop) != len(new_loop) or set(old_loop) != set(new_loop):
        return False

    best = None
    for tri_index in old_surface.face_tris[face]:
        tri = [Vector(point) for point in old_surface.tri_co[tri_index]]
        on = closest_point_on_tri(location, *tri)
        gap = (on - location).length
        if best is not None and gap >= best[0]:
            continue
        weights = _barycentric_weights(on, *tri)
        if weights is None:
            continue
        vertex_ids = old_surface.tri_verts[tri_index]
        if np.max(vertex_ids) >= len(new_co):
            continue
        best = (gap, weights, vertex_ids)
    if best is None:
        return False

    _, weights, vertex_ids = best
    current = new_co[vertex_ids] * np.asarray(space, np.float64)
    a, b, c = (Vector(point) for point in current)
    new_normal = (b - a).cross(c - a)
    if new_normal.length < 1e-10 or old_normal.length < 1e-10:
        return False
    new_normal.normalize()
    if new_normal.dot(old_normal) < 0.0:
        new_normal.negate()
    rotation = old_normal.rotation_difference(new_normal)
    right = rotation @ Vector(layer.anchor_right)
    normal = rotation @ Vector(layer.anchor_normal)
    right -= new_normal * right.dot(new_normal)
    if right.length < 1e-9:
        right = new_normal.orthogonal()
    right.normalize()
    anchor = Vector(weights @ current)
    layer.anchor = over(anchor, space)
    layer.anchor_normal = normal.normalized()
    layer.anchor_right = right
    # Save a new persistent binding for the next edit.
    layer.anchor_face_index = int(face)
    layer.anchor_vertices = [int(v) for v in vertex_ids]
    layer.anchor_weights = [float(v) for v in weights]
    return True


def relocate_layer(obj, layer, surface):
    """Put a layer whose surface has gone back onto the mesh, straight in or out."""
    space = Vector(layer.space)
    point = times(Vector(layer.anchor), space)
    old = Vector(layer.anchor_normal).normalized()
    found = surface_along(surface, point, old, 2.0 * layer_reach(layer_shape(layer).quad))
    if found:
        location, face = found
    else:
        hit = surface.nearest(point)
        if hit is None:
            return
        location, _, face = hit
    normal = surface.normals[face]
    right = old.rotation_difference(normal) @ Vector(layer.anchor_right)
    right -= normal * right.dot(normal)
    if right.length < 1e-9:
        right = normal.orthogonal()
    layer.anchor = over(location, space)
    layer.anchor_normal = normal
    layer.anchor_right = right.normalized()
    layer.anchor_face_index = int(face)
    bind_layer_anchor(obj, layer, surface, preferred_face=face)


def mesh_marks(mesh):
    """(topology, shape) checksums; they are saved, so they must not vary by session."""
    topology = zlib.crc32(read(mesh.polygons, "loop_start", 1, np.int32).tobytes())
    topology = zlib.crc32(read(mesh.loops, "vertex_index", 1, np.int32).tobytes(), topology)
    shape = zlib.crc32(read(mesh.vertices, "co", 3).tobytes(), topology)
    return str(topology), str(shape)


def geometry_changed(obj):
    """Has the mesh changed since the layers were last placed on it?"""
    if getattr(obj, "library", None):  # linked objects are read-only
        return False
    return obj.get("tl_geometry") != mesh_marks(obj.data)[1]


def follow_geometry(obj):
    """Bring the layers up to date with the mesh as it is now."""
    if (obj is None or obj.type != 'MESH' or obj.mode != 'OBJECT'
            or getattr(obj, "library", None)):
        return
    topology, shape = mesh_marks(obj.data)
    before = obj.get("tl_geometry")
    if before == shape:
        return
    same_topology = obj.get("tl_topology") == topology
    obj["tl_topology"], obj["tl_geometry"] = topology, shape
    invalidate_mesh_geometry(obj.data)
    new_co = read(obj.data.vertices, "co", 3, np.float64)
    for layer in obj.tl_layers:
        if not layer.wrapped:
            continue
        space = Vector(layer.space)
        surface = surface_of(obj, space)
        point = times(Vector(layer.anchor), space)
        hit = surface.nearest(point)
        off = hit is None or (hit[0] - point).length > 1e-4 * layer_reach(layer_shape(layer).quad)
        if before is None:  # first look (new file or older version): fix only strays
            if off:
                relocate_layer(obj, layer, surface)
            continue
        # With the same faces and vertices the anchor rides along with its triangle.
        # After cuts, insets or extrusions the vertex numbers mean something else.
        if not (same_topology and has_valid_anchor_binding(obj, layer)
                and reanchor_layer_after_edit(layer, obj, None, new_co)):
            relocate_layer(obj, layer, surface)
        layer.chart_radius = 0.0  # worked out for the old shape
        layer.welds = "auto"
    _stuck.clear()
    _texels.pop(obj.name, None)
    _done.pop(obj.name, None)
    sync(obj, rebuild=False)
    mark_preview_dirty(obj.name)
    redraw_views()


def upkeep(view_layer):
    """Queue layer updates after mesh edits and adopt legacy layers gradually."""
    global _ticks
    tasks = []
    for obj in view_layer.objects:
        if obj.type != 'MESH' or not len(obj.tl_layers):
            continue
        if obj.mode != 'OBJECT':
            _checked.discard(obj.name)  # look again once back in Object Mode
        else:
            if obj.name not in _checked:
                _checked.add(obj.name)
                if geometry_changed(obj):
                    tasks.append((f"Updating layers: {obj.name}",
                                  lambda obj=obj: follow_geometry(obj)))
                    continue
            if any(needs_binding(obj, l) for l in obj.tl_layers):
                tasks.append((f"Binding layer anchors: {obj.name}",
                              lambda obj=obj: bind_missing_anchors(obj)))
            elif any(not l.wrapped and (obj.name, l.uid) not in _stuck for l in obj.tl_layers):
                tasks.append((f"Preparing layers: {obj.name}", lambda obj=obj: prepare_layers(obj)))
    if tasks:
        queue_processing(tasks)
        return
    _ticks += 1
    if _ticks % 4 == 0:
        watch_materials()


def selection_timer():
    """Drop selections when their mesh is deselected or the sidebar tab goes away."""
    global _had_mesh, _had_tab
    if _processing:
        return 0.1
    view_layer = bpy.context.view_layer
    if view_layer and _drag is None and _crop is None:
        try:
            upkeep(view_layer)
        except Exception:
            traceback.print_exc()
        if _processing:
            return 0.1
        tab = tab_state()
        if tab is not None:
            if _had_tab and not tab:  # only on the change
                deselect_everything()
            _had_tab = tab
        for obj in view_layer.objects:
            if (obj.type == 'MESH' and (obj.tl_active >= 0 or obj.tl_active_group)
                    and len(obj.tl_layers) and not obj.select_get(view_layer=view_layer)):
                obj.tl_active = -1
                obj.tl_active_group = ""
        has_mesh = any(o.type == 'MESH' for o in view_layer.objects.selected)
        settings = bpy.context.scene.tl_settings
        # Only on the change, so a texture can still be picked with no mesh selected.
        if _had_mesh and not has_mesh:
            for kind, _, _ in KINDS:
                clear_list_selection(settings, kind)
            redraw_views()
        _had_mesh = has_mesh
    return 0.1


classes = (
    TEXLAYERS_PG_group, TEXLAYERS_PG_layer, TEXLAYERS_PG_folder, TEXLAYERS_PG_item,
    TEXLAYERS_PG_material, TEXLAYERS_PG_settings,
    TEXLAYERS_OT_import_folder, TEXLAYERS_OT_select_folder, TEXLAYERS_OT_new_folder,
    TEXLAYERS_OT_ungroup_entries, TEXLAYERS_OT_move_textures, TEXLAYERS_OT_move_materials,
    TEXLAYERS_OT_scroll_list, TEXLAYERS_OT_wheel_list,
    TEXLAYERS_OT_add_material, TEXLAYERS_OT_set_layer_material, TEXLAYERS_OT_swatch, TEXLAYERS_OT_refresh,
    TEXLAYERS_OT_edit_nodes,
    TEXLAYERS_OT_import, TEXLAYERS_OT_library_remove, TEXLAYERS_OT_place,
    TEXLAYERS_OT_click_layer, TEXLAYERS_OT_select_group, TEXLAYERS_OT_group_layers,
    TEXLAYERS_OT_rename_group,
    TEXLAYERS_OT_ungroup, TEXLAYERS_OT_move_to_group, TEXLAYERS_OT_drag, TEXLAYERS_OT_remove, TEXLAYERS_OT_reorder,
    TEXLAYERS_OT_crop, TEXLAYERS_OT_reset_crop,
    TEXLAYERS_OT_duplicate, TEXLAYERS_OT_select, TEXLAYERS_OT_rename, TEXLAYERS_OT_select_item,
    TEXLAYERS_OT_rename_item, TEXLAYERS_OT_deselect, TEXLAYERS_OT_bake,
    TEXLAYERS_OT_unbake, TEXLAYERS_GT_corner, TEXLAYERS_GT_edge, TEXLAYERS_GT_body, TEXLAYERS_GGT_handles, TEXLAYERS_PT_images,
    TEXLAYERS_PT_materials, TEXLAYERS_PT_edit_material, TEXLAYERS_PT_layers, TEXLAYERS_PT_bake,
    TEXLAYERS_OT_row_action, TEXLAYERS_MT_move_to,
    TEXLAYERS_MT_layer,
)

_draw_handle = None
_keymaps = []
_guarded_operator_classes = set()


def install_processing_polls():
    """Block every add-on operator while a queued operation is running."""
    for cls in classes:
        if not isinstance(cls, type) or not issubclass(cls, Operator):
            continue
        if cls in _guarded_operator_classes:
            continue
        # Preserve add-on-specific polls, including the inherited LayerOperator
        # poll, without trying to call Blender's built-in default poll method.
        has_custom_poll = any("poll" in base.__dict__ for base in cls.__mro__
                              if base is not Operator and base is not object)
        original = getattr(cls, "poll", None) if has_custom_poll else None

        # Blender validates the callback's positional argument count during
        # RNA registration. Keep the signature exactly (cls, context); do not
        # capture `original` as a default parameter because Blender counts it.
        def make_guarded_poll(previous_poll):
            def guarded_poll(operator_cls, context):
                if _processing:
                    return False
                return previous_poll(context) if previous_poll else True
            return classmethod(guarded_poll)

        cls.poll = make_guarded_poll(original)
        _guarded_operator_classes.add(cls)


def register():
    global _draw_handle
    install_processing_polls()
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.tl_settings = PointerProperty(type=TEXLAYERS_PG_settings)
    bpy.types.Object.tl_layers = CollectionProperty(type=TEXLAYERS_PG_layer)
    bpy.types.Object.tl_active = IntProperty(name="Active Layer", min=-1, update=on_active_layer)
    bpy.types.Object.tl_groups = CollectionProperty(type=TEXLAYERS_PG_group)
    bpy.types.Object.tl_active_group = StringProperty()
    bpy.types.Object.tl_stack = PointerProperty(type=bpy.types.NodeTree)
    bpy.types.Object.tl_bake_id = IntProperty()
    bpy.types.Object.tl_preview = PointerProperty(type=bpy.types.Image)
    bpy.types.UI_MT_button_context_menu.append(draw_row_menu)
    for handler_list, func in preview_handlers():
        handler_list.append(func)
    bpy.app.handlers.load_post.append(refresh_previews)
    reset_preview_cache()
    bpy.app.timers.register(preview_timer, first_interval=0.2, persistent=True)
    bpy.app.timers.register(selection_timer, first_interval=0.2, persistent=True)
    keyconfig = bpy.context.window_manager.keyconfigs.addon
    if keyconfig:
        keymap = keyconfig.keymaps.new(name="Object Mode")
        item = keymap.keymap_items.new("texlayers.deselect", 'RIGHTMOUSE', 'PRESS')
        _keymaps.append((keymap, item))
        item = keymap.keymap_items.new("texlayers.click_layer", 'LEFTMOUSE', 'PRESS')
        _keymaps.append((keymap, item))
        panels = keyconfig.keymaps.new(name="View2D Buttons List")
        for wheel, step in (('WHEELUPMOUSE', -1), ('WHEELDOWNMOUSE', 1)):
            item = panels.keymap_items.new("texlayers.wheel_list", wheel, 'PRESS')
            item.properties.step = step
            _keymaps.append((panels, item))
    if not bpy.app.background:
        _draw_handle = bpy.types.SpaceView3D.draw_handler_add(
            draw_outline, (), 'WINDOW', 'POST_PIXEL')


def unregister():
    global _draw_handle
    end_crop()
    cancel_processing()
    cancel_swatches()
    bpy.types.UI_MT_button_context_menu.remove(draw_row_menu)
    if _draw_handle:
        bpy.types.SpaceView3D.draw_handler_remove(_draw_handle, 'WINDOW')
        _draw_handle = None
    for keymap, item in _keymaps:
        keymap.keymap_items.remove(item)
    _keymaps.clear()
    _pending_layer_sync.clear()
    for timer in (preview_timer, selection_timer, layer_sync_timer, swatch_timer):
        if bpy.app.timers.is_registered(timer):
            bpy.app.timers.unregister(timer)
    for handler_list, func in preview_handlers():
        if func in handler_list:
            handler_list.remove(func)
    if refresh_previews in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(refresh_previews)
    del bpy.types.Object.tl_preview
    del bpy.types.Object.tl_bake_id
    del bpy.types.Object.tl_stack
    del bpy.types.Object.tl_active_group
    del bpy.types.Object.tl_groups
    del bpy.types.Object.tl_active
    del bpy.types.Object.tl_layers
    del bpy.types.Scene.tl_settings
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
