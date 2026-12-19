"""Build the sculpted faceted golden glass owl as a binary glTF.

The mesh is generated here so the game can load one self-hosted GLB.
No network access is used.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "static" / "owl_builders" / "assets" / "golden-owl.glb"


class Mesh:
    def __init__(self) -> None:
        self.positions: list[float] = []
        self.normals: list[float] = []
        self.indices: list[int] = []

    def tri(self, a, b, c) -> None:
        ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        length = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
        nx, ny, nz = nx / length, ny / length, nz / length
        base = len(self.positions) // 3
        for point in (a, b, c):
            self.positions.extend(point)
            self.normals.extend((nx, ny, nz))
        self.indices.extend((base, base + 1, base + 2))

    def quad(self, a, b, c, d) -> None:
        self.tri(a, b, c)
        self.tri(a, c, d)


def ellipsoid(mesh: Mesh, cx, cy, cz, rx, ry, rz, segs: int, rings: int) -> None:
    def point(i, j):
        theta = (i / segs) * math.tau
        phi = (j / rings) * math.pi
        return (
            cx + rx * math.sin(phi) * math.cos(theta),
            cy + ry * math.cos(phi),
            cz + rz * math.sin(phi) * math.sin(theta),
        )

    for j in range(rings):
        for i in range(segs):
            a = point(i, j)
            b = point(i + 1, j)
            c = point(i + 1, j + 1)
            d = point(i, j + 1)
            if j == 0:
                mesh.tri(a, c, d)
            elif j == rings - 1:
                mesh.tri(a, b, c)
            else:
                mesh.quad(a, b, c, d)


def cone(mesh: Mesh, cx, cy, cz, radius, height, sides: int, axis="y") -> None:
    tip = (cx, cy + height, cz) if axis == "y" else (cx, cy, cz + height)
    ring = []
    for i in range(sides):
        ang = (i / sides) * math.tau
        if axis == "y":
            ring.append((cx + math.cos(ang) * radius, cy, cz + math.sin(ang) * radius))
        else:
            ring.append((cx + math.cos(ang) * radius, cy + math.sin(ang) * radius, cz))
    for i in range(sides):
        mesh.tri(ring[i], ring[(i + 1) % sides], tip)
        mesh.tri(ring[(i + 1) % sides], ring[i], (cx, cy, cz) if axis == "y" else (cx, cy, cz))


def wing(mesh: Mesh, side: float) -> None:
    """A swept faceted wing: broad crystal sheet with a scalloped trailing edge."""
    spans = 10
    chords = 4

    def point(s: float, c: float, lift: float = 0.0):
        reach = 0.34 + s * 1.72
        # Leading edge climbs, then the tip settles. Trailing edge stays lower.
        lead_y = 1.18 + math.sin(s * math.pi * 0.92) * 0.48 - s * 0.06
        trail_y = 0.74 + math.sin(s * math.pi) * 0.2 - s * 0.16
        # Crystal ridges so each facet catches a different highlight.
        ridge = 0.045 * math.sin(s * math.pi * 6.0) * math.sin(c * math.pi)
        y = lead_y * (1.0 - c) + trail_y * c + lift + ridge
        z = 0.16 * (1.0 - c) - 0.48 * c - s * 0.1 + ridge * 0.6
        if c > 0.72:
            y -= 0.07 * abs(math.sin(s * math.pi * 5.0)) * ((c - 0.72) / 0.28)
        return (side * reach, y, z)

    for i in range(spans):
        for j in range(chords):
            s0, s1 = i / spans, (i + 1) / spans
            c0, c1 = j / chords, (j + 1) / chords
            a, b = point(s0, c0), point(s1, c0)
            c, d = point(s1, c1), point(s0, c1)
            mesh.quad(a, b, c, d)
            # Underside, slightly dropped, so the wing has crystal thickness.
            au, bu = point(s0, c0, -0.045), point(s1, c0, -0.045)
            cu, du = point(s1, c1, -0.045), point(s0, c1, -0.045)
            mesh.quad(du, cu, bu, au)
        # Leading and trailing rims.
        mesh.quad(point(i / spans, 0), point((i + 1) / spans, 0), point((i + 1) / spans, 0, -0.045), point(i / spans, 0, -0.045))
        mesh.quad(point((i + 1) / spans, 1), point(i / spans, 1), point(i / spans, 1, -0.045), point((i + 1) / spans, 1, -0.045))


def tail_feather(mesh: Mesh, spread: float) -> None:
    root = (spread * 0.22, 0.48, -0.22)
    mid_l = (spread * 0.85 - 0.09, 0.34, -0.7)
    mid_r = (spread * 0.85 + 0.09, 0.34, -0.7)
    tip = (spread * 1.15, 0.16, -1.18 - abs(spread) * 0.2)
    ridge = (spread * 0.7, 0.42, -0.66)
    mesh.tri(root, mid_l, ridge)
    mesh.tri(root, ridge, mid_r)
    mesh.tri(mid_l, tip, ridge)
    mesh.tri(ridge, tip, mid_r)
    mesh.tri(mid_l, mid_r, tip)


def torus_ring(mesh: Mesh, cx, cy, cz, radius, tube, segs: int, sides: int) -> None:
    def point(i, j):
        u = (i / segs) * math.tau
        v = (j / sides) * math.tau
        r = radius + tube * math.cos(v)
        return (
            cx + r * math.cos(u),
            cy + r * math.sin(u),
            cz + tube * math.sin(v),
        )

    for i in range(segs):
        for j in range(sides):
            a = point(i, j)
            b = point(i + 1, j)
            c = point(i + 1, j + 1)
            d = point(i, j + 1)
            mesh.quad(a, b, c, d)


def build() -> dict[str, Mesh]:
    body = Mesh()
    # Tapered torso, narrower at the shoulders.
    ellipsoid(body, 0, 0.92, -0.02, 0.46, 0.7, 0.36, 14, 12)
    ellipsoid(body, 0, 0.78, 0.16, 0.3, 0.38, 0.18, 12, 8)
    head = Mesh()
    ellipsoid(head, 0, 1.78, 0.02, 0.5, 0.42, 0.4, 16, 12)
    # Facial disc, flattened toward the camera.
    ellipsoid(head, 0, 1.76, 0.22, 0.4, 0.34, 0.16, 14, 8)
    # Swept brow ridges above each eye.
    ellipsoid(head, -0.2, 1.96, 0.3, 0.18, 0.055, 0.07, 8, 5)
    ellipsoid(head, 0.2, 1.96, 0.3, 0.18, 0.055, 0.07, 8, 5)
    ears = Mesh()
    cone(ears, -0.26, 2.08, -0.02, 0.065, 0.18, 6)
    cone(ears, 0.26, 2.08, -0.02, 0.065, 0.18, 6)
    beak = Mesh()
    # Curved pointed beak, sitting between and below the eyes.
    tip = (0.0, 1.52, 0.58)
    base = (
        (-0.07, 1.66, 0.4),
        (0.07, 1.66, 0.4),
        (0.0, 1.7, 0.38),
        (0.0, 1.6, 0.42),
    )
    beak.tri(base[0], base[2], tip)
    beak.tri(base[2], base[1], tip)
    beak.tri(base[1], base[3], tip)
    beak.tri(base[3], base[0], tip)
    beak.tri(base[0], base[1], base[2])
    beak.tri(base[0], base[3], base[1])
    wings = Mesh()
    wing(wings, -1)
    wing(wings, 1)
    tail = Mesh()
    for spread in (-0.34, -0.17, 0.0, 0.17, 0.34):
        tail_feather(tail, spread)
    eyes = Mesh()
    rings = Mesh()
    pupils = Mesh()
    catches = Mesh()
    for side in (-1.0, 1.0):
        ex = side * 0.2
        ellipsoid(eyes, ex, 1.78, 0.4, 0.145, 0.145, 0.055, 16, 10)
        torus_ring(rings, ex, 1.78, 0.45, 0.11, 0.018, 18, 6)
        ellipsoid(pupils, ex, 1.78, 0.455, 0.055, 0.055, 0.028, 12, 8)
        ellipsoid(catches, ex - 0.04, 1.83, 0.48, 0.028, 0.028, 0.016, 8, 6)
    return {
        "body": body,
        "head": head,
        "ears": ears,
        "beak": beak,
        "wings": wings,
        "tail": tail,
        "eyes": eyes,
        "rings": rings,
        "pupils": pupils,
        "catches": catches,
    }


def pad4(data: bytes, pad: bytes) -> bytes:
    extra = (4 - (len(data) % 4)) % 4
    return data + pad * extra


def write_glb(parts: dict[str, Mesh], path: Path) -> int:
    blob = bytearray()
    views = []
    accessors = []
    meshes = []
    nodes = []
    materials = [
        {"name": "gold-glass", "pbrMetallicRoughness": {"baseColorFactor": [1.0, 0.62, 0.12, 0.72], "metallicFactor": 0.05, "roughnessFactor": 0.18}, "alphaMode": "BLEND", "emissiveFactor": [0.45, 0.22, 0.02]},
        {"name": "eye", "pbrMetallicRoughness": {"baseColorFactor": [1.0, 0.85, 0.35, 1], "metallicFactor": 0, "roughnessFactor": 0.25}, "emissiveFactor": [0.8, 0.55, 0.1]},
        {"name": "pupil", "pbrMetallicRoughness": {"baseColorFactor": [0.05, 0.03, 0.02, 1], "metallicFactor": 0, "roughnessFactor": 0.4}},
        {"name": "catch", "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0, "roughnessFactor": 0.2}, "emissiveFactor": [1, 1, 1]},
        {"name": "ring", "pbrMetallicRoughness": {"baseColorFactor": [1.0, 0.94, 0.7, 1], "metallicFactor": 0.1, "roughnessFactor": 0.2}, "emissiveFactor": [0.9, 0.7, 0.25]},
    ]
    material_for = {
        "body": 0, "head": 0, "ears": 0, "beak": 0, "wings": 0, "tail": 0,
        "eyes": 1, "pupils": 2, "catches": 3, "rings": 4,
    }
    tris = 0
    for name, mesh in parts.items():
        tris += len(mesh.indices) // 3
        pos = struct.pack("<" + "f" * len(mesh.positions), *mesh.positions)
        nrm = struct.pack("<" + "f" * len(mesh.normals), *mesh.normals)
        idx = struct.pack("<" + "H" * len(mesh.indices), *mesh.indices)
        def add_view(data: bytes, target: int) -> int:
            nonlocal blob
            offset = len(blob)
            blob.extend(data)
            while len(blob) % 4:
                blob.append(0)
            views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(data), "target": target})
            return len(views) - 1
        pos_view = add_view(pos, 34962)
        nrm_view = add_view(nrm, 34962)
        idx_view = add_view(idx, 34963)
        xs = mesh.positions[0::3]
        ys = mesh.positions[1::3]
        zs = mesh.positions[2::3]
        accessors.append({
            "bufferView": pos_view, "componentType": 5126, "count": len(mesh.positions) // 3,
            "type": "VEC3", "min": [min(xs), min(ys), min(zs)], "max": [max(xs), max(ys), max(zs)],
        })
        accessors.append({
            "bufferView": nrm_view, "componentType": 5126, "count": len(mesh.normals) // 3, "type": "VEC3",
        })
        accessors.append({
            "bufferView": idx_view, "componentType": 5123, "count": len(mesh.indices), "type": "SCALAR",
        })
        meshes.append({
            "name": name,
            "primitives": [{
                "attributes": {"POSITION": len(accessors) - 3, "NORMAL": len(accessors) - 2},
                "indices": len(accessors) - 1,
                "material": material_for[name],
            }],
        })
        nodes.append({"name": name, "mesh": len(meshes) - 1})
    gltf = {
        "asset": {"version": "2.0", "generator": "owl-builders-golden-owl"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(blob)}],
    }
    json_bytes = pad4(json.dumps(gltf, separators=(",", ":")).encode("utf-8"), b" ")
    bin_bytes = pad4(bytes(blob), b"\x00")
    total = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(struct.pack("<4sII", b"glTF", 2, total))
        handle.write(struct.pack("<I4s", len(json_bytes), b"JSON"))
        handle.write(json_bytes)
        handle.write(struct.pack("<I4s", len(bin_bytes), b"BIN\x00"))
        handle.write(bin_bytes)
    return tris


def main() -> None:
    parts = build()
    tris = write_glb(parts, OUT)
    print(f"wrote {OUT} tris={tris}")
    if not 1500 <= tris <= 4000:
        raise SystemExit(f"triangle count {tris} is outside the sculpted range")


if __name__ == "__main__":
    main()
