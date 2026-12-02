# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""One sheet with all renders of a scene: gallery_montage.py <scenes dir> <scene> <output.png>.

The images are cut out of the comparison sheets (reference, render, difference) of
anari_scene_compare.py; the numbers come from gallery-<scene>.txt next to the directory.
"""

import glob
import json
import os
import re
import sys

from PIL import Image, ImageDraw, ImageFont

root, scene, output = sys.argv[1:4]
TITLES = {"cycles": "cyclesphi", "visrtx": "VisRTX (quality)", "barney": "barney",
          "visionaray_cuda": "Visionaray (CUDA)", "ospray": "OSPRay", "helide": "helide",
          "photon": "Photon", "moonray": "MoonRay", "rpr": "Radeon ProRender",
          "mitsuba": "Mitsuba (CUDA)"}
results, status = {}, {}
log = os.path.join(os.path.dirname(root), "gallery-{:s}.txt".format(scene))
if os.path.exists(log):
    for line in open(log, errors="replace"):
        match = re.match(r"\S+ \S+ (\S+) exit (\d+)", line)
        if match:
            name = match.group(1).replace("_optix", "")
            status[name] = int(match.group(2))
            data = line.partition("RESULT ")[2]
            if data:
                results[name] = json.loads(data)

tiles = []
for name, title in TITLES.items():
    paths = glob.glob(os.path.join(root, scene, name + "_auto_*spp.png"))
    if name in results and paths:
        sheet = Image.open(max(paths, key=os.path.getmtime)).convert("RGB")
        width = sheet.width // 3
        if not tiles:
            tiles.append(("Blender Cycles (reference)", sheet.crop((0, 0, width, sheet.height))))
        result = results[name]
        tiles.append(("{:s}   {:.2f} / {:.2f}   {:.0f} s".format(
            title, result["brightness_ratio"], result["relative_difference"], result["seconds"]),
            sheet.crop((width, 0, 2 * width, sheet.height))))
    elif name in status:
        tiles.append(("{:s}   {:s}".format(title, "stopped after the time limit"
                                           if status[name] == 124 else "no image"), None))
if not tiles:
    sys.exit("no images")
width, height = next(image.size for _title, image in tiles if image is not None)
columns, bar = 3, 24
rows = (len(tiles) + columns - 1) // columns
canvas = Image.new("RGB", (columns * (width + 6) + 6, rows * (height + bar + 6) + 6), (255, 255, 255))
draw = ImageDraw.Draw(canvas)
font = ImageFont.load_default(15)
for i, (title, image) in enumerate(tiles):
    x, y = 6 + i % columns * (width + 6), 6 + i // columns * (height + bar + 6)
    draw.text((x + 2, y + 2), title, fill=(0, 0, 0), font=font)
    if image is not None:
        canvas.paste(image, (x, y + bar))
    else:
        draw.rectangle([x, y + bar, x + width - 1, y + bar + height - 1], fill=(225, 225, 225))
canvas.save(output)
print("wrote", output, len(tiles), "tiles")
