"""在整数像素网格上查找 UV 空位。仅在复核批准版本后回填原始纹素。"""
import argparse
from collections import Counter
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFilter, ImageChops

from repair_review import SIZE, approved_plan, make_plan


def bounds(tri):
    x, y = zip(*tri)
    return math.floor(min(x)), math.floor(min(y)), math.floor(max(x)) + 1, math.floor(max(y)) + 1


def choose_faces(poly, pairs):
    def cost(i):
        x, y, u, v = bounds(poly[i])
        return (u - x + 12) * (v - y + 12)

    selected = []
    while pairs:
        count = Counter(i for pair in pairs for i in pair)
        index = max(count, key=lambda i: count[i] / math.sqrt(cost(i)))
        selected.append(index)
        pairs = [pair for pair in pairs if index not in pair]
    return sorted(selected, key=cost, reverse=True)


def find_gap(occupied, rows, w, h):
    # Each bit is a candidate X offset, intersected across horizontal spans.
    for y in range(1, SIZE - h - 1, 3):
        possible = (1 << (SIZE - w)) - 1
        for row, start, length in rows:
            mask = ~occupied[row + y]
            left = length - 1
            while left:
                step = min(length - left, left)
                mask &= mask >> step
                left -= step
            possible &= mask >> (w - start - length)
            if not possible:
                break
        if possible:
            return SIZE - w + 1 - possible.bit_length(), y
    return None


def place(poly, selected):
    image = Image.new('L', (SIZE, SIZE))
    draw = ImageDraw.Draw(image)
    for tri in poly:
        draw.polygon(tri, fill=255)
    occupied = [int.from_bytes(image.crop((0, y, SIZE, y + 1)).convert('1').tobytes(), 'big')
                for y in range(SIZE)]
    moves = {}
    for index in selected:
        a, b, c, d = bounds(poly[index])
        for pad in (12, 9, 6, 4):
            w, h = c - a + 2 * pad, d - b + 2 * pad
            if w >= SIZE or h >= SIZE:
                continue
            local = Image.new('L', (w, h))
            ImageDraw.Draw(local).polygon([(x-a+pad, y-b+pad) for x, y in poly[index]], fill=255)
            local = local.filter(ImageFilter.MaxFilter(2 * pad - 1))
            rows = []
            for row in range(h):
                box = local.crop((0, row, w, row+1)).getbbox()
                if box:
                    rows.append((row, box[0], box[2] - box[0]))
            rows = rows[::8] + [r for k, r in enumerate(rows) if k % 8]
            pos = find_gap(occupied, rows, w, h)
            if not pos:
                continue
            x, y = pos
            for r, start, length in rows:
                occupied[r+y] |= ((1 << length) - 1) << (SIZE - x - start - length)
            moves[index] = (x + pad - a, y + pad - b)
            break
        else:
            raise ValueError(f"No free atlas gap for face {index}")
    return moves


def draw_closed(image, tri):
    dr = ImageDraw.Draw(image)
    dr.polygon(tri, fill=255)
    # Polygon fill alone can lose the tips of nearly collinear triangles.
    dr.line(tri + [tri[0]], fill=255)


def safe_patches(poly, moves):
    fixed = Image.new('L', (SIZE, SIZE))
    for i, tri in enumerate(poly):
        if i not in moves:
            draw_closed(fixed, tri)
    occupied = fixed.filter(ImageFilter.MaxFilter(5))
    patches = []
    for i, (dx, dy) in moves.items():
        a, b, c, d = bounds(poly[i])
        left, top, right, bottom = a - 7, b - 7, c + 7, d + 7
        local = Image.new('L', (right-left, bottom-top))
        draw_closed(local, [(x-left, y-top) for x, y in poly[i]])
        dest = left+dx, top+dy, right+dx, bottom+dy
        for pad in (6, 5, 4, 3, 2):
            mask = local.filter(ImageFilter.MaxFilter(2 * pad + 1))
            if not ImageChops.multiply(occupied.crop(dest), mask).getbbox():
                break
        else:
            raise ValueError(f"Patch touches another face: {i}")
        x, y, u, v = mask.getbbox()
        if min(a, b, SIZE-c, SIZE-d) < 2 or min(dest[0]+x, dest[1]+y) < 0 or max(
                dest[0]+u, dest[1]+v) > SIZE:
            raise ValueError(f"Insufficient source or target border: {i}")
        patches.append(((left, top, right, bottom), dest, mask))
        occupied.paste(255, dest, mask)
    return fixed, patches


def sample(pixels, tri, weights, size=SIZE):
    x, y = [sum(v * k for v, k in zip(axis, weights)) - .5 for axis in zip(*tri)]
    a, b = math.floor(x), math.floor(y)
    return tuple(sum(pixels[(a+i) % size, (b+j) % size][channel] * wx * wy
                     for i, wx in enumerate((1-x+a, x-a))
                     for j, wy in enumerate((1-y+b, y-b))) for channel in range(3))


def verify(original, output, fixed, patches, poly, moved):
    if ImageChops.multiply(ImageChops.difference(original, output),
                           fixed.convert('RGB')).getbbox():
        raise ValueError("Stationary texels changed")
    for box, dest, mask in patches:
        diff = ImageChops.difference(original.crop(box), output.crop(dest))
        if ImageChops.multiply(diff, mask.convert('RGB')).getbbox():
            raise ValueError("Patch transfer mismatch")
    a, b = original.load(), output.load()
    weights = [(1/3,)*3, (0,0,1), (0,1,0), (1,0,0), (.5,.5,0), (.5,0,.5), (0,.5,.5)]
    peak = max(abs(x-y) for src, dst in zip(poly, moved) for w in weights
               for x, y in zip(sample(a, src, w), sample(b, dst, w)))
    if peak > 1:
        raise ValueError(f"Texture drift at mip 0: {peak}")
    return peak


def mip_diagnostics(original, output, poly, moved, moves):
    """仅做 RGB 字节盒式缩图对比，未在设备上实测。"""
    rows = []
    for level in range(1, 5):
        original, output = original.reduce(2), output.reduce(2)
        def centroid(image, tri):
            points = [(x / (2**level), y / (2**level)) for x, y in tri]
            return sample(image.load(), points, (1/3,) * 3, image.width)
        deltas = [max(abs(a-b) for a,b in zip(centroid(original, poly[i]),
                                              centroid(output, moved[i]))) for i in moves]
        rows.append(dict(width=original.width, peak=max(deltas, default=0),
                         mean=sum(deltas)/max(len(deltas), 1)))
    return rows


def main(root, model, data, uv_approval=None, expected_id=None):
    """两阶段均从原 UV 重算位移。无凭证时仅返回位置，不读取贴图或写出成品。"""
    poly = [[(x*SIZE, (1-y)*SIZE) for x, y in tri] for tri in data['uv']]
    moves = place(poly, choose_faces(poly, data['pairs']))
    if uv_approval is not None:
        plan = make_plan(data, moves)
        review_id = approved_plan(uv_approval, model, plan)
        if expected_id is not None and expected_id != review_id:
            raise ValueError("执行期间 UV 审核版本已改变")
    # 只用几何蒙版校验贴边和留白，待审时不接触原图像素。
    fixed, patches = safe_patches(poly, moves)
    if uv_approval is None:
        return dict(moves=moves)

    moved = [[(x*SIZE, (1-y)*SIZE) for x, y in tri] for tri in plan['uv']]
    peaks, mips = [], []
    for i, expected in enumerate(data['textures']):
        raw = (root / f'src_{i}.png').read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("内嵌原图与修复预案不符")
        with Image.open(BytesIO(raw)) as im:
            if im.mode != 'RGB' or im.size != (SIZE, SIZE) or im.format != 'PNG':
                raise ValueError("Only RGB 4096 square PNG atlases are supported")
            out = im.copy()
            for box, dest, mask in patches:
                out.paste(im.crop(box), dest, mask)
            dst = root / f'dst_{i}.png'
            with dst.open('xb') as stream:
                out.save(stream, format='PNG', compress_level=2)
            with Image.open(dst) as saved:
                peaks.append(verify(im, saved, fixed, patches, poly, moved))
                mips.append(mip_diagnostics(im, saved, poly, moved, moves))
    return dict(moves=moves, review_id=review_id, mip_box_centroid_rgb8=mips,
                max_abs_delta_255=max(peaks), per_texture_delta_255=peaks,
                samples_per_face=7, mip_level=0)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('model', type=Path)
    cli.add_argument('--uv-approval', type=Path)
    cli.add_argument('--review-id')
    args = cli.parse_args()
    print(json.dumps(main(args.root, args.model, json.load(sys.stdin), args.uv_approval, args.review_id)))
