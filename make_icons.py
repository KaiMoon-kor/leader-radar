"""앱 아이콘 PNG 생성 (외부 라이브러리 없이). 어두운 초록 바탕 + 계단식 상승 돌파선."""
import struct
import zlib
from pathlib import Path

BG = (15, 27, 23)
FG = (76, 196, 151)
DIM = (38, 55, 47)


def seg_dist(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    cx, cy = ax + t * dx, ay + t * dy
    return ((px - cx) ** 2 + (py - cy) ** 2) ** 0.5


def make(size, path):
    s = size / 100
    # 베이스(횡보) 후 피벗 돌파하는 선
    pts = [(18, 70), (34, 52), (44, 62), (54, 50), (62, 56), (70, 46), (84, 24)]
    pts = [(x * s, y * s) for x, y in pts]
    pivot_y = 46 * s
    w = 7.5 * s
    rows = []
    for y in range(size):
        row = bytearray([0])
        for x in range(size):
            c = BG
            if abs(y - pivot_y) < 1.6 * s and 30 * s < x < 80 * s and (x // max(1, int(4 * s))) % 2 == 0:
                c = DIM
            d = min(seg_dist(x + .5, y + .5, *pts[i], *pts[i + 1]) for i in range(len(pts) - 1))
            if d < w / 2:
                c = FG
            elif d < w / 2 + 1:
                a = w / 2 + 1 - d
                c = tuple(int(c[k] * (1 - a) + FG[k] * a) for k in range(3))
            row += bytes(c)
        rows.append(bytes(row))
    raw = zlib.compress(b"".join(rows), 9)

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)) + chunk(b"IDAT", raw) + chunk(b"IEND", b"")
    Path(path).write_bytes(png)


if __name__ == "__main__":
    root = Path(__file__).parent / "site"
    make(192, root / "icon-192.png")
    make(512, root / "icon-512.png")
    print("icons ok")
