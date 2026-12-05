"""
@file    pieces.py
         Split a file into 10 MiB pieces (piece_000, piece_001, ...) for workers to fetch from the data server,
         and write pieces.json ({total, pieces}) next to them.
         Usage: python3 lib/pieces.py <file> <out dir>
@author  Dan Desjardins
@date    2026-12-05
"""
import json, os, sys

PIECE = 10 * 1024 * 1024


class PieceWriter:
    """Write a byte stream straight into pieces, without holding the whole file."""

    def __init__(self, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        self.dir, self.total, self.n, self.fh, self.left = out_dir, 0, 0, None, 0

    def write(self, b):
        b = memoryview(b)
        while len(b):
            if self.left == 0:
                if self.fh:
                    self.fh.close()
                self.fh = open(os.path.join(self.dir, f"piece_{self.n:03d}"), "wb")
                self.n, self.left = self.n + 1, PIECE
            k = min(self.left, len(b))
            self.fh.write(b[:k])
            self.left -= k; self.total += k; b = b[k:]

    def close(self):
        if self.fh:
            self.fh.close()
        json.dump({"total": self.total, "pieces": self.n}, open(os.path.join(self.dir, "pieces.json"), "w"))
        return self.total, self.n


def split(path, out_dir):
    w = PieceWriter(out_dir)
    with open(path, "rb") as fh:
        while chunk := fh.read(PIECE):
            w.write(chunk)
    return w.close()


if __name__ == "__main__":
    total, n = split(sys.argv[1], sys.argv[2])
    print(f"{n} pieces, {total / 1e6:.0f} MB -> {sys.argv[2]}")
