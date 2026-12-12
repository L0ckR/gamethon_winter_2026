"""Soft squad radius measured in orthogonal grid steps."""
PACK_RADIUS = 6


def distance(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])
