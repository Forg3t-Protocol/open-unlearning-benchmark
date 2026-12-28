"""Starknet Poseidon over felt252 in plain Python, so the checker needs no compiled package."""
import hashlib
P = 2**251 + 17 * 2**192 + 1
FULL, PARTIAL = 8, 83
KEYS = [[int.from_bytes(hashlib.sha256(f'Hades{3 * r + i}'.encode()).digest(), 'big') % P for i in range(3)]
        for r in range(FULL + PARTIAL)]

def permute(a, b, c):
    for r, (x, y, z) in enumerate(KEYS):
        a, b, c = a + x, b + y, (c + z) % P
        if r < FULL // 2 or r >= FULL // 2 + PARTIAL:
            a, b = pow(a, 3, P), pow(b, 3, P)
        c = pow(c, 3, P)
        t = a + b + c
        a, b, c = (t + 2 * a) % P, (t - 2 * b) % P, (t - 3 * c) % P
    return a, b, c

def poseidon(values):
    values = [int(v) % P for v in values] + [1]
    if len(values) % 2:
        values.append(0)
    a = b = c = 0
    for i in range(0, len(values), 2):
        a, b, c = permute((a + values[i]) % P, (b + values[i + 1]) % P, c)
    return a
