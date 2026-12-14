import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]


def write_input(path, a, b):
    m, k = a.shape
    n = b.shape[1]
    with path.open("w") as file:
        file.write(f"{m} {k} {n}\n")
        np.savetxt(file, a, fmt="%.9g")
        np.savetxt(file, b, fmt="%.9g")


def check(binary, name, input_path, output_path, a, b, exact=False):
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    expected = a64 @ b64
    q = 2 * a.shape[1]
    u32, u64 = 2.0**-24, 2.0**-53
    gamma32 = q * u32 / (1 - q * u32)
    gamma64 = q * u64 / (1 - q * u64)
    scale = np.abs(a64) @ np.abs(b64)
    tolerance = np.nextafter((gamma32 + gamma64) * scale / (1 - gamma64), np.inf)

    for mode in ("naive", "tiled"):
        subprocess.run(
            [binary, "--input", input_path, "--output", output_path, "--mode", mode],
            check=True,
        )
        with output_path.open() as file:
            np.testing.assert_equal(tuple(map(int, file.readline().split())), expected.shape)
            actual = np.loadtxt(file, dtype=np.float32, ndmin=2)
        np.testing.assert_equal(actual.shape, expected.shape)
        np.testing.assert_equal(np.isfinite(actual).all(), True)
        error = np.abs(actual - expected)
        if exact:
            np.testing.assert_array_equal(actual, expected)
        elif np.any(error > tolerance):
            raise AssertionError(f"{name} in {mode}: max error {error.max():g}")
        print(f"{name}, {mode}: max error {error.max():g}")


def main():
    parser = argparse.ArgumentParser(description="Check Lab 2 against NumPy matmul")
    parser.add_argument("binary", nargs="?", type=Path, default=LAB_DIR / "build/submission")
    binary = parser.parse_args().binary.resolve()
    rng = np.random.default_rng(42)

    with tempfile.TemporaryDirectory() as directory:
        temp = Path(directory)
        output = temp / "output.txt"
        a = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
        b = np.array([[7, 8], [9, 10], [11, 12]], dtype=np.float32)
        check(binary, "example 2x3 * 3x2", LAB_DIR / "data/example.txt", output, a, b, exact=True)

        input_path = temp / "input.txt"
        for size in (1, 16, 33):
            a = rng.integers(-5, 6, size=(size, size)).astype(np.float32)
            b = rng.integers(-5, 6, size=(size, size)).astype(np.float32)
            write_input(input_path, a, b)
            check(binary, f"square {size}x{size}", input_path, output, a, b, exact=True)

        a = rng.uniform(-1, 1, (127, 65)).astype(np.float32)
        b = rng.uniform(-1, 1, (65, 257)).astype(np.float32)
        write_input(input_path, a, b)
        check(binary, "rectangle 127x65 * 65x257", input_path, output, a, b)

        input_path.write_text("0 3 2\n")
        result = subprocess.run(
            [binary, "--input", input_path, "--output", output], capture_output=True
        )
        np.testing.assert_equal(result.returncode, 2)
        print("M=0: exit code 2")


if __name__ == "__main__":
    main()
