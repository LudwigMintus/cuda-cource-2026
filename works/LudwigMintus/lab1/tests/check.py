import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]
MODES = ("coalesced", "noncoalesced")
SEED = 42


def make_input(path, count):
    rng = np.random.default_rng(SEED)
    pairs = rng.uniform(-8, 8, size=(count, 2)).astype(np.float32)
    pairs[0] = 0
    np.savetxt(path, pairs, fmt="%.9g", header=f"{count} -0.3", comments="")


def check_case(binary, input_path, output_path):
    with input_path.open() as file:
        count, alpha = file.readline().split()
        x, y = np.loadtxt(file, dtype=np.float32, ndmin=2).T

    expected = np.column_stack((x + y, np.float32(alpha) * x + y, np.maximum(0, x)))
    for mode in MODES:
        subprocess.run(
            [binary, "--input", input_path, "--output", output_path, "--mode", mode],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        actual = np.loadtxt(output_path, dtype=np.float32, ndmin=2)
        np.testing.assert_array_equal(actual, expected)
        add, saxpy, relu = np.max(np.abs(actual - expected), axis=0)
        print(f"N={count}, {mode}: max error add={add:g}, SAXPY={saxpy:g}, ReLU={relu:g}")


def main():
    parser = argparse.ArgumentParser(description="Check Lab 1 against NumPy FP32")
    parser.add_argument("--binary", type=Path, default=LAB_DIR / "build/submission")
    parser.add_argument("--benchmark-input", type=Path, help="write an input with 4194304 pairs")
    args = parser.parse_args()

    if args.benchmark_input:
        make_input(args.benchmark_input, 4_194_304)
        return

    with tempfile.TemporaryDirectory() as directory:
        temp = Path(directory)
        binary = args.binary.resolve()
        output_path = temp / "output.txt"
        check_case(binary, LAB_DIR / "data/example.txt", output_path)
        for count in (1, 255, 256, 257, 513):
            input_path = temp / "input.txt"
            make_input(input_path, count)
            check_case(binary, input_path, output_path)

        small_path = temp / "subnormal.txt"
        small_path.write_text("2 0.5\n1.40129846e-45 0\n-1.40129846e-45 0\n")
        check_case(binary, small_path, output_path)

        for count in (0, 2_147_483_647):
            input_path.write_text(f"{count} 1\n")
            result = subprocess.run(
                [binary, "--input", input_path, "--output", output_path], capture_output=True
            )
            np.testing.assert_equal(result.returncode, 2)
            print(f"N={count}, missing pairs: exit code 2")


if __name__ == "__main__":
    main()
