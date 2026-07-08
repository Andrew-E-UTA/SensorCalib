import numpy as np
import argparse
import sys

def ellipsoid_fit(data):
    """
    Fit an ellipsoid to the given data points.
    Returns the center (bias) and the transformation matrix (A^-1).
    Based on the implementation from:
    https://raw.githubusercontent.com/indriApollo/elipsoid_fit_python/master/ellipsoid_fit.py
    """
    x, y, z = data[:, 0], data[:, 1], data[:, 2]

    # Build the design matrix D and the right-hand side d2
    D = np.array([
        x * x + y * y - 2 * z * z,
        x * x + z * z - 2 * y * y,
        2 * x * y,
        2 * x * z,
        2 * y * z,
        2 * x,
        2 * y,
        2 * z,
        np.ones_like(x)
    ]).T

    d2 = x * x + y * y + z * z

    # Solve for the ellipsoid coefficients
    u = np.linalg.solve(D.T @ D, D.T @ d2)

    # Assemble the full coefficient vector v
    a = np.array([u[0] + 1 * u[1] - 1])
    b = np.array([u[0] - 2 * u[1] - 1])
    c = np.array([u[1] - 2 * u[0] - 1])
    v = np.concatenate([a, b, c, u[2:]]).flatten()

    # Form the 4x4 matrix A
    A = np.array([
        [v[0], v[3], v[4], v[6]],
        [v[3], v[1], v[5], v[7]],
        [v[4], v[5], v[2], v[8]],
        [v[6], v[7], v[8], v[9]]
    ])

    # Compute the center (bias)
    center = np.linalg.solve(-A[:3, :3], v[6:9])

    # Build the translation matrix
    T = np.eye(4)
    T[3, :3] = center.T

    # Transform the matrix to the centered coordinates
    R = T @ A @ T.T

    # Solve for the radii and rotation
    evals, evecs = np.linalg.eig(R[:3, :3] / -R[3, 3])
    radii = np.sqrt(1.0 / np.abs(evals))

    # Scale the radii to ensure the ellipsoid is normalized
    r = (radii[0] * radii[1] * radii[2]) ** (1.0 / 3.0)
    D_mat = np.diag([r / radii[0], r / radii[1], r / radii[2]])

    # Compute the transformation matrix (A^-1)
    transformation = evecs @ D_mat @ evecs.T

    return center, transformation

def main():
    parser = argparse.ArgumentParser(
        description="Compute accelerometer calibration parameters (bias and A^-1 matrix) via ellipsoid fitting."
    )
    parser.add_argument(
        "input_file",
        help="Path to the input text file containing space‑separated XYZ accelerometer data."
    )
    parser.add_argument(
        "--output",
        default="calibration_params.txt",
        help="Output file to save the calibration parameters (default: calibration_params.txt)."
    )
    args = parser.parse_args()

    # Load the data (assumes space‑separated values)
    try:
        data = np.loadtxt(args.input_file)
    except Exception as e:
        print(f"Error loading data from {args.input_file}: {e}")
        sys.exit(1)

    if data.ndim != 2 or data.shape[1] != 3:
        print("Data must be a 2D array with three columns (X, Y, Z).")
        sys.exit(1)

    # Fit the ellipsoid
    center, transformation = ellipsoid_fit(data)

    A_lines = []
    for i, row in enumerate(transformation):
        if i == 0:
            A_lines.append(f"    [{row[0]:.8f}, {row[1]:.8f}, {row[2]:.8f}]")
        else:
            A_lines.append(f"     [{row[0]:.8f}, {row[1]:.8f}, {row[2]:.8f}]")
    A_str = "A = np.array([\n" + ",\n".join(A_lines) + "\n])"

    b_str = f"b = np.array([{center[0]:.8f}, {center[1]:.8f}, {center[2]:.8f}])"

    output_code = f"{A_str}\n\n{b_str}"

    # Save the results
    if args.output:
        with open(args.output, "w") as f:
            f.write(output_code)
        print(f"Python-ready calibration code saved to {args.output}", file=sys.stderr)
    else:
        print(output_code)

    print(f"Calibration parameters saved to {args.output}")
    print("Bias (center):", center)
    print("A^-1 matrix (transformation):")
    print(transformation)

if __name__ == "__main__":
    main()