#!/usr/bin/env python3
"""
IMU Orientation Visualizer
--------------------------
Reads pitch, roll, yaw (comma-separated floats) from a serial port,
negates all values, and renders a 3D body rectangle with body axes
overlaid on an XY grid using matplotlib.

Usage:
    python body.py [--port /dev/ttyACM0] [--baud 115200] [--read-delay 0.01]

Dependencies:
    pip install pyserial matplotlib numpy
"""

import argparse
import threading
import queue
import sys
import time
import serial
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# ──────────────────────────────────────────────
# Rotation helpers
# ──────────────────────────────────────────────

def rot_x(angle_deg):
    """Rotation matrix about X axis."""
    a = np.radians(angle_deg)
    return np.array([
        [1,         0,          0],
        [0,  np.cos(a), -np.sin(a)],
        [0,  np.sin(a),  np.cos(a)],
    ])

def rot_y(angle_deg):
    """Rotation matrix about Y axis."""
    a = np.radians(angle_deg)
    return np.array([
        [ np.cos(a), 0, np.sin(a)],
        [         0, 1,         0],
        [-np.sin(a), 0, np.cos(a)],
    ])

def rot_z(angle_deg):
    """Rotation matrix about Z axis."""
    a = np.radians(angle_deg)
    return np.array([
        [np.cos(a), -np.sin(a), 0],
        [np.sin(a),  np.cos(a), 0],
        [        0,          0, 1],
    ])

def euler_to_rotation(pitch_deg, roll_deg, yaw_deg):
    """
    Compose rotation: Rz(yaw) * Ry(pitch) * Rx(roll)
    Convention: ZYX intrinsic (yaw → pitch → roll)
    """
    return rot_z(yaw_deg) @ rot_y(pitch_deg) @ rot_x(roll_deg)

# ──────────────────────────────────────────────
# Body geometry (half-extents)
# ──────────────────────────────────────────────

BODY_W = 0.6   # X half-extent
BODY_D = 0.35  # Y half-extent
BODY_H = 0.15  # Z half-extent

def body_vertices():
    """Return the 8 corners of the body box in body frame."""
    corners = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                corners.append([sx * BODY_W, sy * BODY_D, sz * BODY_H])
    return np.array(corners)

def rotated_box_faces(R):
    """Apply rotation R to all body vertices and return face vertex lists."""
    verts = body_vertices()
    rv = (R @ verts.T).T

    # Index layout from nested loops (sx, sy, sz):
    # 0=(-,-,-) 1=(-,-,+) 2=(-,+,-) 3=(-,+,+)
    # 4=(+,-,-) 5=(+,-,+) 6=(+,+,-) 7=(+,+,+)
    faces_idx = [
        [0, 1, 3, 2],   # -X face
        [4, 5, 7, 6],   # +X face
        [0, 1, 5, 4],   # -Y face
        [2, 3, 7, 6],   # +Y face
        [0, 2, 6, 4],   # -Z face (bottom)
        [1, 3, 7, 5],   # +Z face (top)
    ]
    return [[rv[i] for i in face] for face in faces_idx]

# ──────────────────────────────────────────────
# Serial reader thread
# ──────────────────────────────────────────────
class SerialReader(threading.Thread):
    def __init__(self, port, baud, read_delay, data_queue):
        super().__init__(daemon=True)
        self.port = port
        self.baud = baud
        self.read_delay = read_delay
        self.q = data_queue
        self._stop_event = threading.Event()
        self.buffer = b""          # buffer for partial lines

    def run(self):
        try:
            ser = serial.Serial(
                port=self.port,
                baudrate=self.baud,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                timeout=0.01,       # short timeout for responsive stop
                inter_byte_timeout=0.01  # helps detect incomplete frames
            )
        except serial.SerialException as e:
            print(f"[ERROR] Cannot open {self.port}: {e}", file=sys.stderr)
            return

        print(f"[INFO] Serial port {self.port} opened at {self.baud} baud")

        while not self._stop_event.is_set():
            try:
                # Read as many bytes as available (non‑blocking)
                data = ser.read(ser.in_waiting or 1)
                if data:
                    self.buffer += data
                    # Process complete lines
                    while b'\n' in self.buffer:
                        line, self.buffer = self.buffer.split(b'\n', 1)
                        line = line.strip()
                        if not line:
                            continue
                        # Try to parse exactly three floats
                        try:
                            parts = line.split(b',')
                            if len(parts) != 3:
                                raise ValueError("Wrong number of fields")
                            pitch  = float(parts[0])
                            roll = -float(parts[1])
                            yaw   = -float(parts[2])
                            print(f"{line.decode()} -> pitch: {pitch:+8.2f}°  roll: {roll:+8.2f}°  yaw: {yaw:+8.2f}°")
                            # Store latest reading
                            try:
                                self.q.put_nowait((pitch, roll, yaw))
                            except queue.Full:
                                try:
                                    self.q.get_nowait()
                                except queue.Empty:
                                    pass
                                self.q.put_nowait((pitch, roll, yaw))
                        except ValueError:
                            # Malformed line – discard it
                            print(f"[WARN] Skipped malformed line: {line[:50]}")
                else:
                    # No data available – prevent busy loop
                    time.sleep(self.read_delay)
            except serial.SerialException as e:
                print(f"[ERROR] Serial read error: {e}", file=sys.stderr)
                break

        ser.close()

# ──────────────────────────────────────────────
# Visualiser
# ──────────────────────────────────────────────

AXIS_LEN = 0.85   # length of body axis arrows

class Visualiser:
    def __init__(self, data_queue):
        self.q = data_queue
        self.pitch = 0.0
        self.roll  = 0.0
        self.yaw   = 0.0

        self.fig = plt.figure(figsize=(9, 7), facecolor="#0d0d0d")
        self.fig.canvas.manager.set_window_title("IMU Orientation Visualiser")
        self.ax = self.fig.add_subplot(111, projection="3d",
                                       facecolor="#0d0d0d")
        self._setup_axes()

        # Persistent drawables we'll replace each frame
        self._box_poly = None
        self._arrows = []
        self._info_text = None

        self.anim_timer = self.fig.canvas.new_timer(interval=30)  # ~33 Hz
        self.anim_timer.add_callback(self._update)
        self.anim_timer.start()

    def _setup_axes(self):
        ax = self.ax
        lim = 1.1
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_zlim(-lim, lim)

        # Grid / pane colours
        for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
            pane.fill = False
            pane.set_edgecolor("#222222")

        ax.grid(True, color="#1e1e1e", linewidth=0.5)

        # Axis labels
        ax.set_xlabel("X (forward)", color="#888888", labelpad=6)
        ax.set_ylabel("Y (left)",    color="#888888", labelpad=6)
        ax.set_zlabel("Z (up)",      color="#888888", labelpad=6)
        ax.tick_params(colors="#444444", labelsize=7)

        # World reference axes (thin, grey)
        origin = np.zeros(3)
        wl = 1.0
        for vec, col in [([wl,0,0],"#ff4444"), ([0,wl,0],"#44ff44"), ([0,0,wl],"#4444ff")]:
            ax.quiver(*origin, *vec, color=col, alpha=0.25,
                      linewidth=1.2, arrow_length_ratio=0.12)

        ax.set_title("IMU Body Orientation", color="#cccccc",
                     fontsize=13, pad=12)

        # Legend
        patches = [
            mpatches.Patch(color="#ff6600", label="X body (forward)"),
            mpatches.Patch(color="#00cc44", label="Y body (left)"),
            mpatches.Patch(color="#3399ff", label="Z body (up)"),
        ]
        ax.legend(handles=patches, loc="upper left",
                  facecolor="#111111", edgecolor="#333333",
                  labelcolor="white", fontsize=8)

    def _update(self):
        # Drain queue → keep latest reading
        latest = None
        while True:
            try:
                latest = self.q.get_nowait()
            except queue.Empty:
                break
        if latest is not None:
            self.pitch, self.roll, self.yaw = latest

        pitch, roll, yaw = self.pitch, self.roll, self.yaw
        R = euler_to_rotation(pitch, roll, yaw)

        # ── Remove old artists ──
        if self._box_poly is not None:
            self._box_poly.remove()
        for a in self._arrows:
            a.remove()
        self._arrows.clear()
        if self._info_text is not None:
            self._info_text.remove()

        # ── Draw body box ──
        faces = rotated_box_faces(R)
        self._box_poly = Poly3DCollection(
            faces,
            alpha=0.30,
            facecolor="#2255aa",
            edgecolor="#5599ff",
            linewidth=0.8,
        )
        self.ax.add_collection3d(self._box_poly)

        # ── Draw body axes ──
        origin = np.zeros(3)
        axes_def = [
            (np.array([1, 0, 0]), "#ff6600"),   # X forward
            (np.array([0, 1, 0]), "#00cc44"),   # Y left
            (np.array([0, 0, 1]), "#3399ff"),   # Z up
        ]
        for body_vec, col in axes_def:
            world_vec = R @ body_vec * AXIS_LEN
            q = self.ax.quiver(
                *origin, *world_vec,
                color=col, linewidth=2.5,
                arrow_length_ratio=0.15,
            )
            self._arrows.append(q)

        # ── HUD text ──
        self._info_text = self.ax.text2D(
            0.02, 0.02,
            f"Pitch: {pitch:+7.2f}°   Roll: {roll:+7.2f}°   Yaw: {yaw:+7.2f}°",
            transform=self.ax.transAxes,
            color="#aaccff", fontsize=9,
            fontfamily="monospace",
            bbox=dict(facecolor="#111111", edgecolor="#333333",
                      alpha=0.7, boxstyle="round,pad=0.3"),
        )

        self.fig.canvas.draw_idle()

    def show(self):
        plt.tight_layout()
        plt.show()


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="IMU serial orientation visualiser")
    parser.add_argument("--port", default="/dev/ttyACM0",
                        help="Serial port (default: /dev/ttyACM0)")
    parser.add_argument("--baud", type=int, default=115200,
                        help="Baud rate (default: 115200)")
    parser.add_argument("--read-delay", type=float, default=0.01,
                        help="Delay (seconds) between serial reads (default: 0.01)")
    args = parser.parse_args()

    data_q = queue.Queue(maxsize=5)

    reader = SerialReader(args.port, args.baud, args.read_delay, data_q)
    reader.start()

    vis = Visualiser(data_q)
    try:
        vis.show()
    finally:
        reader.stop()
        print("[INFO] Shutting down.")


if __name__ == "__main__":
    main()