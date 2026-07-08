#!/usr/bin/env python3
import serial
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

SERIAL_PORT = '/dev/ttyACM0'   # adjust as needed
BAUD_RATE = 115200
TIMEOUT = 0.01
UPDATE_MS = 100                 # 20 fps, but redraw is now cheap

class VectorVisualizer:
    def __init__(self, root, serial_port, baud_rate):
        self.root = root
        self.root.title("3D Vector Visualizer - Real Time")

        try:
            self.ser = serial.Serial(serial_port, baud_rate, timeout=TIMEOUT)
        except serial.SerialException as e:
            messagebox.showerror("Serial Error", f"Cannot open {serial_port}:\n{e}")
            self.ser = None
            self.root.after(100, self.root.destroy)
            return

        self.last_raw_vector = None
        self.normalize = tk.BooleanVar(value=False)

        self.setup_gui()
        self.setup_plot_objects()   # create static plot elements once

        self.update_from_serial()
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

    def setup_gui(self):
        main_frame = ttk.Frame(self.root, padding=5)
        main_frame.pack(fill=tk.BOTH, expand=True)

        self.fig = plt.Figure(figsize=(6, 5), dpi=100)
        self.ax = self.fig.add_subplot(111, projection='3d')
        self.canvas = FigureCanvasTkAgg(self.fig, master=main_frame)
        self.canvas.get_tk_widget().pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        control_frame = ttk.Frame(main_frame, padding=10)
        control_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=5)

        self.norm_cb = ttk.Checkbutton(
            control_frame, text="Normalize vector",
            variable=self.normalize, command=self.on_normalization_toggle
        )
        self.norm_cb.pack(pady=5, anchor=tk.W)

        self.info_label = ttk.Label(control_frame, text="No data yet", justify=tk.LEFT)
        self.info_label.pack(pady=10, anchor=tk.W)

        self.status_label = ttk.Label(
            control_frame, text=f"Connected to {SERIAL_PORT} @ {BAUD_RATE} baud",
            foreground="green"
        )
        self.status_label.pack(side=tk.BOTTOM, pady=20, anchor=tk.W)

    def setup_plot_objects(self):
        """Create static elements that never change."""
        self.ax.set_xlabel("X")
        self.ax.set_ylabel("Y")
        self.ax.set_zlabel("Z")
        self.ax.set_title("Vector (origin → point)")
        # Origin marker
        self.ax.scatter(0, 0, 0, color='black', s=30, marker='o')
        # Create an empty quiver (will be updated)
        self.quiver = self.ax.quiver(0, 0, 0, 0, 0, 0,
                                     arrow_length_ratio=0.2,
                                     color='red',
                                     linewidth=2,
                                     pivot='tail')
        # Set initial axis limits
        self.ax.set_xlim(-1, 1)
        self.ax.set_ylim(-1, 1)
        self.ax.set_zlim(-1, 1)
        self.ax.set_box_aspect([1, 1, 1])
        self.canvas.draw_idle()

    def update_plot(self, vector):
        """Update the existing quiver arrow (fast)."""
        x, y, z = vector
        # Update the quiver's direction and length
        self.quiver.set_segments([np.array([[0, 0, 0], [x, y, z]])])
        # Optionally update the title to show normalization status
        self.ax.set_title("Vector (origin → point)" + (" [normalized]" if self.normalize.get() else ""))

        # Adjust axis limits dynamically
        if self.normalize.get():
            limit = 1.2
        else:
            mag = np.linalg.norm(vector)
            limit = mag + 0.5 if mag != 0 else 1.0
        self.ax.set_xlim(-limit, limit)
        self.ax.set_ylim(-limit, limit)
        self.ax.set_zlim(-limit, limit)

        self.canvas.draw_idle()   # fast, only redraws changed artists

    def update_info_label(self, raw_vec, norm_vec):
        if raw_vec is None:
            self.info_label.config(text="No data yet")
            return
        raw_text = f"Raw: ({raw_vec[0]:.3f}, {raw_vec[1]:.3f}, {raw_vec[2]:.3f})"
        mag = np.linalg.norm(raw_vec)
        if self.normalize.get():
            norm_text = f"Normalized: ({norm_vec[0]:.3f}, {norm_vec[1]:.3f}, {norm_vec[2]:.3f})"
            self.info_label.config(text=f"{raw_text}\n{norm_text}\nMag: {mag:.2f}")
        else:
            self.info_label.config(text=f"{raw_text}\nMag: {mag:.2f}")

    def on_normalization_toggle(self):
        if self.last_raw_vector is not None:
            vec = self.get_vector_to_plot(self.last_raw_vector)
            self.update_plot(vec)
            norm_vec = self.normalize_vector(self.last_raw_vector) if self.normalize.get() else None
            self.update_info_label(self.last_raw_vector, norm_vec)

    def normalize_vector(self, vec):
        v = np.array(vec)
        n = np.linalg.norm(v)
        if n == 0:
            return (0.0, 0.0, 0.0)
        v /= n
        return (v[0], v[1], v[2])

    def get_vector_to_plot(self, raw_vec):
        return self.normalize_vector(raw_vec) if self.normalize.get() else raw_vec

    def update_from_serial(self):
        if self.ser is None:
            return

        try:
            self.ser.flushInput()
            line = self.ser.readline().decode('utf-8').strip()
        except UnicodeDecodeError:
            line = ""
        except serial.SerialException:
            messagebox.showerror("Serial Error", "Lost connection to serial port.")
            self.on_closing()
            return

        if line:
            parts = line.split(',')
            if len(parts) == 3:
                try:
                    x, y, z = map(float, parts)
                    self.last_raw_vector = (x, y, z)
                    # Debug output – check your console!
                    print(f"Got: {x:.3f}, {y:.3f}, {z:.3f}")

                    vector_to_plot = self.get_vector_to_plot(self.last_raw_vector)
                    self.update_plot(vector_to_plot)

                    norm_vec = self.normalize_vector(self.last_raw_vector) if self.normalize.get() else None
                    self.update_info_label(self.last_raw_vector, norm_vec)
                except ValueError:
                    print(f"Bad float format: {line}")
            else:
                print(f"Wrong number of commas: {line}")

        self.root.after(UPDATE_MS, self.update_from_serial)

    def on_closing(self):
        if self.ser and self.ser.is_open:
            self.ser.close()
        self.root.destroy()

def main():
    root = tk.Tk()
    app = VectorVisualizer(root, SERIAL_PORT, BAUD_RATE)
    root.mainloop()

if __name__ == "__main__":
    main()