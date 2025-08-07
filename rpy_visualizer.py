import sys
import numpy as np
from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QSlider, QComboBox, QGroupBox
)
from PyQt5.QtCore import Qt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from scipy.spatial.transform import Rotation as R


# ----- Rotation Matrices -----
def rot_x(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1, 0, 0],
                     [0, c, -s],
                     [0, s, c]])

def rot_y(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0, s],
                     [0, 1, 0],
                     [-s, 0, c]])

def rot_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0],
                     [s, c, 0],
                     [0, 0, 1]])

def euler_to_matrix(roll, pitch, yaw, order='zyx', intrinsic=True):
    angles = {'x': rot_x, 'y': rot_y, 'z': rot_z}
    R_matrix = np.eye(3)
    rotations = [angles[axis](angle) for axis, angle in zip(order, [roll, pitch, yaw])]

    angles_in = [roll, pitch, yaw]
    rotations = [angles[axis](angle) for axis, angle in zip(order, angles_in)]

    if intrinsic:
        for rot in reversed(rotations):
            R_matrix = R_matrix @ rot
    else:
        for rot in rotations:
            R_matrix = rot @ R_matrix

    return R_matrix


# ----- Main GUI -----
class RPYVisualizer(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("RPY Rotation Visualizer (PyQt5)")
        self.setMinimumSize(1000, 700)

        self.roll = 0
        self.pitch = 0
        self.yaw = 0
        self.rotation_order = 'zyx'
        self.intrinsic = True

        self.init_ui()
        self.update_plot()

    def init_ui(self):
        layout = QHBoxLayout(self)

        # --- Left Panel (Controls) ---
        control_layout = QVBoxLayout()
        self.add_slider(control_layout, "Roll (°)", self.on_roll_changed)
        self.add_slider(control_layout, "Pitch (°)", self.on_pitch_changed)
        self.add_slider(control_layout, "Yaw (°)", self.on_yaw_changed)

        # Rotation Order Dropdown
        order_box = QGroupBox("Rotation Order")
        order_layout = QVBoxLayout()
        self.order_combo = QComboBox()
        self.order_combo.addItems(["XYZ", "ZYX", "YZX", "ZXY"])
        self.order_combo.setCurrentText("ZYX")
        self.order_combo.currentTextChanged.connect(self.on_order_changed)
        order_layout.addWidget(self.order_combo)
        order_box.setLayout(order_layout)
        control_layout.addWidget(order_box)

        # Frame Reference Dropdown
        ref_box = QGroupBox("Rotation Type")
        ref_layout = QVBoxLayout()
        self.ref_combo = QComboBox()
        self.ref_combo.addItems(["Intrinsic", "Extrinsic"])
        self.ref_combo.setCurrentText("Intrinsic")
        self.ref_combo.currentTextChanged.connect(self.on_type_changed)
        ref_layout.addWidget(self.ref_combo)
        ref_box.setLayout(ref_layout)
        control_layout.addWidget(ref_box)

        layout.addLayout(control_layout)

        # --- Right Panel (Plot) ---
        self.figure = Figure()
        self.canvas = FigureCanvas(self.figure)
        layout.addWidget(self.canvas)

    def add_slider(self, parent_layout, label_text, slot):
        label = QLabel(f"{label_text}: 0°")
        slider = QSlider(Qt.Horizontal)
        slider.setRange(-180, 180)
        slider.setValue(0)
        slider.valueChanged.connect(lambda val, l=label, s=slot: [l.setText(f"{label_text}: {val}°"), s(val)])
        parent_layout.addWidget(label)
        parent_layout.addWidget(slider)

    def on_roll_changed(self, val):
        self.roll = np.radians(val)
        self.update_plot()

    def on_pitch_changed(self, val):
        self.pitch = np.radians(val)
        self.update_plot()

    def on_yaw_changed(self, val):
        self.yaw = np.radians(val)
        self.update_plot()

    def on_order_changed(self, val):
        self.rotation_order = val.lower()
        self.update_plot()

    def on_type_changed(self, val):
        self.intrinsic = (val == "Intrinsic")
        self.update_plot()

    def update_plot(self):
        self.figure.clf()
        ax = self.figure.add_subplot(111, projection='3d')

        # Rotation matrix
        R_body = euler_to_matrix(self.roll, self.pitch, self.yaw,
                                 order=self.rotation_order, intrinsic=self.intrinsic)

        # Global Frame at (0, 0, 0)
        self.draw_frame(ax, np.eye(3), origin=np.zeros(3), label_prefix='G', alpha=1.0)

        # Body Frame at (1, 0, 0)
        offset = np.array([1.0, 0.0, 0.0])
        self.draw_frame(ax, R_body, origin=offset, label_prefix='B', alpha=0.6)

        # Cube at Body Frame
        self.draw_cube(ax, R_body, origin=offset)

        ax.set_xlim([-1, 2])
        ax.set_ylim([-1, 2])
        ax.set_zlim([-1, 2])
        ax.set_box_aspect([1, 1, 1])
        ax.view_init(30, 45)
        ax.set_title("Global Frame at Origin | Body Frame at (1, 0, 0)")
        self.canvas.draw()

    def draw_frame(self, ax, R, origin, label_prefix='F', alpha=1.0):
        colors = ['r', 'g', 'b']
        for i in range(3):
            axis = R[:, i]
            ax.quiver(*origin, *axis, color=colors[i], alpha=alpha, length=0.5)
            ax.text(*(origin + axis * 0.6), f'{label_prefix}{["X", "Y", "Z"][i]}', color=colors[i])

    def draw_cube(self, ax, R, origin):
        cube_size = 0.3
        # Define cube vertices in local frame
        v = np.array([[0, 0, 0],
                      [1, 0, 0],
                      [1, 1, 0],
                      [0, 1, 0],
                      [0, 0, 1],
                      [1, 0, 1],
                      [1, 1, 1],
                      [0, 1, 1]]) * cube_size - cube_size / 2
        # Transform to body frame
        v_transformed = (R @ v.T).T + origin
        # Define cube faces
        faces = [[v_transformed[j] for j in [0, 1, 2, 3]],
                 [v_transformed[j] for j in [4, 5, 6, 7]],
                 [v_transformed[j] for j in [0, 1, 5, 4]],
                 [v_transformed[j] for j in [2, 3, 7, 6]],
                 [v_transformed[j] for j in [1, 2, 6, 5]],
                 [v_transformed[j] for j in [4, 7, 3, 0]]]
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        ax.add_collection3d(Poly3DCollection(faces, facecolors='gray', edgecolors='black', linewidths=0.5, alpha=0.5))


# ----- Run App -----
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = RPYVisualizer()
    window.show()
    sys.exit(app.exec_())
