import matplotlib.pyplot as plt
import numpy as np

data = np.loadtxt('magnodata.txt')
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.scatter(data[:, 0], data[:, 1], s=1, alpha=0.9)
plt.title('XY Plane')
plt.xlabel('X'); plt.ylabel('Y')
plt.grid(True); plt.axis('equal')

plt.subplot(1, 3, 2)
plt.scatter(data[:, 0], data[:, 2], s=1, alpha=0.9)
plt.title('XZ Plane')
plt.xlabel('X'); plt.ylabel('Z')
plt.grid(True); plt.axis('equal')

plt.subplot(1, 3, 3)
plt.scatter(data[:, 1], data[:, 2], s=1, alpha=0.9)
plt.title('YZ Plane')
plt.xlabel('Y'); plt.ylabel('Z')
plt.grid(True); plt.axis('equal')

plt.tight_layout()
plt.show()
