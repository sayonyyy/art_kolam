# kolam_draw.py
import matplotlib.pyplot as plt
import numpy as np

def draw_kolam(dots, paths):
    dots = np.array(dots)
    plt.scatter(dots[:,0], dots[:,1], color='black', zorder=2)
    for path in paths:
        path = np.array(path)
        plt.plot(path[:,0], path[:,1], color='blue', zorder=1)
    plt.axis('equal')
    plt.show()
