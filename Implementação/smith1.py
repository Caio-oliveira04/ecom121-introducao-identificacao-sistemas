import pandas as pd
import numpy as np
import os
from scipy.signal import savgol_filter


def Smith1(y, t):
    y0 = y[0]
    yf = np.mean(y[-10:])
    delta_y = yf - y0
    Kp = delta_y

    y_filtrado = savgol_filter(y, 11, 2)

    y1 = y0 + 0.283 * yf
    y2 = y0 + 0.632 * yf

    t1 = t[np.where(y_filtrado >= y1)[0][0]]
    t2 = t[np.where(y_filtrado >= y2)[0][0]]

    tau = 1.5 * (t2 - t1)
    teta = 1.5 * t1 - 0.5 * t2 - t[0]

    return Kp, tau, teta