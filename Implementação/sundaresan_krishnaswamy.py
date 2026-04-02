import pandas as pd
import numpy as np
import os
from scipy.signal import savgol_filter

def Sundaresan_Krishnaswamy(y, t):
    y0 = y[0]
    yf = np.mean(y[-10:])
    delta_y = yf - y0
    Kp = delta_y

    y_filtrado = savgol_filter(y, 11, 2)

    y1 = y0 + 0.353 * yf
    y2 = y0 + 0.853 * yf

    t1 = t[np.where(y_filtrado >= y1)[0][0]]
    t2 = t[np.where(y_filtrado >= y2)[0][0]]

    t1 -= t[0]
    t2 -= t[0]

    tau = 0.67 * (t2 - t1)
    teta = 1.3 * t1 - 0.29 * t2

    return Kp, tau, teta