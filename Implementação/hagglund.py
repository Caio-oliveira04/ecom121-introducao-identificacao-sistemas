import pandas as pd
import numpy as np
import os
from scipy.signal import savgol_filter

def Hagglund(y, t):
    y0 = y[0]
    yf = np.mean(y[-10:])
    delta_y = yf - y0
    Kp = delta_y

    y_filtrado = savgol_filter(y, 11, 2)

    derivative = np.diff(y_filtrado) / np.diff(t)

    idx = np.argmax(np.abs(derivative))
    R = derivative[idx]

    t_m = t[idx + 1]
    y_m = y[idx + 1]

    t1 = t_m + (y0 - y_m) / R
    teta = t1 - t[0]

    target = y0 + 0.63 * yf
    t2 = t[np.where(y_filtrado >= target)[0][0]]

    tau = t2 - t1

    return Kp, tau, teta