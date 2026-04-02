import pandas as pd
import numpy as np
from scipy.signal import savgol_filter

def smith2(y, t):
    y = savgol_filter(y, 11, 2)

    y0 = y[0]
    yf = np.mean(y[-10:])
    delta_y = yf - y0
    Kp = delta_y

    idx = np.where(y >= y0 + 0.02 * delta_y)[0][0]
    teta = t[idx]

    y20 = y0 + 0.20 * delta_y
    y60 = y0 + 0.60 * delta_y

    t20 = t[np.where(y >= y20)[0][0]] - teta
    t60 = t[np.where(y >= y60)[0][0]] - teta

    razao = t20 / t60

    v_razao = np.array([0.28, 0.33, 0.40, 0.50, 0.55, 0.60])
    v_zeta = np.array([3.0, 2.0, 1.0, 0.5, 0.2, 0.1])
    v_t60_tau = np.array([10.0, 5.0, 2.0, 1.5, 1.2, 1.0])

    zeta = np.interp(razao, v_razao, v_zeta)
    tau = t60 / np.interp(razao, v_razao, v_t60_tau)

    return Kp, zeta, tau, teta