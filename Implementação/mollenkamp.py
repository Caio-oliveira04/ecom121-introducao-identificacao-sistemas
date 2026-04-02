import pandas as pd
import numpy as np
from scipy.signal import savgol_filter

def mollenkamp(y, t):
    y = savgol_filter(y, 14, 2)

    y0 = y[0]
    yf = np.mean(y[-10:])
    delta_y = yf - y0
    Kp = delta_y

    y15 = y0 + 0.15 * yf
    y45 = y0 + 0.45 * yf
    y75 = y0 + 0.75 * yf

    t1 = t[np.where(y >= y15)[0][0]]
    t2 = t[np.where(y >= y45)[0][0]]
    t3 = t[np.where(y >= y75)[0][0]]

    x = (t2 - t1) / (t3 - t1)

    zeta = (0.0805 - 5.547 * (0.475 - x)**2) / (x - 0.356)

    if zeta < 1:
        f2 = 0.708 * (2.811**zeta)
    else:
        f2 = 2.6 * zeta - 0.60

    wn = f2 / (t3 - t1)

    f3 = 0.922 * (1.66**zeta)
    teta = t2 - (f3 / wn)

    return Kp, zeta, wn, teta