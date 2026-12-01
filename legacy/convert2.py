import numpy as np
import math
import sounddevice as sd
from scipy.io import wavfile

count = 20
fs = 44100
interval = fs // 100

res = np.fromfile("result.bot1", dtype=np.float32).reshape(-1, count, 3)
out = np.zeros(len(res) * interval)

intervals = len(res)

buffer = np.zeros((int)(interval / 2))

for i, frame in enumerate(res):
    if i % 10 == 0: print(i, "/", intervals);
    i1 = i * interval
    i2 = (i + 1) * interval
    
    for k in range(i1, i2):
        val = 0
        t = k / fs
        for j in range(count):
            f, x, y = frame[j]
            A = 2 * math.sqrt(x * x + y * y)
            phi = math.atan2(y, x)
            # Acos(2Pi * f * t - phi)
            val += A * math.cos(2 * math.pi * f * t + phi)
        h = max(0, i2 - ((k - i1) * 2 + i1)) / interval
        out[k] = val if k - i1 >= (int)(interval / 2) else val * (1 - h) + buffer[k - i1] * h
    
    for k in range(i2, i2 + (int)(interval / 2)):
        val = 0
        t = k / fs
        for j in range(count):
            f, x, y = frame[j]
            A = 2 * math.sqrt(x * x + y * y)
            phi = math.atan2(y, x)
            # Acos(2Pi * f * t - phi)
            val += A * math.cos(2 * math.pi * f * t + phi)
        buffer[k - i2] = val 

wavfile.write("compressed/decoded.wav", fs, (np.clip(out, -1, 1) * 32767).astype(np.int16))
