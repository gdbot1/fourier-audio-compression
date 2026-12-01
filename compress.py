import numpy as np
import math
import sounddevice as sd
from scipy.io import wavfile

#Main params
from_path = "raw/music.wav" # Path to original .WAV audio file
to_path = "compressed/compressed_music.bot1" # Path to save .bot1 audio file (compressed)
count = 20 # Count of frequencies in a single sound sample
delta = 100 # Length of single sample (in ms)
from_frequencies = 20 # Start of a frequencies limit
to_frequencies = 20000 # End of a frequencies limit
delta_frequencies = 20 # Frequencie's step

fs, raw = wavfile.read(from_path)

if raw.dtype == np.uint8:
    data = (raw.astype(np.float64) - 128) / 128
elif raw.dtype == np.int16:
    data = raw.astype(np.float64) / 32768
elif raw.dtype == np.int32:
    data = raw.astype(np.float64) / 2147483648
else:
    data = raw.astype(np.float64)

if data.ndim > 1:
    data = data.mean(axis=1)

interval = (int)(fs / delta) # 441 per interval
intervals = (int)(len(data) / interval);

def fit_list(arr, n=100, fill=0):
    return arr[:n] + [fill] * (n - len(arr))

def integral_x(i1, i2, f, values, fs):
    dt = 1 / fs
    res = 0.0
    previous = 0
    for i in range(i1, i2):
        t = i * dt
        val = values[i] * math.cos(2 * math.pi * f * t)

        s = (min(previous, val) + (max(previous, val) - min(previous, val)) / 2) * dt
        
        previous = val
        
        if i == i1:
            continue
        
        res += s

    return res

def integral_y(i1, i2, f, values, fs):
    dt = 1 / fs
    res = 0.0
    previous = 0
    for i in range(i1, i2):
        t = i * dt
        val = -values[i] * math.sin(2 * math.pi * f * t)

        s = (min(previous, val) + (max(previous, val) - min(previous, val)) / 2) * dt
        
        previous = val
        
        if i == i1:
            continue
        
        res += s
    return res

result = np.zeros((intervals, count, 3), dtype=np.float32)

for i in range(intervals):
    i1 = i * interval
    i2 = (i + 1) * interval
    print(i, "/", intervals)

    frequencies = []
    
    prelastA = math.inf
    lastA = math.inf
    (lastA, lastF, lastX, lastY) = (math.inf, 0, 0, 0)
    for f in range(from_frequencies, to_frequencies, delta_frequencies):
        # x = int(i, i + 1)g(t)cos(2Pift)dt, y = -int(i, i + 1)g(t)sin(2Pift)
        T = ((i2 - i1) / fs)
        x = integral_x(i1, i2, f, data, fs) / T
        y = integral_y(i1, i2, f, data, fs) / T
        A = 2 * math.sqrt(x * x + y * y)

        if (A < lastA and prelastA < lastA): # fount the top
            frequencies.append((lastA, lastF, (float)(lastX), (float)(lastY)))
        
        prelastA = lastA
        (lastA, lastF, lastX, lastY) = (A, f, x, y)

    frequencies.sort(reverse=True)

    frequencies = fit_list(frequencies, count, (0, 0, 0, 0))

    result[i] = [(f, x, y) for A, f, x, y in frequencies]

print("fs:",fs)

result.tofile(to_path)

sd.play(data, fs)
sd.wait()
