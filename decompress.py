import numpy as np
import math
import sounddevice as sd
from scipy.io import wavfile

#Main params
from_path = "compressed/compressed_music.bot1" # Path to .bot1 file (compressed)
to_path = "decompressed/decompressed_music.wav" # Path to save .WAV audio file
count = 20 # Count of frequencies in a single sound sample
delta = 100 # Length of single sample (t = s / delta)
fs = 44100 # Count of values per second in outer file

interval = (int)(fs / delta)
half = (int)(interval / 2)

res = np.fromfile(from_path, dtype=np.float32).reshape(-1, count, 3)
out = np.zeros(len(res) * interval)

intervals = len(res)

for i, frame in enumerate(res):
    if i % 10 == 0: print(i, "/", intervals);
    i1 = i * interval
    i2 = (i + 1) * interval
    
    for k in range(i1 - half, i2 + half):
        if (k < 0 or k >= len(out)):
            continue

        w = 1

        if (i != 0 and k < i1 + half):
            w = (k - (i1 - half)) / interval #k - (i1 - half) є [0; interval)
        
        val = 0
        t = k / fs
        for j in range(count):
            f, x, y = frame[j]
            A = 2 * math.sqrt(x * x + y * y)
            phi = math.atan2(y, x)
            # Acos(2Pi * f * t - phi)
            val += A * math.cos(2 * math.pi * f * t + phi)
        out[k] = val * w + out[k] * (1 - w)

wavfile.write(to_path, fs, (np.clip(out, -1, 1) * 32767).astype(np.int16))
