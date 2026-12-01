import numpy as np
import sounddevice as sd
from scipy.io import wavfile

fs, raw = wavfile.read("raw/sound2.wav")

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

data = np.concatenate([data, data])

sd.play(data, fs)
sd.wait()
