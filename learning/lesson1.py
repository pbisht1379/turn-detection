"""
LESSON 1 -- What you do to ONE single audio file.

Goal: take a .wav off disk and end up with the exact array the model will
eventually eat: float32, mono, 16000 Hz, exactly 8 seconds long, RIGHT-ALIGNED.

Run:  python3 lessons/lesson01_load_audio.py
"""
import os
import numpy as np
import soundfile as sf
import torch, torchaudio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
# HERE = os.path.dirname(os.path.dirname(os.path.abspath(r"C:\Users\yashb\Downloads\audio.wav")))
# CLIP = os.path.join(HERE, "audio", "audio.wav")
CLIP = r"C:\Users\yashb\Downloads\audio.wav"
TARGET_SR = 16000
WINDOW_S = 8.0

def head(n, title):
    print(f"\n{'='*68}\nSTEP {n} -- {title}\n{'='*68}")

# ---------------------------------------------------------------------------
head(0, "Look at the file WITHOUT loading it")
# ---------------------------------------------------------------------------
# A wav file has a small header describing the audio. Reading the header is
# instant even for a 2-hour file. Always look before you load.
info = sf.info(CLIP)
print(info)
print(f"path        : {os.path.basename(CLIP)}")
print(f"samplerate  : {info.samplerate} Hz     <- samples stored per second")
print(f"channels    : {info.channels}          <- 2 = stereo")
print(f"frames      : {info.frames}            <- samples per channel")
print(f"duration    : {info.duration:.3f} s    <- frames / samplerate")
print(f"subtype     : {info.subtype}           <- how each sample is encoded")
print(f"file bytes  : {os.path.getsize(CLIP):,}")
print("\nsanity: frames*channels*2 bytes + 44-byte header ="
      f" {info.frames*info.channels*2 + 44:,}")
print(open(CLIP, "rb").read(44))


# ---------------------------------------------------------------------------
head(1, "Load it. Audio is just a long array of numbers.")
# ---------------------------------------------------------------------------
raw, sr = sf.read(CLIP, dtype="int16")   # ask for the ORIGINAL integers
print(f"type        : {type(raw).__name__}")
print(f"shape       : {raw.shape}   <- (num_samples, num_channels)")
print(f"dtype       : {raw.dtype}")
print(f"value range : {raw.min()} .. {raw.max()}  (int16 can hold -32768..32767)")
print(f"\nfirst 8 samples of channel 0: {raw[:8]}")
print(f"8 samples from the middle   : {raw[len(raw)//2:len(raw)//2+8]}")
print("\nThat is ALL an audio file is: how far the speaker cone should be pushed,")
print(f"measured {sr} times a second. Nothing else. No words, no phonemes.")

# ---------------------------------------------------------------------------
head(2, "int16 -> float32. Why we always convert.")
# ---------------------------------------------------------------------------
# Neural nets want smallish floats centred on 0. Dividing by 32768 maps
# int16 onto [-1, 1). This single line is the #1 source of silent bugs:
# forget it and your model sees numbers ~32000x too big.
x = raw.astype(np.float32) / 32768.0
print(f"int16   {raw.dtype}  range {raw.min():6d} .. {raw.max():6d}")
print(f"float32 {x.dtype} range {x.min():6.3f} .. {x.max():6.3f}")
print("\nRule: load as float32 in [-1,1] and never think about int16 again.")

# # ---------------------------------------------------------------------------
# head(3, "Stereo -> mono")
# # ---------------------------------------------------------------------------
# # The model has one input channel. Two mics of the same voice carry no extra
# # information for us, so we average them.
mono = x
# print(f"before: {x.shape}  (2 channels)")
# print(f"after : {mono.shape}  (1 channel)  <- averaged")
# print(f"duration unchanged: {len(mono)/sr:.3f} s")

# ---------------------------------------------------------------------------
head(4, "Resample 44100 Hz -> 16000 Hz")
# ---------------------------------------------------------------------------
# Speech lives below 8 kHz. By Nyquist, 16000 Hz sampling captures everything
# up to 8000 Hz -- enough. Whisper, wav2vec2, Silero VAD all assume 16 kHz.
# Feeding 44.1 kHz audio to a 16 kHz model does not crash; it just makes every
# sound 2.75x too slow and your accuracy quietly dies.
wav = torch.from_numpy(mono)                      # torchaudio works on tensors
wav16 = torchaudio.functional.resample(wav, sr, TARGET_SR)
print(f"before: {len(wav):6d} samples @ {sr} Hz = {len(wav)/sr:.3f} s")
print(f"after : {len(wav16):6d} samples @ {TARGET_SR} Hz = {len(wav16)/TARGET_SR:.3f} s")
print(f"ratio : {len(wav)/len(wav16):.4f}  (should be {sr/TARGET_SR:.4f})")
print("\nDuration is identical -- we kept the same seconds, stored with fewer")
print("numbers per second. Resampling is NOT cropping.")

# # ---------------------------------------------------------------------------
head(5, "Loudness: peak vs RMS")
# # ---------------------------------------------------------------------------
peak = wav16.abs().max().item()
rms = wav16.pow(2).mean().sqrt().item()
print(f"peak amplitude : {peak:.4f}   (loudest single sample)")
print(f"RMS amplitude  : {rms:.4f}   (typical sample -- what you *hear* as loud)")
print(f"RMS in dBFS    : {20*np.log10(rms+1e-9):.1f} dB")
print("\nMics differ wildly in gain, so we peak-normalise every clip to 0.95.")
wav16 = wav16 / (peak + 1e-9) * 0.95

# ---------------------------------------------------------------------------
head(6, "Frame energy -- how the pause is actually found")
# ---------------------------------------------------------------------------
# Chop the waveform into 25 ms windows every 10 ms and measure energy in each.
# This 10 ms grid is the heartbeat of all speech processing; the spectrogram
# in lesson 2 uses exactly the same grid.
frame_len = int(0.025 * TARGET_SR)   # 400 samples
hop = int(0.010 * TARGET_SR)         # 160 samples
frames = wav16.unfold(0, frame_len, hop)          # (n_frames, 400)
energy_db = 20 * torch.log10(frames.pow(2).mean(1).sqrt() + 1e-9)
print(f"frame_len={frame_len} samples (25 ms), hop={hop} samples (10 ms)")
print(f"frames tensor: {tuple(frames.shape)}  <- {frames.shape[0]} frames")
print(f"energy per frame, dB: min {energy_db.min():.0f}  max {energy_db.max():.0f}")

speech = (energy_db > energy_db.max() - 35)        # crude VAD threshold
last_speech_frame = int(torch.nonzero(speech)[-1])
trailing_silence_s = (len(speech) - 1 - last_speech_frame) * 0.010
print(f"\nlast frame with speech : {last_speech_frame} of {len(speech)-1}")
print(f"trailing silence       : {trailing_silence_s*1000:.0f} ms")
print("\n^ THIS number is all a plain VAD knows. A fixed 700 ms timeout would")
print("  fire here regardless of whether the sentence finished. Our whole")
print("  project is about using the SHAPE of the audio before the pause too.")

# ---------------------------------------------------------------------------
head(7, "Right-align to exactly 8 seconds -- the one that bites everyone")
# ---------------------------------------------------------------------------
# The event we care about (the endpoint) is at the END of the clip. So:
#   too long  -> keep the LAST 8 s, throw away the beginning
#   too short -> pad with silence on the LEFT
# Do it the other way round and the pause slides to a random position; the
# model still trains, still shows a loss curve, and is just quietly worse.
def right_align(w, n_target):
    if len(w) >= n_target:
        return w[-n_target:]
    return torch.cat([torch.zeros(n_target - len(w)), w])

n_target = int(WINDOW_S * TARGET_SR)     # 128000
aligned = right_align(wav16, n_target)
print(f"target length : {n_target} samples = {WINDOW_S} s")
print(f"clip length   : {len(wav16)} samples = {len(wav16)/TARGET_SR:.3f} s")
print(f"-> {'cropped' if len(wav16)>=n_target else 'left-padded'}")
print(f"result        : {tuple(aligned.shape)}  dtype {aligned.dtype}")
pad_n = n_target - len(wav16)
print(f"first {min(pad_n,5)} values (should be pad zeros): {aligned[:5].tolist()}")
print(f"last 5 values (real audio tail): "
      f"{[round(v,5) for v in aligned[-5:].tolist()]}")

# ---------------------------------------------------------------------------
head(8, "The finished object")
# ---------------------------------------------------------------------------
print(f"tensor {tuple(aligned.shape)}  {aligned.dtype}  "
      f"sr={TARGET_SR}  mono  range [{aligned.min():.3f}, {aligned.max():.3f}]")
print("\nEVERY clip in the dataset becomes exactly this shape. That uniformity")
print("is what lets us stack 32 of them into a batch in lesson 3.")

# ---------------------------------------------------------------------------
# Picture
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(4, 1, figsize=(11, 9))
t = np.arange(len(wav16)) / TARGET_SR
ax[0].plot(t, wav16.numpy(), lw=0.4, color="#3b6ea5")
ax[0].axvspan(last_speech_frame*0.010, t[-1], color="#e0a458", alpha=.35,
              label=f"trailing pause {trailing_silence_s*1000:.0f} ms")
ax[0].set_title("1. the whole clip, 16 kHz mono  (each x-unit = 16000 numbers)")
ax[0].set_xlabel("seconds"); ax[0].legend(loc="upper left")

z0 = int(0.60*TARGET_SR); z1 = z0 + int(0.025*TARGET_SR)
ax[1].plot(np.arange(z0, z1)/TARGET_SR, wav16[z0:z1].numpy(), "o-", ms=3, lw=.8,
           color="#3b6ea5")
ax[1].set_title("2. zoom: 25 ms (400 samples). The dots ARE the file.")
ax[1].set_xlabel("seconds")

ax[2].plot(np.arange(len(energy_db))*0.010, energy_db.numpy(), color="#7a5195")
ax[2].axhline(float(energy_db.max()-35), ls="--", c="grey", label="speech threshold")
ax[2].set_title("3. frame energy (dB) on the 10 ms grid -- this is what a VAD sees")
ax[2].set_xlabel("seconds"); ax[2].legend(loc="lower left")

ta = np.arange(len(aligned)) / TARGET_SR
ax[3].plot(ta, aligned.numpy(), lw=0.4, color="#2e8b6f")
ax[3].axvspan(0, pad_n/TARGET_SR, color="#cccccc", alpha=.6, label="left-pad (silence)")
ax[3].set_title("4. right-aligned to 8.000 s -- the endpoint always sits at the far right")
ax[3].set_xlabel("seconds"); ax[3].legend(loc="upper left")
plt.tight_layout()
os.makedirs(os.path.join(HERE, "figs"), exist_ok=True)
out = os.path.join(HERE, "figs", "lesson01.png")
plt.savefig(out, dpi=120)
print(f"\nfigure -> {out}")