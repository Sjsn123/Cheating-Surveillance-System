import sounddevice as sd
import soundfile as sf
import numpy as np
import threading
import time

class VoiceRecorder:
    def __init__(self, filename="session.wav", samplerate=16000, channels=1, chunk=0.5, threshold=0.008):
        self.filename = filename
        self.samplerate = samplerate
        self.channels = channels
        self.chunk = chunk          # seconds per audio block
        self.threshold = threshold  # talking threshold
        self.recording = False
        self.audio_data = []
        self.thread = None
        self.alert_count = 0  # number of warnings given

    def _record_loop(self):
        while self.recording:
            try:
                rec = sd.rec(int(self.chunk * self.samplerate), samplerate=self.samplerate, channels=self.channels, blocking=True)
                self.audio_data.append(rec)
                # Calculate volume
                vol = float(np.linalg.norm(rec)/rec.size)
                if vol > self.threshold:
                    self.alert_count += 1
            except Exception as e:
                print("Voice record error:", e)

    def start(self):
        self.recording = True
        self.thread = threading.Thread(target=self._record_loop)
        self.thread.start()

    def stop(self):
        self.recording = False
        if self.thread:
            self.thread.join()
        # Save all audio to file
        if self.audio_data:
            data = np.concatenate(self.audio_data, axis=0)
            sf.write(self.filename, data, self.samplerate)
