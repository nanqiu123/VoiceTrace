import time
import threading
import queue
import numpy as np
from PyQt5.QtCore import QObject, pyqtSignal

class RecognizerWorker(QObject):
    partialReady = pyqtSignal(str)
    finalReady = pyqtSignal(str)
    errorSignal = pyqtSignal(str)

    def __init__(self, recognizer, sample_rate=16000, min_partial_interval=0.25):
        super().__init__()
        self.recognizer = recognizer
        self.sample_rate = sample_rate
        self.min_partial_interval = min_partial_interval
        self.stream = self.recognizer.create_stream()
        self._audio_q = queue.Queue()
        self._running = False
        self._thread = None
        self._last_partial_time = 0.0

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1)
        self._thread = None

    def push_audio(self, pcm: np.ndarray):
        if not self._running:
            return
        if pcm.dtype != np.float32:
            pcm = pcm.astype(np.float32)
        self._audio_q.put(pcm)

    def _loop(self):
        try:
            while self._running:
                try:
                    block = self._audio_q.get(timeout=0.05)
                except queue.Empty:
                    block = None
                if block is not None:
                    # sherpa-onnx 的标准用法是 stream.accept_waveform(sample_rate, pcm)
                    # 兼容旧/不同版本：优先尝试 (sr, data)，失败再尝试 (data)
                    try:
                        self.stream.accept_waveform(self.sample_rate, block)
                    except TypeError:
                        try:
                            self.stream.accept_waveform(block)
                        except Exception as e:
                            self.errorSignal.emit(f"accept_waveform failed: {e}")
                            continue

                # 尝试解码（保持低延迟）
                while self.recognizer.is_ready(self.stream):
                    self.recognizer.decode_stream(self.stream)

                now = time.time()
                if now - self._last_partial_time >= self.min_partial_interval:
                    res = self.recognizer.get_result(self.stream)
                    # 兼容 res 可能是字符串或含 text 属性的对象
                    if isinstance(res, str):
                        txt = res.strip()
                    else:
                        txt = getattr(res, 'text', '')
                        if isinstance(txt, str):
                            txt = txt.strip()
                        else:
                            txt = ''
                    if txt:
                        self.partialReady.emit(txt)
                    self._last_partial_time = now

                if self.recognizer.is_endpoint(self.stream):
                    res = self.recognizer.get_result(self.stream)
                    if isinstance(res, str):
                        final_txt = res.strip()
                    else:
                        final_txt = getattr(res, 'text', '')
                        if isinstance(final_txt, str):
                            final_txt = final_txt.strip()
                        else:
                            final_txt = ''
                    if final_txt:
                        self.finalReady.emit(final_txt)
                    # sherpa-onnx Python API 的 reset 为 recognizer.reset(stream)
                    try:
                        self.recognizer.reset(self.stream)
                    except Exception:
                        # 若存在 reset_stream 备用
                        try:
                            self.recognizer.reset_stream(self.stream)
                        except Exception:
                            pass
                    self.stream = self.recognizer.create_stream()
                    self._last_partial_time = 0.0
                time.sleep(0.005)
        except Exception as e:
            self.errorSignal.emit(str(e))
            self._running = False
