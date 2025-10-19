import threading
import queue
import numpy as np
import soundfile as sf
from PyQt5.QtCore import QObject, pyqtSignal

class FileRecognitionWorker(QObject):
    progressChanged = pyqtSignal(int)          # 0-100
    segmentReady = pyqtSignal(str, float, float)  # text, start_time, end_time
    finished = pyqtSignal()
    errorSignal = pyqtSignal(str)

    def __init__(self, recognizer, filepath: str, target_sample_rate: int = 16000, chunk_seconds: float = 5.0):
        super().__init__()
        self.recognizer = recognizer
        self.filepath = filepath
        self.target_sr = target_sample_rate
        self.chunk_seconds = chunk_seconds
        self._thread = None
        self._running = False

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False

    def _resample(self, data: np.ndarray, src_sr: int, dst_sr: int):
        if src_sr == dst_sr:
            return data.astype(np.float32)
        n = int(len(data) * dst_sr / src_sr)
        if n < 2:
            return np.zeros(0, dtype=np.float32)
        xp = np.linspace(0, 1, len(data), endpoint=False)
        xq = np.linspace(0, 1, n, endpoint=False)
        return np.interp(xq, xp, data).astype(np.float32)

    def _run(self):
        try:
            f = sf.SoundFile(self.filepath, 'r')
            src_sr = f.samplerate
            total_frames = len(f)
            chunk_frames = int(self.chunk_seconds * src_sr)
            processed_frames = 0
            current_time = 0.0

            # 创建新的流
            stream = self.recognizer.create_stream()

            while self._running:
                frames = f.read(frames=chunk_frames, dtype='float32', always_2d=True)
                if frames.size == 0:
                    break
                # 转单声道
                mono = frames.mean(axis=1)
                # 重采样到目标采样率
                mono = self._resample(mono, src_sr, self.target_sr)
                # 送入流
                try:
                    stream.accept_waveform(self.target_sr, mono)
                except TypeError:
                    stream.accept_waveform(mono)

                # 解码直到暂时没有可用
                while self.recognizer.is_ready(stream):
                    self.recognizer.decode_stream(stream)

                # 检查是否达到端点（或 chunk 完毕后强行取结果）
                if self.recognizer.is_endpoint(stream):
                    res = self.recognizer.get_result(stream)
                    if isinstance(res, str):
                        txt = res.strip()
                    else:
                        txt = getattr(res, 'text', '')
                        if isinstance(txt, str):
                            txt = txt.strip()
                        else:
                            txt = ''
                    if txt:
                        # 估计时间区间：current_time 到 current_time + chunk_seconds（粗略）
                        start_t = current_time
                        end_t = current_time + self.chunk_seconds
                        self.segmentReady.emit(txt, start_t, end_t)
                    try:
                        self.recognizer.reset(stream)
                    except Exception:
                        try:
                            self.recognizer.reset_stream(stream)
                        except Exception:
                            pass
                    stream = self.recognizer.create_stream()

                processed_frames += len(frames)
                current_time = processed_frames / src_sr
                progress = int(processed_frames * 100 / total_frames)
                self.progressChanged.emit(min(progress, 100))

            # 收尾：取最终结果
            res = self.recognizer.get_result(stream)
            if isinstance(res, str):
                final_txt = res.strip()
            else:
                final_txt = getattr(res, 'text', '')
                if isinstance(final_txt, str):
                    final_txt = final_txt.strip()
                else:
                    final_txt = ''
            if final_txt:
                start_t = max(0.0, current_time - self.chunk_seconds)
                end_t = current_time
                self.segmentReady.emit(final_txt, start_t, end_t)

            self.progressChanged.emit(100)
            self.finished.emit()
        except Exception as e:
            self.errorSignal.emit(str(e))
        finally:
            self._running = False
            try:
                f.close()
            except Exception:
                pass
