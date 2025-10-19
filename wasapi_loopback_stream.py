import threading
import queue
import numpy as np
import soundcard as sc

class WASAPILoopbackStream:
    """简单的系统混音(loopback)连续采集封装。

    使用 soundcard 通过默认扬声器的 loopback 录制。内部开一个线程持续拉取音频，
    主线程通过 read() 非阻塞获取最新缓冲数据。
    """
    def __init__(self, block_duration: float = 0.1, target_samplerate: int = 48000, channels: int = 2, max_queue_blocks: int = 10):
        self.block_duration = block_duration
        self.target_samplerate = target_samplerate
        self.channels = channels
        self.max_queue_blocks = max_queue_blocks
        self._q: queue.Queue[np.ndarray] = queue.Queue(maxsize=max_queue_blocks)
        self._thread = None
        self._stop_evt = threading.Event()
        self._samplerate = target_samplerate  # 实际采样率(假设 48000)
        self._speaker = None
        self._mic_loop = None

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        # 获取默认扬声器，并获取其 loopback 设备
        self._speaker = sc.default_speaker()
        self._mic_loop = sc.get_microphone(id=self._speaker.name, include_loopback=True)
        frames_per_block = int(self.block_duration * self._samplerate)

        def _worker():
            try:
                with self._mic_loop.recorder(samplerate=self._samplerate) as rec:
                    while not self._stop_evt.is_set():
                        block = rec.record(frames_per_block)  # shape: (frames, ch)
                        if block.ndim == 1:
                            block = block[:, None]
                        if block.shape[1] != self.channels:
                            # 统一到期望声道数，>channels 截断，<channels 复制
                            if block.shape[1] > self.channels:
                                block = block[:, :self.channels]
                            else:
                                block = np.tile(block, (1, self.channels))
                        # 丢弃过旧数据，保持队列最新
                        if self._q.full():
                            try:
                                self._q.get_nowait()
                            except queue.Empty:
                                pass
                        self._q.put(block.astype(np.float32), timeout=0.1)
            except Exception as e:
                # 将异常注入队列(用 None 标识)
                try:
                    self._q.put_nowait(None)  # type: ignore
                except Exception:
                    pass

        self._stop_evt.clear()
        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()

    def read(self):
        """非阻塞读取一个最新块; 若无数据返回 None; 若捕获线程异常也返回 None"""
        try:
            block = self._q.get_nowait()
        except queue.Empty:
            return None
        if block is None:
            return None
        return block

    def stop(self):
        self._stop_evt.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None
        # 清空队列
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break

    def get_samplerate(self):
        return self._samplerate
