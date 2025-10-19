import wave
import datetime
import numpy as np
from typing import Optional

class RecordingManager:
    def __init__(self, sample_rate: int = 16000):
        """
        sample_rate: 录音写入的目标采样率 (应与传入 write() 的数据采样率一致)
        默认改为 16000 以匹配识别前已经重采样后的数据, 避免 16k 数据写成 48k 头导致播放加速。
        如需原始 48k 录音, 请在主程序中实例化时显式传 sample_rate=48000 并确保写入的 float32_samples 也是 48k.
        """
        self.sample_rate = sample_rate
        self.is_recording = False
        self.wave_file: Optional[wave.Wave_write] = None
        self.filename: Optional[str] = None
        self.total_frames_written = 0

    def start(self):
        if self.is_recording:
            return self.filename
        now = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        self.filename = f'record_{now}.wav'
        self.wave_file = wave.open(self.filename, 'wb')
        self.wave_file.setnchannels(1)
        self.wave_file.setsampwidth(2)  # int16
        self.wave_file.setframerate(self.sample_rate)
        self.is_recording = True
        return self.filename

    def write(self, float32_samples):
        if not self.is_recording or self.wave_file is None:
            return
        try:
            # float32_samples 假定对应 self.sample_rate
            # 如果需要在此做重采样, 应在调用层完成, 这里保持简单和统一
            pcm16 = (np.clip(float32_samples, -1.0, 1.0) * 32767).astype(np.int16)
            self.wave_file.writeframes(pcm16.tobytes())
            self.total_frames_written += len(pcm16)
        except Exception:
            self.stop()

    def stop(self):
        if self.wave_file:
            try:
                self.wave_file.close()
            except Exception:
                pass
        self.wave_file = None
        self.is_recording = False
        fn = self.filename
        # 可选: 输出最终时长调试信息
        if fn and self.total_frames_written > 0:
            seconds = self.total_frames_written / self.sample_rate
            print(f"[录音] {fn} 总帧 {self.total_frames_written} 约 {seconds:.2f}s @ {self.sample_rate}Hz")
        self.total_frames_written = 0
        self.filename = None
        return fn


class RawStereoRecorder:
    """实时写入原始立体声音频 (通道0=麦克风, 通道1=系统混音)

    使用方式:
        rec = RawStereoRecorder(sample_rate=48000)
        rec.start('raw_stereo_48k.wav')
        ... 多次 rec.write(mic_block, loop_block)  # float32, 单声道, 与 sample_rate 匹配
        rec.stop()

    mic_block / loop_block 可以为 None, 会自动用 0 填充对应声道长度。
    所有写入为追加, 不缓存全部数据, 适合长时录制。
    """
    def __init__(self, sample_rate: int = 48000):
        self.sample_rate = sample_rate
        self.is_recording = False
        self.wave_file: Optional[wave.Wave_write] = None
        self.filename: Optional[str] = None
        self.total_frames = 0

    def start(self, filename: str):
        if self.is_recording:
            return self.filename
        self.filename = filename
        self.wave_file = wave.open(self.filename, 'wb')
        self.wave_file.setnchannels(2)
        self.wave_file.setsampwidth(2)
        self.wave_file.setframerate(self.sample_rate)
        self.is_recording = True
        self.total_frames = 0
        return self.filename

    def write(self, mic_block, loop_block):
        if not self.is_recording or self.wave_file is None:
            return
        if mic_block is None and loop_block is None:
            return
        # 允许其中一个为 None, 用零填充
        if mic_block is None and loop_block is not None:
            mic_block = np.zeros_like(loop_block, dtype=np.float32)
        if loop_block is None and mic_block is not None:
            loop_block = np.zeros_like(mic_block, dtype=np.float32)
        # 安全检查
        if mic_block is None or loop_block is None:
            return
        min_len = min(len(mic_block), len(loop_block))
        if min_len == 0:
            return
        mic_block = mic_block[:min_len]
        loop_block = loop_block[:min_len]
        stereo = np.stack([mic_block, loop_block], axis=1)
        pcm16 = (np.clip(stereo, -1.0, 1.0) * 32767).astype(np.int16)
        self.wave_file.writeframes(pcm16.tobytes())
        self.total_frames += min_len

    def stop(self):
        if self.wave_file:
            try:
                self.wave_file.close()
            except Exception:
                pass
        fn = self.filename
        self.wave_file = None
        self.filename = None
        self.is_recording = False
        if fn and self.total_frames:
            seconds = self.total_frames / self.sample_rate
            print(f"[原始立体声] {fn} {seconds:.2f}s @ {self.sample_rate}Hz")
        self.total_frames = 0
        return fn
