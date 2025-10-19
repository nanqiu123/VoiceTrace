import datetime
import sys
from pathlib import Path
import time
from PyQt5 import QtWidgets, QtCore, uic
import sounddevice as sd
import numpy as np

from overlay import DesktopSubtitleOverlay
from recognition import get_args, create_recognizer
from recognizer_worker import RecognizerWorker
from recorder import RawStereoRecorder
from wasapi_loopback_stream import WASAPILoopbackStream
from file_recognition_worker import FileRecognitionWorker

class SpeechRecognitionApp(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        uic.loadUi(Path(__file__).parent / 'ui' / 'main_window.ui', self)

        # Overlays & helpers
        self.subtitle_overlay = DesktopSubtitleOverlay()
        self.subtitle_overlay.hide()
        self.enable_raw_stereo = True
        self.raw_stereo_recorder = RawStereoRecorder(sample_rate=48000)
        self.loopback_stream = None
        self.audio_source_mode = 'mic'

        # meetingPage控件获取和按钮绑定
        self.meeting_text_area = self.findChild(QtWidgets.QTextEdit, 'meeting_text_area')
        self.meeting_start_button = self.findChild(QtWidgets.QPushButton, 'meeting_start_button')
        self.meeting_export_button = self.findChild(QtWidgets.QPushButton, 'meeting_export_button')
        self.meeting_subtitle_btn = self.findChild(QtWidgets.QPushButton, 'meeting_subtitle_btn')
        self.meeting_record_btn = self.findChild(QtWidgets.QPushButton, 'meeting_record_btn')
        self.meeting_source_combo = self.findChild(QtWidgets.QComboBox, 'meeting_source_combo')
        self.meeting_device_combo = self.findChild(QtWidgets.QComboBox, 'meeting_device_combo')
        self.meeting_refresh_button = self.findChild(QtWidgets.QPushButton, 'meeting_refresh_button')

        self.meeting_export_button.setEnabled(False)
        self.meeting_subtitle_btn.setEnabled(False)
        self.meeting_record_btn.setEnabled(False)

        self.meeting_source_combo.currentIndexChanged.connect(self._on_source_changed)
        self.meeting_refresh_button.clicked.connect(self.refresh_devices)
        self.meeting_start_button.clicked.connect(self.toggle_recognition)
        self.meeting_export_button.clicked.connect(self.export_text)
        self.meeting_record_btn.clicked.connect(self.toggle_recording)
        self.meeting_subtitle_btn.clicked.connect(self.toggle_subtitle_overlay)

        # 识别状态变量
        # 采集定时器仅负责采集，不做解码
        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self._capture_loop)
        self.recognizer = None
        self.stream = None  # 不再直接使用 UI 线程内 stream
        self.worker = None   # 后台识别线程
        self.running = False
        self.sample_rate = 48000
        self.samples_per_read = int(0.1 * self.sample_rate)
        self.selected_device = None
        self.last_result = ''
        self.has_final_result = False
        self.is_loading = False  # 是否处于模型/音频启动加载阶段
        # 计时相关
        self.recognition_start_time = None
        self.elapsed_timer = QtCore.QTimer(self)
        self.elapsed_timer.setInterval(1000)
        self.elapsed_timer.timeout.connect(self._update_elapsed_time)

        # 在界面右下角添加一个 QLabel 用于显示时长
        self.elapsed_label = QtWidgets.QLabel('已运行: 00:00')
        font = self.elapsed_label.font()
        font.setPointSize(max(font.pointSize()-1, 9))
        self.elapsed_label.setFont(font)
        self.elapsed_label.setStyleSheet('color: #666;')
        # 将 label 插入主布局底部
        if hasattr(self, 'verticalLayout'):
            self.verticalLayout.addWidget(self.elapsed_label)
        # 初始化设备与源
        self.refresh_devices()
        self._on_source_changed(self.meeting_source_combo.currentIndex())
        self.setWindowTitle('语音识别 Demo')
        # 标签页导航
        self.tab_widget = self.findChild(QtWidgets.QTabWidget, 'tabWidget')
        # 若需要可以在此设置 tab 样式
        if self.tab_widget:
            self.tab_widget.setTabPosition(QtWidgets.QTabWidget.North)

        # 文件识别页控件
        self.file_select_btn = self.findChild(QtWidgets.QPushButton, 'btn_select_file')
        self.file_label_name = self.findChild(QtWidgets.QLabel, 'label_file_name')
        self.file_start_btn = self.findChild(QtWidgets.QPushButton, 'btn_start_recognize')
        self.file_stop_btn = self.findChild(QtWidgets.QPushButton, 'btn_stop_recognize')
        self.file_progress = self.findChild(QtWidgets.QProgressBar, 'progress_file_recognize')
        self.file_result_text = self.findChild(QtWidgets.QTextEdit, 'text_file_result')
        self.file_export_txt_btn = self.findChild(QtWidgets.QPushButton, 'btn_export_txt')
        self.file_export_srt_btn = self.findChild(QtWidgets.QPushButton, 'btn_export_srt')

        # 初始化文件页状态
        self.current_file_path = None
        self.file_segments = []  # (text, start, end)
        self.file_worker = None
        if self.file_stop_btn:
            self.file_stop_btn.setEnabled(False)
        if self.file_start_btn:
            self.file_start_btn.setEnabled(False)
        if self.file_export_txt_btn:
            self.file_export_txt_btn.setEnabled(False)
        if self.file_export_srt_btn:
            self.file_export_srt_btn.setEnabled(False)
        if self.file_progress:
            self.file_progress.setValue(0)

        # 绑定文件页事件
        if self.file_select_btn:
            self.file_select_btn.clicked.connect(self._select_audio_file)
        if self.file_start_btn:
            self.file_start_btn.clicked.connect(self._start_file_recognition)
        if self.file_stop_btn:
            self.file_stop_btn.clicked.connect(self._stop_file_recognition)
        if self.file_export_txt_btn:
            self.file_export_txt_btn.clicked.connect(lambda: self._export_file_result('txt'))
        if self.file_export_srt_btn:
            self.file_export_srt_btn.clicked.connect(lambda: self._export_file_result('srt'))

    def _on_source_changed(self, idx):
        text = self.meeting_source_combo.currentText()
        if text.startswith('麦克风+'):  # 麦克风+系统混音
            mode = 'mic_loopback'
        elif text.startswith('系统混音'):
            mode = 'loopback'
        else:
            mode = 'mic'
        self.audio_source_mode = mode
        if mode in ('mic', 'mic_loopback'):
            self.meeting_device_combo.setEnabled(True)
            self.meeting_refresh_button.setEnabled(True)
        else:
            self.meeting_device_combo.setEnabled(False)
            self.meeting_refresh_button.setEnabled(False)
        self.last_result = ''
        if self.meeting_subtitle_btn.isChecked():
            self.subtitle_overlay.set_text('')

    # UI handlers
    def toggle_subtitle_overlay(self):
        if self.meeting_subtitle_btn.isChecked():
            self.meeting_subtitle_btn.setText('关闭桌面字幕')
            self.subtitle_overlay.show()
        else:
            self.meeting_subtitle_btn.setText('开启桌面字幕')
            self.subtitle_overlay.hide()

    def refresh_devices(self):
        self.meeting_device_combo.clear()
        devices = sd.query_devices()
        input_devices = [
            (i, d['name']) for i, d in enumerate(devices)
            if d['max_input_channels'] > 0 and ('麦克风' in d['name'] or 'mic' in d['name'].lower())
        ]
        for idx, name in input_devices:
            self.meeting_device_combo.addItem(f"{idx}: {name}", idx)
        if input_devices:
            self.meeting_device_combo.setCurrentIndex(0)

    def start_recognition(self):
        self.meeting_text_area.append('正在加载模型，请稍候...')
        self.meeting_start_button.setEnabled(False)
        self.meeting_export_button.setEnabled(False)
        self.has_final_result = False
        self.is_loading = True
        QtWidgets.QApplication.processEvents()
        # 分离模型加载与音频初始化错误，便于诊断
        try:
            args = get_args()
            self.recognizer = create_recognizer(args)
            # stream 由工作线程内部创建
        except Exception as e:
            self.meeting_text_area.append(f"[模型加载失败] {e}")
            self._reset_buttons_after_failure()
            return
        self.running = True
        self.meeting_text_area.append('模型加载完成，开始识别...')
        self.last_result = ''
        # 根据音源类型启动
        try:
            if self.audio_source_mode == 'mic':
                self.selected_device = self.meeting_device_combo.currentData()
                self.audio_stream = sd.InputStream(
                    device=self.selected_device,
                    channels=1,
                    dtype="float32",
                    samplerate=self.sample_rate
                )
                self.audio_stream.start()
            elif self.audio_source_mode == 'loopback':
                self.loopback_stream = WASAPILoopbackStream(block_duration=0.1)
                self.loopback_stream.start()
            elif self.audio_source_mode == 'mic_loopback':
                # 启动麦克风
                self.selected_device = self.meeting_device_combo.currentData()
                self.audio_stream = sd.InputStream(
                    device=self.selected_device,
                    channels=1,
                    dtype="float32",
                    samplerate=self.sample_rate
                )
                self.audio_stream.start()
                # 启动系统混音
                self.loopback_stream = WASAPILoopbackStream(block_duration=0.1)
                self.loopback_stream.start()
        except Exception as e:
            self.meeting_text_area.append(f"[音频初始化失败] {e}")
            self.running = False
            self._reset_buttons_after_failure()
            return
        # 切换按钮文案为“停止识别”
        self.meeting_start_button.setText('停止识别')
        self.meeting_start_button.setEnabled(True)
        self.is_loading = False
        self.meeting_subtitle_btn.setEnabled(True)
        self.meeting_record_btn.setEnabled(True)
        # 启动后端识别线程
        if self.worker:
            try:
                self.worker.stop()
            except Exception:
                pass
            self.worker = None
        self.worker = RecognizerWorker(self.recognizer, sample_rate=16000)
        self.worker.partialReady.connect(self._on_worker_partial)
        self.worker.finalReady.connect(self._on_worker_final)
        self.worker.errorSignal.connect(self._on_worker_error)
        self.worker.start()
        self.timer.start(50)  # 纯采集频率
        # 启动计时
        self.recognition_start_time = time.time()
        self._update_elapsed_time()
        if not self.elapsed_timer.isActive():
            self.elapsed_timer.start()

    def _reset_buttons_after_failure(self):
        self.meeting_start_button.setEnabled(True)
        self.meeting_subtitle_btn.setEnabled(False)
        if self.meeting_subtitle_btn.isChecked():
            self.meeting_subtitle_btn.setChecked(False)
            self.meeting_subtitle_btn.setText('开启桌面字幕')
            self.subtitle_overlay.hide()
        self.meeting_record_btn.setEnabled(False)
        self.meeting_start_button.setText('开始识别')
        self.is_loading = False
        # 停止计时
        self.elapsed_timer.stop()
        self.recognition_start_time = None
        self._update_elapsed_time()

    def stop_recognition(self):
        if self.raw_stereo_recorder.is_recording:
            fn_raw = self.raw_stereo_recorder.stop()
            if fn_raw:
                self.meeting_text_area.append(f'[原始录音] 结束: {fn_raw}')
        self.running = False
        self.timer.stop()
        if self.worker:
            try:
                self.worker.stop()
            except Exception:
                pass
            self.worker = None
        # 停止音频流
        if self.audio_source_mode == 'mic' and hasattr(self, 'audio_stream'):
            try:
                self.audio_stream.stop()
                self.audio_stream.close()
            except Exception:
                pass
        elif self.audio_source_mode == 'loopback' and self.loopback_stream:
            self.loopback_stream.stop()
            self.loopback_stream = None
        self.meeting_start_button.setEnabled(True)
        self.meeting_text_area.append('已停止识别')
        self.last_result = ''
        if self.meeting_subtitle_btn.isChecked():
            self.meeting_subtitle_btn.setChecked(False)
        self.meeting_subtitle_btn.setText('开启桌面字幕')
        self.subtitle_overlay.hide()
        self.meeting_subtitle_btn.setEnabled(False)
        self.meeting_record_btn.setEnabled(False)
        self.meeting_record_btn.setText('开始录音')
        self.meeting_start_button.setText('开始识别')
        self.is_loading = False
        # 停止计时(不清空显示, 保留上次运行总时长, 直到下一次 start 覆盖)
        self.elapsed_timer.stop()
        # 不再将 recognition_start_time 置空, 这样 label 保留最终时长
        # 下次 start_recognition 会重新赋值并刷新

        # 释放 loopback（包括混合模式）
        if self.audio_source_mode in ('loopback', 'mic_loopback') and self.loopback_stream:
            try:
                self.loopback_stream.stop()
            except Exception:
                pass
            self.loopback_stream = None

        # 如果是混合模式, 还需要关闭麦克风流（上面只在纯 mic 时处理了）
        if self.audio_source_mode == 'mic_loopback' and hasattr(self, 'audio_stream'):
            try:
                self.audio_stream.stop()
                self.audio_stream.close()
            except Exception:
                pass

    def toggle_recognition(self):
        # 加载中直接忽略点击，避免状态错乱
        if getattr(self, 'is_loading', False):
            return
        if not self.running:
            self.start_recognition()
        else:
            self.stop_recognition()

    def toggle_recording(self):
        if not self.enable_raw_stereo:
            return
        if not self.raw_stereo_recorder.is_recording:
            ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            raw_name = f'record_{ts}_raw48k_stereo.wav'
            self.raw_stereo_recorder.start(raw_name)
            self.meeting_text_area.append(f'[原始录音] 开始: {raw_name}')
            self.meeting_record_btn.setText('停止录音')
        else:
            fn_raw = self.raw_stereo_recorder.stop()
            if fn_raw:
                self.meeting_text_area.append(f'[原始录音] 结束: {fn_raw}')
            self.meeting_record_btn.setText('开始录音')

    def _capture_loop(self):
        if not self.running:
            return
        try:
            raw_mic_48k = None
            raw_loop_48k = None
            if self.audio_source_mode == 'mic':
                samples, _ = self.audio_stream.read(self.samples_per_read)
                samples = samples.reshape(-1)
                raw_mic_48k = samples.copy()  # 48000 原始
                # 确保重采样到16000
                if self.sample_rate != 16000:
                    samples = self._resample(samples, self.sample_rate, 16000)
            elif self.audio_source_mode == 'loopback':
                data = self.loopback_stream.read()
                if data is None:
                    return
                # 转为单声道
                samples = data.mean(axis=1)
                raw_loop_48k = samples.copy()
                # 若采样率不是16000，需重采样
                if self.loopback_stream.get_samplerate() != 16000:
                    samples = self._resample(samples, self.loopback_stream.get_samplerate(), 16000)
                else:
                    samples = samples.astype('float32')
            elif self.audio_source_mode == 'mic_loopback':
                # 读取麦克风
                mic_samples, _ = self.audio_stream.read(self.samples_per_read)
                mic_samples = mic_samples.reshape(-1)
                # 读取系统混音
                loop_data = self.loopback_stream.read()
                if loop_data is None:
                    return
                loop_samples = loop_data.mean(axis=1)
                raw_mic_48k = mic_samples.copy()
                raw_loop_48k = loop_samples.copy()
                # 保证长度一致（取最短，避免不同 block 尺寸错位）
                min_len = min(len(mic_samples), len(loop_samples))
                if min_len == 0:
                    return
                mic_samples = mic_samples[:min_len]
                loop_samples = loop_samples[:min_len]
                # 若需要重采样（当前都假设 48k），在最终混合前统一处理
                if self.sample_rate != 16000:
                    mic_samples = self._resample(mic_samples, self.sample_rate, 16000)
                else:
                    mic_samples = mic_samples.astype('float32')
                if self.loopback_stream.get_samplerate() != 16000:
                    loop_samples = self._resample(loop_samples, self.loopback_stream.get_samplerate(), 16000)
                else:
                    loop_samples = loop_samples.astype('float32')
                # 再次对齐长度（重采样后可能差 1-2 帧）
                mix_min = min(len(mic_samples), len(loop_samples))
                mic_samples = mic_samples[:mix_min]
                loop_samples = loop_samples[:mix_min]
                # 简单平均混合，并限制幅度
                mixed = (mic_samples + loop_samples) * 0.5
                # 归一 (防止叠加后溢出) —— 已乘0.5 一般不溢出，再 clip 一下
                samples = np.clip(mixed, -1.0, 1.0).astype('float32')
            else:
                return

            # 写入原始与推送给工作线程
            if self.enable_raw_stereo and self.raw_stereo_recorder.is_recording:
                self.raw_stereo_recorder.write(raw_mic_48k, raw_loop_48k)
            if self.worker:
                self.worker.push_audio(samples)
        except Exception as e:
            self.meeting_text_area.append(f'[错误] {e}')

    def _on_worker_partial(self, txt: str):
        if self.meeting_subtitle_btn.isChecked():
            self.subtitle_overlay.set_text(txt)
        self.last_result = txt

    def _on_worker_final(self, txt: str):
        if not txt:
            return
        now = datetime.datetime.now().strftime('%H:%M:%S')
        self.meeting_text_area.append(f'[{now}] {txt}')
        self.has_final_result = True
        self.meeting_export_button.setEnabled(True)
        if self.meeting_subtitle_btn.isChecked():
            self.subtitle_overlay.set_text('')
        self.last_result = ''

    def _on_worker_error(self, msg: str):
        self.meeting_text_area.append(f'[识别线程错误] {msg}')

    def _resample(self, x, src_sr, dst_sr):
        # 简单线性重采样
        if src_sr == dst_sr:
            return x
        n = int(len(x) * dst_sr / src_sr)
        if n < 2:
            return np.zeros(0, dtype=np.float32)
        xp = np.linspace(0, 1, len(x), endpoint=False)
        xq = np.linspace(0, 1, n, endpoint=False)
        return np.interp(xq, xp, x).astype(np.float32)

    def _update_elapsed_time(self):
        if not self.recognition_start_time:
            self.elapsed_label.setText('已运行: 00:00')
            return
        elapsed = int(time.time() - self.recognition_start_time)
        h = elapsed // 3600
        m = (elapsed % 3600) // 60
        s = elapsed % 60
        if h > 0:
            self.elapsed_label.setText(f'已运行: {h:02d}:{m:02d}:{s:02d}')
        else:
            self.elapsed_label.setText(f'已运行: {m:02d}:{s:02d}')

    def export_text(self):
        text_content = self.meeting_text_area.toPlainText().strip()
        if not text_content:
            QtWidgets.QMessageBox.information(self, '提示', '没有可导出的内容。')
            return
        default_name = f"speech_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            '保存识别文本',
            default_name,
            'Text Files (*.txt);;All Files (*)'
        )
        if not path:
            return
        try:
            with open(path, 'w', encoding='utf-8') as f:
                f.write(text_content)
            QtWidgets.QMessageBox.information(self, '成功', f'已保存到:\n{path}')
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, '错误', f'保存失败:\n{e}')

    # 旧的按钮式页面切换逻辑已移除，标签页由 QTabWidget 自行处理

    # ---------------- 文件识别页逻辑 ----------------
    def _select_audio_file(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            '选择音频文件',
            '',
            'Audio Files (*.wav *.mp3 *.flac *.m4a *.ogg);;All Files (*)'
        )
        if not path:
            return
        self.current_file_path = path
        if self.file_label_name:
            display = path if len(path) < 60 else '...' + path[-57:]
            self.file_label_name.setText(display)
        if self.file_start_btn:
            self.file_start_btn.setEnabled(True)
        # 清空旧结果
        self.file_segments.clear()
        if self.file_result_text:
            self.file_result_text.clear()
        if self.file_progress:
            self.file_progress.setValue(0)
        if self.file_export_txt_btn:
            self.file_export_txt_btn.setEnabled(False)
        if self.file_export_srt_btn:
            self.file_export_srt_btn.setEnabled(False)

    def _ensure_recognizer_for_file(self):
        # 复用会议的 recognizer，如果已经存在；否则创建一个新的
        if self.recognizer is None:
            try:
                args = get_args()
                self.recognizer = create_recognizer(args)
            except Exception as e:
                QtWidgets.QMessageBox.critical(self, '错误', f'模型加载失败: {e}')
                return False
        return True

    def _start_file_recognition(self):
        if not self.current_file_path:
            QtWidgets.QMessageBox.information(self, '提示', '请先选择文件。')
            return
        if not self._ensure_recognizer_for_file():
            return
        # 防止与实时会议同时运行（简单策略）
        if self.running:
            QtWidgets.QMessageBox.warning(self, '提示', '请先停止实时会议识别，再进行文件识别。')
            return
        # 清空旧数据
        self.file_segments.clear()
        if self.file_result_text:
            self.file_result_text.clear()
        if self.file_progress:
            self.file_progress.setValue(0)
        # 启动文件工作线程
        self.file_worker = FileRecognitionWorker(self.recognizer, self.current_file_path, target_sample_rate=16000, chunk_seconds=5.0)
        self.file_worker.progressChanged.connect(self._on_file_progress)
        self.file_worker.segmentReady.connect(self._on_file_segment)
        self.file_worker.finished.connect(self._on_file_finished)
        self.file_worker.errorSignal.connect(self._on_file_error)
        self.file_worker.start()
        # 更新按钮状态
        if self.file_start_btn:
            self.file_start_btn.setEnabled(False)
        if self.file_stop_btn:
            self.file_stop_btn.setEnabled(True)
        if self.file_select_btn:
            self.file_select_btn.setEnabled(False)

    def _stop_file_recognition(self):
        if self.file_worker:
            self.file_worker.stop()
            self.file_worker = None
        self._restore_file_buttons_after_finish()

    def _on_file_progress(self, value: int):
        if self.file_progress:
            self.file_progress.setValue(value)

    def _on_file_segment(self, text: str, start: float, end: float):
        self.file_segments.append((text, start, end))
        if self.file_result_text:
            ts_start = self._format_timestamp(start)
            ts_end = self._format_timestamp(end)
            self.file_result_text.append(f'[{ts_start} - {ts_end}] {text}')

    def _on_file_finished(self):
        self._restore_file_buttons_after_finish()
        if self.file_export_txt_btn:
            self.file_export_txt_btn.setEnabled(True)
        if self.file_export_srt_btn:
            self.file_export_srt_btn.setEnabled(True)

    def _on_file_error(self, msg: str):
        QtWidgets.QMessageBox.critical(self, '文件识别错误', msg)
        self._restore_file_buttons_after_finish()

    def _restore_file_buttons_after_finish(self):
        if self.file_start_btn:
            self.file_start_btn.setEnabled(bool(self.current_file_path))
        if self.file_stop_btn:
            self.file_stop_btn.setEnabled(False)
        if self.file_select_btn:
            self.file_select_btn.setEnabled(True)
        if self.file_progress and self.file_progress.value() < 100:
            # 如果是用户主动停止，则保持当前进度
            pass

    def _export_file_result(self, mode: str):
        if not self.file_segments:
            QtWidgets.QMessageBox.information(self, '提示', '没有可导出的内容。')
            return
        default_name = f"file_result_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.{mode}"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            '保存结果',
            default_name,
            ('Text Files (*.txt)' if mode == 'txt' else 'Subtitle Files (*.srt)') + ';;All Files (*)'
        )
        if not path:
            return
        try:
            if mode == 'txt':
                with open(path, 'w', encoding='utf-8') as f:
                    for seg in self.file_segments:
                        f.write(seg[0] + '\n')
            else:  # srt
                with open(path, 'w', encoding='utf-8') as f:
                    for idx, (text, start, end) in enumerate(self.file_segments, 1):
                        f.write(f"{idx}\n")
                        f.write(self._format_srt_timestamp(start) + ' --> ' + self._format_srt_timestamp(end) + '\n')
                        f.write(text + '\n\n')
            QtWidgets.QMessageBox.information(self, '成功', f'已保存到:\n{path}')
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, '错误', f'保存失败: {e}')

    def _format_timestamp(self, seconds: float):
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = int(seconds % 60)
        if h > 0:
            return f"{h:02d}:{m:02d}:{s:02d}"
        return f"{m:02d}:{s:02d}"

    def _format_srt_timestamp(self, seconds: float):
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = int(seconds % 60)
        ms = int((seconds - int(seconds)) * 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
