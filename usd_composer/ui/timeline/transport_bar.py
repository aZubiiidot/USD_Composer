"""
Timeline and Transport Bar for animated USD playback in USD Composer.
"""

from PySide6.QtWidgets import (
    QWidget,
    QHBoxLayout,
    QPushButton,
    QDoubleSpinBox,
    QSpinBox,
    QComboBox,
    QLabel,
)
import time
from PySide6.QtCore import Qt, QSize, QTimer, Signal
from usd_composer.ui.icon_manager import IconManager
from usd_composer.ui.timeline.ruler import TimelineRulerWidget


class TransportBar(QWidget):
    frame_changed = Signal(float)
    playback_state_changed = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.current_frame: float = 1.0
        self.start_frame: float = 1.0
        self.end_frame: float = 240.0
        self.fps: float = 24.0
        self.is_playing: bool = False

        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self._on_playback_step)
        self._last_tick_time: float = 0.0

        self.setFixedHeight(42)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 2, 6, 2)
        layout.setSpacing(6)

        # Transport buttons (dedicated HiDPI SVG icons distinguishing Play vs Next Frame)
        self.btn_to_start = QPushButton("", self)
        self.btn_to_start.setObjectName("TimelineToStartBtn")
        self.btn_to_start.setIcon(IconManager.get_icon("timeline/tl_start.svg", 16))
        self.btn_to_start.setIconSize(QSize(16, 16))
        self.btn_to_start.setToolTip("Go to Start Frame")
        self.btn_to_start.setFixedWidth(28)
        self.btn_to_start.setFocusPolicy(Qt.NoFocus)
        self.btn_to_start.clicked.connect(self.go_to_start)
        layout.addWidget(self.btn_to_start)

        self.btn_prev = QPushButton("", self)
        self.btn_prev.setObjectName("TimelinePrevFrameBtn")
        self.btn_prev.setIcon(IconManager.get_icon("timeline/tl_prev_frame.svg", 16))
        self.btn_prev.setIconSize(QSize(16, 16))
        self.btn_prev.setToolTip("Step Backward 1 Frame")
        self.btn_prev.setFixedWidth(28)
        self.btn_prev.setFocusPolicy(Qt.NoFocus)
        self.btn_prev.clicked.connect(self.step_backward)
        layout.addWidget(self.btn_prev)

        self.btn_play = QPushButton("", self)
        self.btn_play.setObjectName("TimelinePlayBtn")
        self.btn_play.setIcon(IconManager.get_icon("timeline/tl_play.svg", 16))
        self.btn_play.setIconSize(QSize(16, 16))
        self.btn_play.setToolTip("Play / Pause Animation")
        self.btn_play.setFixedWidth(32)
        self.btn_play.setFocusPolicy(Qt.NoFocus)
        self.btn_play.setCheckable(True)
        self.btn_play.clicked.connect(self.toggle_play)
        layout.addWidget(self.btn_play)

        self.btn_next = QPushButton("", self)
        self.btn_next.setObjectName("TimelineNextFrameBtn")
        self.btn_next.setIcon(IconManager.get_icon("timeline/tl_next_frame.svg", 16))
        self.btn_next.setIconSize(QSize(16, 16))
        self.btn_next.setToolTip("Step Forward 1 Frame")
        self.btn_next.setFixedWidth(28)
        self.btn_next.setFocusPolicy(Qt.NoFocus)
        self.btn_next.clicked.connect(self.step_forward)
        layout.addWidget(self.btn_next)

        self.btn_to_end = QPushButton("", self)
        self.btn_to_end.setObjectName("TimelineToEndBtn")
        self.btn_to_end.setIcon(IconManager.get_icon("timeline/tl_end.svg", 16))
        self.btn_to_end.setIconSize(QSize(16, 16))
        self.btn_to_end.setToolTip("Go to End Frame")
        self.btn_to_end.setFixedWidth(28)
        self.btn_to_end.setFocusPolicy(Qt.NoFocus)
        self.btn_to_end.clicked.connect(self.go_to_end)
        layout.addWidget(self.btn_to_end)

        # Start frame
        layout.addWidget(QLabel("Start:"))
        self.start_spin = QSpinBox(self)
        self.start_spin.setRange(-100000, 100000)
        self.start_spin.setValue(int(self.start_frame))
        self.start_spin.valueChanged.connect(self._on_range_changed)
        layout.addWidget(self.start_spin)

        # Houdini-style Timeline Ruler Scrubber
        self.ruler = TimelineRulerWidget(
            start_frame=self.start_frame,
            end_frame=self.end_frame,
            current_frame=self.current_frame,
            parent=self,
        )
        self.ruler.frame_changed.connect(self._on_slider_changed)
        self.slider = self.ruler
        layout.addWidget(self.ruler, 1)

        # End frame
        layout.addWidget(QLabel("End:"))
        self.end_spin = QSpinBox(self)
        self.end_spin.setRange(-100000, 100000)
        self.end_spin.setValue(int(self.end_frame))
        self.end_spin.valueChanged.connect(self._on_range_changed)
        layout.addWidget(self.end_spin)

        # Current frame numeric
        layout.addWidget(QLabel("Frame:"))
        self.frame_spin = QDoubleSpinBox(self)
        self.frame_spin.setRange(-100000.0, 100000.0)
        self.frame_spin.setDecimals(1)
        self.frame_spin.setValue(self.current_frame)
        self.frame_spin.valueChanged.connect(self.set_frame)
        layout.addWidget(self.frame_spin)

        # FPS
        layout.addWidget(QLabel("FPS:"))
        self.fps_combo = QComboBox(self)
        self.fps_combo.addItems(["24", "25", "30", "60"])
        self.fps_combo.currentTextChanged.connect(self._on_fps_changed)
        layout.addWidget(self.fps_combo)

    def set_frame(self, frame: float):
        if self.current_frame != frame:
            self.current_frame = frame
            self.ruler.blockSignals(True)
            self.ruler.set_frame(float(frame))
            self.ruler.blockSignals(False)

            self.frame_spin.blockSignals(True)
            self.frame_spin.setValue(frame)
            self.frame_spin.blockSignals(False)

            self.frame_changed.emit(self.current_frame)

    def _on_slider_changed(self, val: float):
        self.set_frame(float(val))

    def _on_range_changed(self):
        self.start_frame = float(self.start_spin.value())
        self.end_frame = float(self.end_spin.value())
        self.ruler.set_range(self.start_frame, self.end_frame)

    def _on_fps_changed(self, fps_str: str):
        self.fps = float(fps_str)
        if self.is_playing:
            self.timer.setInterval(int(1000.0 / self.fps))

    def toggle_play(self):
        self.is_playing = not self.is_playing
        self.btn_play.setChecked(self.is_playing)
        if self.is_playing:
            self.btn_play.setIcon(IconManager.get_icon("timeline/tl_pause.svg", 16))
            self.btn_play.setToolTip("Pause Animation")
            self._last_tick_time = time.perf_counter()
            self.timer.start(max(1, int(1000.0 / self.fps)))
        else:
            self.btn_play.setIcon(IconManager.get_icon("timeline/tl_play.svg", 16))
            self.btn_play.setToolTip("Play Animation")
            self.timer.stop()
        self.playback_state_changed.emit(self.is_playing)

    def _on_playback_step(self):
        self._last_tick_time = time.perf_counter()
        next_f = self.current_frame + 1.0
        if next_f > self.end_frame:
            next_f = self.start_frame
        self.set_frame(next_f)

    def step_forward(self):
        self.set_frame(min(self.current_frame + 1.0, self.end_frame))

    def step_backward(self):
        self.set_frame(max(self.current_frame - 1.0, self.start_frame))

    def go_to_start(self):
        self.set_frame(self.start_frame)

    def go_to_end(self):
        self.set_frame(self.end_frame)
