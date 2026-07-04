# -*- coding: utf-8 -*-
# 预制梁吊装位置识别系统

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    # For type checkers only; suppress unresolved-import warnings if ultralytics is not installed.
    from ultralytics import YOLO  # type: ignore

import importlib
import os

# 基于脚本所在目录构建路径，避免受当前工作目录影响
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def app_path(*parts):
    return os.path.join(BASE_DIR, *parts)


try:
    _ultralytics = importlib.import_module("ultralytics")
    YOLO = getattr(_ultralytics, "YOLO", None)
except Exception:
    YOLO = None


#------------------------------ YOLO检测器 ------------------------------
class YoloDetector:
    def __init__(self, model_path='best.pt', device='cpu', conf_thres=0.7):
        self.model_path = model_path
        self.device = device
        self.conf_thres = float(conf_thres)
        self._model = None
        self.last_boxes = []
        self.last_best = None

    def _ensure_model(self):
        if self._model is not None:
            return
        if YOLO is None:
            raise ImportError("ultralytics 未安装：请先在虚拟环境中 `pip install ultralytics`")
        self._model = YOLO(self.model_path)

    def detect(self, img_cv):
        self._ensure_model()
        results = self._model.predict(source=img_cv, device=self.device, verbose=False)
        boxes = []
        for r in results:
            if getattr(r, 'boxes', None) is None:
                continue
            xyxy = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            clss = r.boxes.cls.cpu().numpy()
            for (x1, y1, x2, y2), conf, cls in zip(xyxy, confs, clss):
                if float(conf) >= self.conf_thres:
                    boxes.append([int(x1), int(y1), int(x2), int(y2), float(conf), int(cls)])
            self.last_boxes = boxes
            self.last_best = max(boxes, key=lambda b: float(b[4])) if boxes else None
        return boxes


#------------------------------------------------------------------


# 全局检测器：首次使用时才会真正加载模型文件
yolo_detector = YoloDetector(model_path=app_path('best.pt'), device='cpu', conf_thres=0.7)
# 当前使用的检测方法：'yolo' / 'opencv' / 'none'
detection_method = 'none'

# 四个视场各自的检测脚本（修改某个视场只需改对应文件）
import detect_top
import detect_front
import detect_left
import detect_right
import bar_gap_detector

detect_top.init(yolo_detector)
detect_front.init(yolo_detector)
detect_left.init(yolo_detector)
detect_right.init(yolo_detector)

# 角色 -> 检测模块的映射
_role_detect_modules = {
    "top": detect_top,
    "front": detect_front,
    "left": detect_left,
    "right": detect_right,
}

import sys
import time
import math
import json

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QFileDialog, QMessageBox, QStyle, QPushButton, QShortcut,
    QSpinBox, QLineEdit, QHBoxLayout, QWidget, QDoubleSpinBox, QLabel
)
from PyQt5.QtCore import QTimer, Qt, QEvent, QSize
from PyQt5.QtGui import QImage, QPixmap, QFont, QColor, QIcon, QPainter
from PyQt5.QtGui import QKeySequence

import cv2
import numpy as np

from ui_modern_qt import Ui_MainWindow
import sys

# 自动设置Qt插件路径
try:
    import PyQt5
    pyqt5_dir = os.path.dirname(PyQt5.__file__)
    qt_plugin_path = os.path.join(pyqt5_dir, 'Qt5', 'plugins')
    platforms_path = os.path.join(qt_plugin_path, 'platforms')
    
    os.environ['QT_QPA_PLATFORM_PLUGIN_PATH'] = platforms_path
    
    # 将Qt的bin目录添加到PATH（Windows）
    if sys.platform == 'win32':
        qt_bin_dir = os.path.join(pyqt5_dir, 'Qt5', 'bin')
        os.environ['PATH'] = qt_bin_dir + os.pathsep + os.environ['PATH']
except ImportError:
    print("警告: PyQt5未安装或路径问题")

# 然后导入PyQt5模块
from PyQt5 import QtWidgets
# ... 你的其他代码


#------------------------------ 基础配置 ------------------------------
class Config:
    """保存一些路径配置"""
    snapshot_path = app_path("snapshots")
    recordings_path = app_path("recordings")
    camera_roles_path = app_path("camera_roles.json")

    # 4CH 采集盒默认作为一个合成输入设备接入；四个角色默认共用 cam_1，
    # 再按四分屏中的 1/2/3/4 号窗口切分为上/前/左/右视角。
    default_camera_roles = {
        "top": 1,
        "front": 1,
        "left": 1,
        "right": 1,
    }

    os.makedirs(snapshot_path, exist_ok=True)
    os.makedirs(recordings_path, exist_ok=True)


#------------------------------------------------------------------


#------------------------------ 通用工具 ------------------------------
class Tools:
    """读图片的小工具，兼容中文路径"""
    def img_cvread(self, file_path):
        try:
            cv_img = cv2.imdecode(np.fromfile(file_path, dtype=np.uint8), -1)
            if cv_img is not None and len(cv_img.shape) > 2 and cv_img.shape[2] == 4:
                cv_img = cv2.cvtColor(cv_img, cv2.COLOR_BGRA2BGR)
            return cv_img
        except Exception as e:
            print(f"读取图像失败 {file_path}: {e}")
            return None


#------------------------------------------------------------------


tools = Tools()


#------------------------------ 相机角色配置 ------------------------------
def load_camera_role_config(available_camera_ids=None):
    """加载/创建四相机角色配置。返回 {'top': id, 'front': id, 'left': id, 'right': id}。"""
    role_keys = ["top", "front", "left", "right"]
    cfg = dict(Config.default_camera_roles)
    cfg_path = Config.camera_roles_path

    if os.path.exists(cfg_path):
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                user_cfg = json.load(f)
            if isinstance(user_cfg, dict):
                for key in role_keys:
                    if key in user_cfg:
                        value = user_cfg[key]
                        if value is None or str(value).strip() == "":
                            cfg[key] = None
                        else:
                            cfg[key] = int(value)
        except Exception as e:
            print(f"读取相机角色配置失败，将使用默认配置: {e}")

    # 若传入了可用摄像头列表，仅将不可用的映射置空（允许多个角色共用同一摄像头用于测试）
    if available_camera_ids is not None:
        available = [int(i) for i in available_camera_ids]

        # 仅验证摄像头 ID 是否可用，不检查冲突（允许测试用同一摄像头）
        for key in role_keys:
            cam_id = cfg.get(key)
            if cam_id is not None and cam_id not in available:
                cfg[key] = None

    # 将配置写回文件，便于用户直接编辑
    try:
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"写入相机角色配置失败: {e}")

    return cfg


#------------------------------------------------------------------


#------------------------------ 主窗口与业务流程 ------------------------------
class MainWindow(QMainWindow):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)
        # YOLO 检测开关状态
        self.yolo_enabled = self.ui.yoloEnableCheckbox.isChecked()
        self.ui.yoloEnableCheckbox.stateChanged.connect(self.on_yolo_checkbox_changed)

        # 状态属性
        self.source = None          # 当前视频源 id (cam_0 / file_xxx)
        self.cap = None             # OpenCV VideoCapture
        self.is_recording = False
        self.video_writer = None
        self.current_frame_for_snapshot = None
        self.original_image_frame = None
        self.snapshot_paths = []
        self.snapshot_display_index = 0

        self.video_timer = QTimer(self)
        self.video_timer.timeout.connect(self.process_camera_video_frame)

        self.current_theme = "dark"
        self.is_video_fullscreen = False
        self.DEFAULT_STATUS_TEXT = "准备就绪"
        self.camera_roles = dict(Config.default_camera_roles)
        self.available_camera_ids = []
        self.multi_caps = {}
        self.multi_cap = None
        self.multi_last_frames = {}
        self.multi_roles_order = ["top", "front", "left", "right"]
        self.multi_main_role = "top"
        self.current_role_key = "top"
        self.multi_panel_rects = {}
        self.multi_panel_content_rects = {}
        self.multi_composite_size = None
        self.multi_annotated_main_frame = None
        self.multi_half_rect_overlay_frame = None
        self.multi_half_rect_overlay_meta = None
        self.multi_preview_rect = None
        self.multi_preview_content_rect = None
        self.multi_merge_last_bbox = None
        self.multi_merge_miss_frames = 0
        # 同一 cam_id 分配给多个角色时：False=共享完整画面，True=按四分屏切分
        self.same_id_split_view = False

        self.load_logo_and_icon()
        self.init_fullscreen_exit_button()
        self.connect_signals()
        self.load_stylesheet("dark_style.qss")
        self.init_sources()
        # 红框移动最大步长（像素/帧），可通过快捷键调整（支持小数）
        self.max_step = 0.5
        # 快捷键：']' 加速，'[' 减速
        self.speed_increase_shortcut = QShortcut(QKeySequence(']'), self)
        self.speed_increase_shortcut.activated.connect(lambda: self.change_speed(1))
        self.speed_decrease_shortcut = QShortcut(QKeySequence('['), self)
        self.speed_decrease_shortcut.activated.connect(lambda: self.change_speed(-1))

        self.update_status("欢迎使用预制梁吊装位置识别系统！", 5000)

        # 手动/输入设置目标的相关控件和状态
        self.target_center = None  # None 表示使用默认（画面中心）
        self.target_shape = None    # None 或者 Nx2 数组，表示检测到的多边形（目标形状）
        self.target_shape_base = None  # 相对于形状中心的基形（用于平移到屏幕中心或手动位置）
        self.box_half_w = 30
        self.box_half_h = 30
        self.manual_target = False

        # 几何中心（黄点）平移量：单位为像素，默认 0 表示不平移
        self.geom_center_offset_dx = 0
        self.geom_center_offset_dy = 0
        # 初始化：默认在中心显示一个矩形（半宽/半高均为 30），并锁定该形状不被检测覆盖
        try:
            self.target_shape_base = np.array([
                [-self.box_half_w, -self.box_half_h],
                [ self.box_half_w, -self.box_half_h],
                [ self.box_half_w,  self.box_half_h],
                [-self.box_half_w,  self.box_half_h],
            ], dtype=np.float32)
        except Exception:
            self.target_shape_base = None
        self.shape_locked = True

        # 在侧边 "位置" 区域添加输入控件（X, Y, 框宽/框高）和按钮
        try:
            # 新增：几何中心（黄点）在 x/y 方向的平移量输入
            # 说明：该偏移会应用于检测到的矩形几何中心（黄点）以及当前中心坐标计算。
            self.geom_offset_x_spin = QSpinBox(self.ui.positionGroupBox)
            self.geom_offset_x_spin.setRange(-9999, 9999)
            self.geom_offset_x_spin.setSingleStep(1)
            self.geom_offset_x_spin.setValue(0)
            self.geom_offset_x_spin.setSuffix(" px")

            self.geom_offset_y_spin = QSpinBox(self.ui.positionGroupBox)
            self.geom_offset_y_spin.setRange(-9999, 9999)
            self.geom_offset_y_spin.setSingleStep(1)
            self.geom_offset_y_spin.setValue(0)
            self.geom_offset_y_spin.setSuffix(" px")

            try:
                offset_font = QFont()
                offset_font.setPointSize(30)
                self.geom_offset_x_spin.setFont(offset_font)
                self.geom_offset_y_spin.setFont(offset_font)
            except Exception:
                pass

            self.ui.positionLayout.addRow("几何中心平移 X:", self.geom_offset_x_spin)
            self.ui.positionLayout.addRow("几何中心平移 Y:", self.geom_offset_y_spin)

            def _sync_geom_center_offset():
                try:
                    self.geom_center_offset_dx = int(self.geom_offset_x_spin.value())
                    self.geom_center_offset_dy = int(self.geom_offset_y_spin.value())
                except Exception:
                    self.geom_center_offset_dx = 0
                    self.geom_center_offset_dy = 0

            self.geom_offset_x_spin.valueChanged.connect(lambda _v: _sync_geom_center_offset())
            self.geom_offset_y_spin.valueChanged.connect(lambda _v: _sync_geom_center_offset())
            _sync_geom_center_offset()

            # 已移除手动输入的四个控件（目标 X/Y，框宽/框高），保留设置/清除按钮用于兼容旧流程
            btn_widget = QWidget(self.ui.positionGroupBox)
            btn_layout = QHBoxLayout(btn_widget)
            btn_layout.setContentsMargins(0, 0, 0, 0)
            self.setTargetBtn = QPushButton("设置目标", btn_widget)
            self.clearTargetBtn = QPushButton("清除目标", btn_widget)
            self.rememberTargetBtn = QPushButton("记忆当前目标", btn_widget)
            btn_layout.addWidget(self.setTargetBtn)
            btn_layout.addWidget(self.clearTargetBtn)
            btn_layout.addWidget(self.rememberTargetBtn)
            # YOLO 推理与保存按钮
            self.yoloDetectBtn = QPushButton("YOLO 检测", btn_widget)
            self.yoloDetectBtn.setToolTip("对当前帧运行 YOLO 检测并在画面上显示检测框")
            self.saveDetectBtn = QPushButton("保存检测结果", btn_widget)
            self.saveDetectBtn.setToolTip("将当前检测可视化结果保存到 detected_results 文件夹")
            btn_layout.addWidget(self.yoloDetectBtn)
            btn_layout.addWidget(self.saveDetectBtn)

            # 将按钮加入布局（不再有单独的数值输入行）
            self.ui.positionLayout.addRow(btn_widget)
            # 绑定按钮事件（实现位于类中）
            try:
                self.yoloDetectBtn.clicked.connect(lambda: self.run_yolo_detection_now())
                self.saveDetectBtn.clicked.connect(lambda: self.save_yolo_detection())
            except Exception:
                pass

            self.setTargetBtn.clicked.connect(self.set_target_from_inputs)
            self.clearTargetBtn.clicked.connect(self.clear_manual_target)
            self.rememberTargetBtn.clicked.connect(self.remember_current_target_template)
            # 框选目标范围按钮
            self.selectAreaBtn = QPushButton("框选目标范围", self.ui.positionGroupBox)
            self.ui.positionLayout.addRow(self.selectAreaBtn)
            self.selectAreaBtn.setCheckable(True)
            self.selectAreaBtn.clicked.connect(self.toggle_select_mode)
            # 在 "框选目标范围" 与 "开始标定" 间插入一点垂直间隔，避免界面过于拥挤
            spacer_widget_small = QWidget(self.ui.positionGroupBox)
            spacer_widget_small.setFixedHeight(8)
            self.ui.positionLayout.addRow(spacer_widget_small)
            # 标定按钮和控件
            self.calibBtn = QPushButton("开始标定", self.ui.positionGroupBox)
            self.calibBtn.setCheckable(True)
            self.ui.positionLayout.addRow(self.calibBtn)
            self.calibBtn.clicked.connect(self.toggle_calibration_mode)

            # 显示标定结果：像素数量（只读）与实际距离(mm) 输入
            self.calib_pixel_display = QLineEdit(self.ui.positionGroupBox)
            self.calib_pixel_display.setReadOnly(True)
            self.calib_pixel_display.setPlaceholderText("像素数量 (px)")

            self.calib_mm_input = QDoubleSpinBox(self.ui.positionGroupBox)
            self.calib_mm_input.setRange(0.0, 1000000.0)
            self.calib_mm_input.setDecimals(3)
            self.calib_mm_input.setSuffix(" cm")
            self.calib_mm_input.setValue(0.0)

            # 完成/取消按钮
            calib_btn_widget = QWidget(self.ui.positionGroupBox)
            calib_btn_layout = QHBoxLayout(calib_btn_widget)
            calib_btn_layout.setContentsMargins(0, 0, 0, 0)
            self.calibDoneBtn = QPushButton("完成标定", calib_btn_widget)
            self.calibCancelBtn = QPushButton("取消标定", calib_btn_widget)
            calib_btn_layout.addWidget(self.calibDoneBtn)
            calib_btn_layout.addWidget(self.calibCancelBtn)

            self.ui.positionLayout.addRow("像素间隔:", self.calib_pixel_display)
            self.ui.positionLayout.addRow("实际距离 (cm):", self.calib_mm_input)
            self.ui.positionLayout.addRow(calib_btn_widget)

            self.calibDoneBtn.clicked.connect(self.finish_calibration)
            self.calibCancelBtn.clicked.connect(self.cancel_calibration)
            # 距离测定控件（标定后可用）
            self.measureDistBtn = QPushButton("距离测定", self.ui.positionGroupBox)
            self.measureDistBtn.setCheckable(True)
            self.measureDistBtn.clicked.connect(self.toggle_measure_mode)

            self.measure_result_display = QLineEdit(self.ui.positionGroupBox)
            self.measure_result_display.setReadOnly(True)
            self.measure_result_display.setPlaceholderText("测量结果 (m)")

            # 将按钮和结果显示加入布局（放在标定按钮下方）
            self.ui.positionLayout.addRow(self.measureDistBtn)
            self.ui.positionLayout.addRow("测量结果:", self.measure_result_display)
            # 显示当前使用的检测方法（YOLO / OpenCV / none）
            try:
                from PyQt5.QtWidgets import QLabel
                self.processingMethodLabel = QLabel("none", self.ui.positionGroupBox)
                self.processingMethodLabel.setMinimumWidth(120)
                self.ui.positionLayout.addRow("当前处理方法:", self.processingMethodLabel)
                self.templateSimilarityLabel = QLabel("--", self.ui.positionGroupBox)
                self.templateSimilarityLabel.setMinimumWidth(120)
                self.ui.positionLayout.addRow("模板相似度:", self.templateSimilarityLabel)
                self.topGapLabel = QLabel("--", self.ui.positionGroupBox)
                self.topGapLabel.setMinimumWidth(160)
                self.ui.positionLayout.addRow("TOP 间距:", self.topGapLabel)
                self.frontGapLabel = QLabel("--", self.ui.positionGroupBox)
                self.frontGapLabel.setMinimumWidth(160)
                self.ui.positionLayout.addRow("FRONT 间距:", self.frontGapLabel)
                self.tiltCompareLabel = QLabel("等待 TOP / FRONT 视角", self.ui.positionGroupBox)
                self.tiltCompareLabel.setWordWrap(True)
                self.tiltCompareLabel.setMinimumWidth(220)
                self.ui.positionLayout.addRow("倾斜判断:", self.tiltCompareLabel)
            except Exception:
                self.processingMethodLabel = None
                self.templateSimilarityLabel = None
                self.topGapLabel = None
                self.frontGapLabel = None
                self.tiltCompareLabel = None
        except Exception as e:
            print(f"添加手动目标控件失败: {e}")

        # 为 videoDisplayLabel 安装事件过滤器以处理鼠标点击（设置目标）
        self.ui.videoDisplayLabel.setMouseTracking(True)
        self.ui.videoDisplayLabel.installEventFilter(self)

        # 框选相关状态
        self.select_mode = False
        self.selecting = False
        self.select_start = None  # (x,y) in frame coords
        self.select_current = None
        self.selection_rect = None  # (x0,y0,x1,y1) in frame coords
        self.shape_locked = False
        # 距离测定状态
        self.measuring_distance = False
        self.measure_points = []  # list of (x,y) in frame coords for distance measurement
        # 对齐进度平滑（EMA）参数
        # self.alignment_progress_ema: 存储上一次平滑后的进度值
        # self.progress_smooth_alpha: EMA 系数，范围 0..1，数值越小越平滑（响应越慢）
        self.alignment_progress_ema = None
        self.progress_smooth_alpha = 0.25
        # 初始对齐误差（用于使进度从 0 开始并根据初始误差线性增加）
        # 在用户手动设置目标或框选完成时初始化为当前最大轴误差
        self.initial_alignment_error = None
        # 标定相关状态
        self.calibration_mode = False
        self.calib_points = []  # list of two (x,y) tuples in frame coords
        self.calib_pixel_distance = None
        self.mm_per_pixel = None
        self.calibrated = False
        self.role_gap_measurements = {"top": None, "front": None}
        self.tilt_gap_summary = None
        self._refresh_tilt_gap_display()

    def on_yolo_checkbox_changed(self, state):
        self.yolo_enabled = (state == Qt.Checked)
        if not self.yolo_enabled:
            try:
                yolo_detector.last_best = None
                yolo_detector.last_boxes = []
            except Exception:
                pass

    #------------------------------ 状态栏相关 ------------------------------

    def update_status(self, message, timeout=0):
        self.ui.statusLabel.setText(message)
        if timeout > 0:
            QTimer.singleShot(timeout, lambda: self.clear_status_if_unchanged(message))

    def clear_status_if_unchanged(self, old_message):
        if self.ui.statusLabel.text() == old_message:
            self.ui.statusLabel.setText(self.DEFAULT_STATUS_TEXT)

    #------------------------------------------------------------------


    #------------------------------ 顶部logo相关 ------------------------------

    def make_white_background_transparent(self, pixmap, tolerance=15):
        """
        将 QPixmap 中接近白色的背景变为透明，用于处理校徽白底。
        """
        img = pixmap.toImage()
        img = img.convertToFormat(QImage.Format_ARGB32)

        width = img.width()
        height = img.height()

        for x in range(width):
            for y in range(height):
                pixel_color = QColor(img.pixel(x, y))
                if (
                    pixel_color.red() >= 255 - tolerance
                    and pixel_color.green() >= 255 - tolerance
                    and pixel_color.blue() >= 255 - tolerance
                ):
                    img.setPixelColor(x, y, QColor(0, 0, 0, 0))

        return QPixmap.fromImage(img)

    def load_logo_and_icon(self):
       
        # 隐藏左侧医院 logo
        self.ui.logoLabel.hide()

        # 左侧学校 logo（logo2）
        logo2_path = app_path("resources", "logo2.png")
        if os.path.exists(logo2_path):
            original_pixmap2 = QPixmap(logo2_path)
            transparent_pixmap2 = self.make_white_background_transparent(original_pixmap2)
            self.ui.logoLabel2.setPixmap(transparent_pixmap2)
        else:
            print(f"警告：第二个校徽文件 '{logo2_path}' 未找到。")
            self.ui.logoLabel2.setText(" ")

        # 应用图标（保留）
        icon_path = app_path("resources", "app_icon.png")
        if os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))
        else:
            print(f"提示：自定义图标 '{icon_path}' 未找到，使用系统默认图标。")
            self.setWindowIcon(self.style().standardIcon(QStyle.SP_ComputerIcon))


    #------------------------------------------------------------------


    #------------------------------ 全屏退出按钮 ------------------------------

    def init_fullscreen_exit_button(self):
        self.exit_fullscreen_button = QPushButton("退出全屏 (F11)", self.ui.videoDisplayLabel)
        self.exit_fullscreen_button.setStyleSheet(
            """
            QPushButton {
                background-color: rgba(0, 0, 0, 180);
                color: white;
                border: 1px solid white;
                border-radius: 5px;
                padding: 8px 16px;
                font-size: 14px;
            }
            QPushButton:hover {
                background-color: rgba(30, 30, 30, 220);
            }
            """
        )
        self.exit_fullscreen_button.setCursor(Qt.PointingHandCursor)
        self.exit_fullscreen_button.hide()
        self.exit_fullscreen_button.clicked.connect(self.toggle_full_screen)

    #------------------------------------------------------------------


    #------------------------------ 信号连接 ------------------------------

    def connect_signals(self):
        self.ui.sourceComboBox.activated.connect(self.select_source)
        self.ui.closeStreamBtn.clicked.connect(self.stop_all_streams)

        self.ui.openImageBtn.clicked.connect(self.open_image_file)
        self.ui.openVideoBtn.clicked.connect(self.open_video_file)
        self.ui.playbackBtn.clicked.connect(self.playback_recorded_video)

        self.ui.recordBtn.toggled.connect(self.toggle_recording)
        self.ui.snapshotBtn.clicked.connect(self.take_snapshot)

        self.ui.fullScreenBtn.clicked.connect(self.toggle_full_screen)
        self.ui.prevSnapshotBtn.clicked.connect(self.show_previous_snapshots)
        self.ui.nextSnapshotBtn.clicked.connect(self.show_next_snapshots)

        self.ui.themeBtn.clicked.connect(self.toggle_theme)
        self.ui.exitBtn.clicked.connect(self.close)

    #------------------------------------------------------------------


    #------------------------------ 视频源管理 ------------------------------

    def open_camera_capture_with_fallback(self, cam_id):
        """按后端顺序尝试打开摄像头，提升不同 Windows 机器上的兼容性。"""
        backends = []
        if sys.platform == 'win32':
            backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF]
        backends.append(None)

        for backend in backends:
            try:
                cap = cv2.VideoCapture(int(cam_id), backend) if backend is not None else cv2.VideoCapture(int(cam_id))
                if cap is not None and cap.isOpened():
                    return cap
                if cap is not None:
                    cap.release()
            except Exception:
                try:
                    cap.release()
                except Exception:
                    pass
        return None

    def init_sources(self):
        """扫描电脑上的 USB 摄像头"""
        self.ui.sourceComboBox.clear()
        self.ui.sourceComboBox.addItem("请选择视频源...")

        print("正在扫描普通摄像头...")
        available_ids = []
        for i in range(10):
            cap = self.open_camera_capture_with_fallback(i)
            if cap is not None and cap.isOpened():
                available_ids.append(i)
                cap.release()

        self.available_camera_ids = available_ids
        self.camera_roles = load_camera_role_config(available_ids)

        # 先显示四个业务角色入口（同一套代码，不同相机位）
        role_items = [
            ("top", "上方主视角（4CH 1号口，对齐主控制）"),
            ("front", "前方视角（4CH 2号口，前后净空/防碰撞）"),
            ("left", "左侧视角（4CH 3号口，横向偏移/摆动）"),
            ("right", "右侧视角（4CH 4号口，横向偏移/摆动）"),
        ]
        for role_key, role_text in role_items:
            cam_id = self.camera_roles.get(role_key)
            if cam_id is None:
                self.ui.sourceComboBox.addItem(f"{role_text} - 未分配", f"role_{role_key}")
            else:
                status = "可用" if cam_id in available_ids else "未检测到"
                self.ui.sourceComboBox.addItem(
                    f"{role_text} | cam_{cam_id} ({status})",
                    f"role_{role_key}",
                )

        self.ui.sourceComboBox.addItem("四机位拼接（点击小窗放大）", "multi_roles")

        # 再保留原始摄像头入口，便于临时排障
        for i in available_ids:
            self.ui.sourceComboBox.addItem(f"USB摄像头 {i}", f"cam_{i}")

    def select_source(self, index):
        if index == 0:
            self.stop_all_streams()
            return
        source_id = self.ui.sourceComboBox.itemData(index)
        source_text = self.ui.sourceComboBox.itemText(index)
        if source_id:
            if str(source_id) == "multi_roles":
                self.update_status("正在连接: 四机位拼接（点击小窗切换主画面）...")
            elif str(source_id).startswith("role_"):
                role_key = str(source_id).replace("role_", "", 1)
                role_hint = self.get_role_function_hint(role_key)
                self.update_status(f"正在连接: {source_text}。{role_hint}")
            else:
                self.update_status(f"正在连接: {source_text}...")
            self.start_stream(source_id)

    def start_stream(self, source_id):
        self.stop_all_streams()
        self.source = source_id
        try:
            if source_id == "multi_roles":
                self.start_multi_role_stream()
            elif source_id.startswith("role_"):
                self.start_role_stream(source_id)
            elif source_id.startswith("cam_"):
                self.start_camera_stream(source_id)
            elif source_id.startswith("file_"):
                self.start_video_file_stream(source_id)
            self.update_status("视频源已连接。", 3000)
        except Exception as e:
            QMessageBox.critical(self, "启动失败", f"无法启动视频源: {e}")
            self.update_status(f"启动失败: {e}")
            self.stop_all_streams()

    def start_multi_role_stream(self):
        self.multi_caps = {}
        self.multi_cap = None
        self.multi_last_frames = {}

        if self.is_4ch_composite_mode():
            cam_id = self.get_4ch_capture_id()
            cap = self.open_camera_capture_with_fallback(cam_id)
            if cap is None or not cap.isOpened():
                raise ConnectionError(f"无法打开 4CH 合成输入 cam_{cam_id}")
            self.multi_cap = cap

            # 如果配置为所有角色共用同一摄像头（例如单接口4CH输出），
            # 自动启用按四分屏切分的模式，便于把一张大图裁切为上/前/左/右四视角。
            self.same_id_split_view = True

            # 读取一帧并检测子窗是否确实不同（防止单摄像头被误判为 4CH 合成）
            try:
                ret, test_frame = cap.read()
                if ret and test_frame is not None:
                    parts = self.split_4ch_frame(test_frame)
                    # 如果分割后的四个子窗基本相同（平均绝对差很小），则说明输入并不是四路拼接，关闭 split_view
                    diffs = []
                    keys = [1,2,3,4]
                    imgs = []
                    for k in keys:
                        img = parts.get({1:'top',2:'front',3:'left',4:'right'}[ {1:'top',2:'front',3:'left',4:'right'}.get(k) ]) if False else None
                    # 由于 split_4ch_frame 返回 role_key 映射，我们直接取返回的 dict values
                    imgs = [v for v in parts.values() if v is not None]
                    if len(imgs) >= 2:
                        try:
                            ref = cv2.cvtColor(imgs[0], cv2.COLOR_BGR2GRAY) if len(imgs[0].shape) == 3 else imgs[0]
                            for im in imgs[1:]:
                                im_gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if len(im.shape) == 3 else im
                                # 使用归一化的平均绝对差作为简单相似度度量
                                h0, w0 = ref.shape[:2]
                                h1, w1 = im_gray.shape[:2]
                                # 缩放到相同尺寸以比较
                                try:
                                    imr = cv2.resize(im_gray, (w0, h0), interpolation=cv2.INTER_AREA)
                                except Exception:
                                    imr = im_gray
                                diff = float(np.mean(np.abs(ref.astype(np.float32) - imr.astype(np.float32))))
                                diffs.append(diff)
                        except Exception:
                            diffs = []

                    # 如果平均差非常小（例如 < 5 灰度值），判定为相同 -> 不进行 split
                    if len(diffs) > 0:
                        avg_diff = float(np.mean(diffs))
                        if avg_diff < 5.0:
                            self.same_id_split_view = False
            except Exception:
                pass
            try:
                self.same_id_split_view = self._probe_same_id_split_view(cap)
            except Exception:
                pass

            if self.multi_main_role not in self.multi_roles_order:
                self.multi_main_role = "top"

            self.video_timer.start(33)  # ~30fps
            self.update_status(f"四机位拼接已启动：当前使用同一输入 cam_{cam_id}，按四分屏切分。", 5000)
            return

        for role_key in self.multi_roles_order:
            cam_id = self.camera_roles.get(role_key)
            if cam_id is None:
                continue
            cap = self.open_camera_capture_with_fallback(cam_id)
            if cap is not None and cap.isOpened():
                self.multi_caps[role_key] = cap
            else:
                try:
                    cap.release()
                except Exception:
                    pass

        if self.multi_main_role not in self.multi_roles_order:
            self.multi_main_role = "top"

        self.video_timer.start(33)  # ~30fps
        if self.multi_caps:
            self.update_status("四机位拼接已启动：未配置/离线视角显示 Not found，点击小窗可切换主画面。", 5000)
        else:
            self.update_status("四机位拼接已启动：当前无可用摄像头，所有视角显示 Not found。", 5000)

    def start_role_stream(self, source_id):
        role_key = source_id.replace("role_", "", 1)
        if role_key not in self.camera_roles:
            raise ValueError(f"未知角色: {role_key}")
        self.current_role_key = role_key
        self.multi_main_role = role_key
        cam_id = self.camera_roles.get(role_key)
        if cam_id is None:
            raise ValueError(
                f"角色 '{self.get_role_display_name(role_key)}' 尚未分配摄像头。请编辑 {Config.camera_roles_path}。"
            )
        self.same_id_split_view = False
        if self.is_4ch_composite_mode():
            probe_cap = self.open_camera_capture_with_fallback(int(cam_id))
            if probe_cap is not None and probe_cap.isOpened():
                try:
                    self.same_id_split_view = self._probe_same_id_split_view(probe_cap)
                finally:
                    try:
                        probe_cap.release()
                    except Exception:
                        pass
        self.start_camera_stream(f"cam_{int(cam_id)}")

    def get_role_display_name(self, role_key):
        role_name = {
            "top": "上方",
            "front": "前方",
            "left": "左侧",
            "right": "右侧",
        }
        return role_name.get(role_key, role_key)

    def get_role_port_number(self, role_key):
        port_number = {
            "top": 1,
            "front": 2,
            "left": 3,
            "right": 4,
        }
        return port_number.get(role_key)

    def get_role_port_text(self, role_key):
        port_number = self.get_role_port_number(role_key)
        if port_number is None:
            return "P?"
        return f"P{port_number}"

    def is_4ch_composite_mode(self):
        assigned_ids = [int(cam_id) for cam_id in self.camera_roles.values() if cam_id is not None]
        return bool(assigned_ids) and len(set(assigned_ids)) == 1

    def get_4ch_capture_id(self):
        assigned_ids = [int(cam_id) for cam_id in self.camera_roles.values() if cam_id is not None]
        if assigned_ids:
            return assigned_ids[0]
        return 1

    def _probe_same_id_split_view(self, cap):
        if cap is None or not cap.isOpened():
            return False

        split_view = True
        try:
            ret, test_frame = cap.read()
            if not ret or test_frame is None:
                return False

            parts = self.split_4ch_frame(test_frame)
            imgs = [v for v in parts.values() if v is not None and getattr(v, "size", 0) > 0]
            if len(imgs) < 2:
                return False

            diffs = []
            ref = cv2.cvtColor(imgs[0], cv2.COLOR_BGR2GRAY) if len(imgs[0].shape) == 3 else imgs[0]
            for im in imgs[1:]:
                im_gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if len(im.shape) == 3 else im
                h0, w0 = ref.shape[:2]
                try:
                    imr = cv2.resize(im_gray, (w0, h0), interpolation=cv2.INTER_AREA)
                except Exception:
                    imr = im_gray
                diff = float(np.mean(np.abs(ref.astype(np.float32) - imr.astype(np.float32))))
                diffs.append(diff)

            if len(diffs) > 0 and float(np.mean(diffs)) < 5.0:
                split_view = False
        except Exception:
            split_view = False

        return split_view

    def split_4ch_frame(self, frame):
        if frame is None:
            return {}

        h, w = frame.shape[:2]
        if h <= 1 or w <= 1:
            return {}

        mid_x = w // 2
        mid_y = h // 2
        gap = 2

        port_frames = {
            1: frame[0:max(1, mid_y - gap), 0:max(1, mid_x - gap)],
            2: frame[0:max(1, mid_y - gap), min(w, mid_x + gap):w],
            3: frame[min(h, mid_y + gap):h, 0:max(1, mid_x - gap)],
            4: frame[min(h, mid_y + gap):h, min(w, mid_x + gap):w],
        }

        role_frames = {}
        for role_key in self.multi_roles_order:
            port_number = self.get_role_port_number(role_key)
            sub_frame = port_frames.get(port_number)
            role_frames[role_key] = sub_frame.copy() if sub_frame is not None and sub_frame.size > 0 else None
        return role_frames

    def get_active_processing_role(self):
        if self.source == "multi_roles":
            return self.multi_main_role
        if isinstance(self.source, str) and self.source.startswith("role_"):
            return self.current_role_key
        return "top"

    def get_role_function_hint(self, role_key):
        role_hint = {
            "top": "用途：主对齐与最终偏移引导。",
            "front": "用途：前后净空监测与防碰撞。",
            "left": "用途：左侧横移/摆动辅助判断。",
            "right": "用途：右侧横移/摆动辅助判断。",
        }
        return role_hint.get(role_key, "")

    def _clear_tilt_gap_measurements(self):
        self.role_gap_measurements = {"top": None, "front": None}
        self.tilt_gap_summary = None
        self._refresh_tilt_gap_display()

    def _set_role_gap_measurement(self, role_key, measurement):
        if role_key not in ("top", "front"):
            return
        self.role_gap_measurements[role_key] = bar_gap_detector.clone_measurement(measurement)

    def _format_gap_measurement_text(self, measurement):
        if measurement is None:
            return "--"

        gap_px = float(measurement.get("gap_px", 0.0))
        text = f"{gap_px:.1f} px"
        mm_per_px = getattr(self, "mm_per_pixel", None)
        if mm_per_px is not None:
            try:
                gap_cm = (gap_px * float(mm_per_px)) / 10.0
                text += f" ({gap_cm:.2f} cm)"
            except Exception:
                pass
        return text

    def _build_tilt_gap_summary(self):
        top_measurement = self.role_gap_measurements.get("top")
        front_measurement = self.role_gap_measurements.get("front")

        if top_measurement is None and front_measurement is None:
            return None
        if top_measurement is None or front_measurement is None:
            missing_role = "TOP" if top_measurement is None else "FRONT"
            return {
                "ok": None,
                "text": f"等待 {missing_role} 视角识别条框间距",
            }

        top_gap = float(top_measurement.get("gap_px", 0.0))
        front_gap = float(front_measurement.get("gap_px", 0.0))
        delta_px = abs(top_gap - front_gap)
        avg_gap = max(1.0, (abs(top_gap) + abs(front_gap)) * 0.5)
        tolerance_px = max(6.0, avg_gap * 0.08)
        is_level = delta_px <= tolerance_px

        text = "两路间距基本一致" if is_level else "两路间距差异较大，疑似倾斜"
        text += f" | Δ={delta_px:.1f} px"

        mm_per_px = getattr(self, "mm_per_pixel", None)
        if mm_per_px is not None:
            try:
                delta_cm = (delta_px * float(mm_per_px)) / 10.0
                text += f" ({delta_cm:.2f} cm)"
            except Exception:
                pass

        text += f" | top={top_gap:.1f}px front={front_gap:.1f}px"
        return {
            "ok": is_level,
            "delta_px": delta_px,
            "tolerance_px": tolerance_px,
            "text": text,
        }

    def _refresh_tilt_gap_display(self):
        if getattr(self, "topGapLabel", None) is not None:
            self.topGapLabel.setText(self._format_gap_measurement_text(self.role_gap_measurements.get("top")))
        if getattr(self, "frontGapLabel", None) is not None:
            self.frontGapLabel.setText(self._format_gap_measurement_text(self.role_gap_measurements.get("front")))

        summary = self._build_tilt_gap_summary()
        self.tilt_gap_summary = summary
        if getattr(self, "tiltCompareLabel", None) is None:
            return

        if summary is None:
            self.tiltCompareLabel.setText("等待 TOP / FRONT 视角")
            self.tiltCompareLabel.setStyleSheet("")
            return

        self.tiltCompareLabel.setText(summary.get("text", "--"))
        ok_flag = summary.get("ok")
        if ok_flag is True:
            self.tiltCompareLabel.setStyleSheet("color: #1b5e20;")
        elif ok_flag is False:
            self.tiltCompareLabel.setStyleSheet("color: #b71c1c;")
        else:
            self.tiltCompareLabel.setStyleSheet("color: #555555;")

    def _sync_gap_measurements_from_modules(self, frames=None):
        for role_key in ("top", "front"):
            measurement = None
            frame_available = True if frames is None else frames.get(role_key) is not None
            if frame_available:
                mod = _role_detect_modules.get(role_key)
                if mod is not None and hasattr(mod, "get_gap_measurement"):
                    try:
                        measurement = mod.get_gap_measurement()
                    except Exception:
                        measurement = None
            self._set_role_gap_measurement(role_key, measurement if frame_available else None)
        self._refresh_tilt_gap_display()

    def _points_to_bbox(self, pts, frame_shape):
        if pts is None:
            return None
        try:
            arr = np.array(pts, dtype=np.float32).reshape(-1, 2)
        except Exception:
            return None
        if arr.size == 0:
            return None

        h, w = frame_shape[:2]
        if h <= 0 or w <= 0:
            return None

        x1 = int(math.floor(float(np.min(arr[:, 0]))))
        y1 = int(math.floor(float(np.min(arr[:, 1]))))
        x2 = int(math.ceil(float(np.max(arr[:, 0]))))
        y2 = int(math.ceil(float(np.max(arr[:, 1]))))

        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(1, min(w, x2))
        y2 = max(1, min(h, y2))
        if x2 <= x1 or y2 <= y1:
            return None
        return (x1, y1, x2, y2)

    def _detect_role_bbox_for_merge(self, frame, role_key):
        if frame is None or frame.size == 0:
            return None

        role_key = str(role_key or "").strip().lower()
        mod = _role_detect_modules.get(role_key)
        if mod is None:
            return None

        try:
            outer_pts, inner_pts = mod.detect_squares(frame.copy(), yolo_enabled=self.yolo_enabled)
        except Exception:
            return None

        pts = outer_pts if outer_pts is not None else inner_pts
        return self._points_to_bbox(pts, frame.shape)

    def _detect_role_shape_for_merge(self, frame, role_key):
        if frame is None or frame.size == 0:
            return None, None

        role_key = str(role_key or "").strip().lower()
        mod = _role_detect_modules.get(role_key)
        if mod is None:
            return None, None

        try:
            outer_pts, inner_pts = mod.detect_squares(frame.copy(), yolo_enabled=self.yolo_enabled)
        except Exception:
            return None, None

        pts = outer_pts if outer_pts is not None else inner_pts
        bbox = self._points_to_bbox(pts, frame.shape)
        return bbox, pts

    def _mask_crop_to_polygon(self, crop, pts, crop_rect):
        if crop is None or crop.size == 0 or pts is None or crop_rect is None:
            return crop
        try:
            arr = np.array(pts, dtype=np.float32).reshape(-1, 2)
        except Exception:
            return crop
        if arr.size == 0:
            return crop

        x1, y1, _x2, _y2 = crop_rect
        local = arr.copy()
        local[:, 0] -= float(x1)
        local[:, 1] -= float(y1)
        local[:, 0] = np.clip(local[:, 0], 0, max(0, crop.shape[1] - 1))
        local[:, 1] = np.clip(local[:, 1], 0, max(0, crop.shape[0] - 1))
        poly = np.round(local).astype(np.int32)
        if poly.shape[0] < 3:
            return crop

        mask = np.zeros(crop.shape[:2], dtype=np.uint8)
        try:
            cv2.fillConvexPoly(mask, poly, 255, lineType=cv2.LINE_AA)
        except Exception:
            cv2.fillPoly(mask, [poly], 255, lineType=cv2.LINE_AA)

        masked = cv2.bitwise_and(crop, crop, mask=mask)
        return masked

    def _mean_gray_value(self, roi, default=255.0):
        if roi is None or getattr(roi, "size", 0) == 0:
            return float(default)
        return float(np.mean(roi))

    def _mask_strip_support(self, mask_strip, axis, occupancy_thr=0.16):
        if mask_strip is None or getattr(mask_strip, "size", 0) == 0:
            return 0.0
        binary = (mask_strip > 0).astype(np.uint8)
        if axis == 0:
            line_density = np.mean(binary, axis=0)
        else:
            line_density = np.mean(binary, axis=1)
        if getattr(line_density, "size", 0) == 0:
            return 0.0
        return float(np.mean(line_density >= occupancy_thr))

    def _measure_merge_box_signature(self, gray, mask, x, y, bw, bh):
        edge = max(3, int(round(min(bw, bh) * 0.10)))
        if edge >= min(bw, bh):
            return None

        top_mask = mask[y:y + edge, x:x + bw]
        bottom_mask = mask[y + bh - edge:y + bh, x:x + bw]
        left_mask = mask[y:y + bh, x:x + edge]
        right_mask = mask[y:y + bh, x + bw - edge:x + bw]

        side_scores = {
            "top": self._mask_strip_support(top_mask, axis=0),
            "bottom": self._mask_strip_support(bottom_mask, axis=0),
            "left": self._mask_strip_support(left_mask, axis=1),
            "right": self._mask_strip_support(right_mask, axis=1),
        }
        ranked_scores = sorted(side_scores.values(), reverse=True)
        strong_count = int(sum(score >= 0.30 for score in side_scores.values()))
        strong_three_avg = float(sum(ranked_scores[:3]) / max(1, min(3, len(ranked_scores))))

        center_margin = max(edge + 1, int(round(min(bw, bh) * 0.22)))
        cx0 = x + center_margin
        cy0 = y + center_margin
        cx1 = x + bw - center_margin
        cy1 = y + bh - center_margin
        if cx1 > cx0 and cy1 > cy0:
            center_gray = gray[cy0:cy1, cx0:cx1]
            center_mask = mask[cy0:cy1, cx0:cx1]
            center_dark_ratio = float(np.mean(center_mask > 0))
            center_mean = self._mean_gray_value(center_gray)
        else:
            center_dark_ratio = 0.0
            center_mean = 255.0

        contrast_hits = 0
        contrast_margin = 5.0
        top_gray = gray[y:y + edge, x:x + bw]
        bottom_gray = gray[y + bh - edge:y + bh, x:x + bw]
        left_gray = gray[y:y + bh, x:x + edge]
        right_gray = gray[y:y + bh, x + bw - edge:x + bw]
        if getattr(top_gray, "size", 0) > 0 and y > 0:
            outer = gray[max(0, y - edge):y, x:x + bw]
            if getattr(outer, "size", 0) > 0 and (self._mean_gray_value(outer) - self._mean_gray_value(top_gray)) >= contrast_margin:
                contrast_hits += 1
        if getattr(bottom_gray, "size", 0) > 0 and y + bh < gray.shape[0]:
            outer = gray[y + bh:min(gray.shape[0], y + bh + edge), x:x + bw]
            if getattr(outer, "size", 0) > 0 and (self._mean_gray_value(outer) - self._mean_gray_value(bottom_gray)) >= contrast_margin:
                contrast_hits += 1
        if getattr(left_gray, "size", 0) > 0 and x > 0:
            outer = gray[y:y + bh, max(0, x - edge):x]
            if getattr(outer, "size", 0) > 0 and (self._mean_gray_value(outer) - self._mean_gray_value(left_gray)) >= contrast_margin:
                contrast_hits += 1
        if getattr(right_gray, "size", 0) > 0 and x + bw < gray.shape[1]:
            outer = gray[y:y + bh, x + bw:min(gray.shape[1], x + bw + edge)]
            if getattr(outer, "size", 0) > 0 and (self._mean_gray_value(outer) - self._mean_gray_value(right_gray)) >= contrast_margin:
                contrast_hits += 1

        return {
            "side_scores": side_scores,
            "strong_count": strong_count,
            "strong_three_avg": strong_three_avg,
            "center_dark_ratio": center_dark_ratio,
            "center_mean": center_mean,
            "contrast_hits": contrast_hits,
        }

    def _detect_merge_preview_box_bbox(self, frame, seam_x=None):
        if frame is None or getattr(frame, "size", 0) == 0:
            return None

        h, w = frame.shape[:2]
        if h < 16 or w < 16:
            return None

        frame_area = float(h * w)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        try:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray = clahe.apply(gray)
        except Exception:
            pass
        try:
            gray = cv2.GaussianBlur(gray, (5, 5), 0)
        except Exception:
            pass

        bridge_x = max(7, int(round(w * 0.03)))
        bridge_y = max(7, int(round(h * 0.03)))
        close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (bridge_x, 3))
        vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, bridge_y))

        best_bbox = None
        best_score = -1.0

        for thr in (40, 55, 70, 85, 100, 120, 140):
            mask = cv2.inRange(gray, 0, thr)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel, iterations=2)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, horiz_kernel, iterations=1)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, vert_kernel, iterations=1)
            mask = cv2.dilate(mask, close_kernel, iterations=1)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, close_kernel, iterations=1)

            contours_info = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if isinstance(contours_info, tuple) and len(contours_info) == 3:
                _, contours, _ = contours_info
            else:
                contours, _ = contours_info

            for cnt in contours:
                x, y, bw, bh = cv2.boundingRect(cnt)
                bbox_area = float(bw * bh)
                if bw < 22 or bh < 22:
                    continue
                if bbox_area < frame_area * 0.008 or bbox_area > frame_area * 0.55:
                    continue

                fill_ratio = float(cv2.countNonZero(mask[y:y + bh, x:x + bw])) / max(1.0, bbox_area)
                if fill_ratio < 0.02 or fill_ratio > 0.50:
                    continue

                mean_dark = 255.0 - float(np.mean(gray[y:y + bh, x:x + bw]))
                if mean_dark < 22.0:
                    continue

                aspect_ratio = float(bw) / max(1.0, float(bh))
                aspect = max(aspect_ratio, 1.0 / max(1e-6, aspect_ratio))
                if aspect > 2.8:
                    continue

                touch_margin = 6
                touch_count = int(x <= touch_margin) + int(y <= touch_margin)
                touch_count += int(x + bw >= w - touch_margin) + int(y + bh >= h - touch_margin)
                if touch_count >= 3:
                    continue

                inner_margin = max(4, int(round(min(bw, bh) * 0.16)))
                ix0 = x + inner_margin
                iy0 = y + inner_margin
                ix1 = x + bw - inner_margin
                iy1 = y + bh - inner_margin
                center_fill = 0.0
                center_mean = 255.0
                ring_fill = fill_ratio
                if ix1 > ix0 and iy1 > iy0:
                    inner_area = float((ix1 - ix0) * (iy1 - iy0))
                    inner_dark = float(cv2.countNonZero(mask[iy0:iy1, ix0:ix1]))
                    center_fill = inner_dark / max(1.0, inner_area)
                    center_mean = self._mean_gray_value(gray[iy0:iy1, ix0:ix1])
                    ring_area = max(1.0, bbox_area - inner_area)
                    ring_fill = max(0.0, float(cv2.countNonZero(mask[y:y + bh, x:x + bw])) - inner_dark) / ring_area
                if center_fill > 0.32 and center_mean < 95.0:
                    continue
                if ring_fill < 0.08:
                    continue

                signature = self._measure_merge_box_signature(gray, mask, x, y, bw, bh)
                if signature is None:
                    continue
                side_scores = signature["side_scores"]
                if signature["strong_count"] < 2:
                    continue
                if signature["strong_three_avg"] < 0.28:
                    continue
                if max(side_scores["top"], side_scores["bottom"]) < 0.22:
                    continue
                if max(side_scores["left"], side_scores["right"]) < 0.18:
                    continue
                if signature["center_dark_ratio"] > 0.38 and signature["center_mean"] < 85.0:
                    continue

                seam_bonus = 1.0
                if seam_x is not None:
                    seam_x = int(round(seam_x))
                    center_x = x + bw * 0.5
                    dist_to_seam = abs(center_x - seam_x)
                    if x <= seam_x <= x + bw:
                        seam_bonus = 1.45
                    else:
                        seam_bonus = 0.70 + 0.50 * max(0.0, 1.0 - dist_to_seam / max(1.0, w * 0.45))

                square_bonus = 0.72 + 0.50 * min(1.0, 1.0 / max(1.0, aspect))
                support_bonus = 0.75 + 0.55 * signature["strong_three_avg"] + 0.08 * float(signature["strong_count"])
                contrast_bonus = 0.88 + 0.05 * float(signature["contrast_hits"])
                ring_bonus = 0.75 + min(0.50, ring_fill)
                center_bonus = 0.80 + 0.25 * min(1.0, max(0.0, center_mean / 180.0))
                score = bbox_area * (0.45 + mean_dark / 255.0) * (1.08 - min(fill_ratio, 0.50))
                score *= seam_bonus * square_bonus * support_bonus * contrast_bonus * ring_bonus * center_bonus

                if score > best_score:
                    best_score = score
                    best_bbox = (int(x), int(y), int(x + bw), int(y + bh))

        return best_bbox

    def _detect_half_black_rect_bbox(self, frame, side_hint=None):
        if frame is None or frame.size == 0:
            return None

        h, w = frame.shape[:2]
        if h < 8 or w < 8:
            return None

        role_key = str(side_hint or "").strip().lower()
        role_bbox = self._detect_role_bbox_for_merge(frame, role_key)
        if role_bbox is not None or role_key in ("left", "right"):
            return role_bbox

        frame_area = float(h * w)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        try:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray = clahe.apply(gray)
        except Exception:
            pass

        try:
            gray = cv2.GaussianBlur(gray, (5, 5), 0)
        except Exception:
            pass

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        best_bbox = None
        best_score = -1.0

        for thr in (55, 70, 85, 100, 120):
            mask = cv2.inRange(gray, 0, thr)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
            mask = cv2.dilate(mask, kernel, iterations=1)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

            contours_info = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if isinstance(contours_info, tuple) and len(contours_info) == 3:
                _, contours, _ = contours_info
            else:
                contours, _ = contours_info

            for cnt in contours:
                x, y, bw, bh = cv2.boundingRect(cnt)
                bbox_area = float(bw * bh)
                if bw < 18 or bh < 18:
                    continue
                if bbox_area < frame_area * 0.003 or bbox_area > frame_area * 0.70:
                    continue

                fill_ratio = float(cv2.countNonZero(mask[y:y + bh, x:x + bw])) / max(1.0, bbox_area)
                if fill_ratio < 0.01 or fill_ratio > 0.88:
                    continue

                mean_dark = 255.0 - float(np.mean(gray[y:y + bh, x:x + bw]))
                if mean_dark < 35.0:
                    continue

                aspect = max(float(bw) / max(1.0, float(bh)), float(bh) / max(1.0, float(bw)))
                if aspect > 8.0:
                    continue

                center_x_ratio = float(x + bw * 0.5) / max(1.0, float(w))
                side_bonus = 1.0
                if side_hint == "left":
                    side_bonus += max(0.0, 0.5 - center_x_ratio) * 0.15
                elif side_hint == "right":
                    side_bonus += max(0.0, center_x_ratio - 0.5) * 0.15

                score = bbox_area * (0.5 + mean_dark / 255.0) * side_bonus
                if score > best_score:
                    best_score = score
                    best_bbox = (int(x), int(y), int(x + bw), int(y + bh))

        return best_bbox

    def _crop_frame_with_padding(self, frame, bbox, pad_x, pad_y):
        if frame is None or frame.size == 0:
            return None, (0, 0, 0, 0)

        h, w = frame.shape[:2]
        if bbox is None:
            return frame.copy(), (0, 0, w, h)

        x1, y1, x2, y2 = bbox
        x1 = max(0, int(x1) - int(pad_x))
        y1 = max(0, int(y1) - int(pad_y))
        x2 = min(w, int(x2) + int(pad_x))
        y2 = min(h, int(y2) + int(pad_y))
        if x2 <= x1 or y2 <= y1:
            return frame.copy(), (0, 0, w, h)
        return frame[y1:y2, x1:x2].copy(), (x1, y1, x2, y2)

    def _resize_frame_keep_aspect(self, frame, target_h):
        if frame is None or frame.size == 0:
            return None, 1.0
        src_h, src_w = frame.shape[:2]
        if src_h <= 0 or src_w <= 0:
            return None, 1.0
        scale = float(target_h) / max(1.0, float(src_h))
        target_w = max(1, int(round(src_w * scale)))
        interpolation = cv2.INTER_LINEAR if scale >= 1.0 else cv2.INTER_AREA
        resized = cv2.resize(frame, (target_w, target_h), interpolation=interpolation)
        return resized, scale

    def _can_build_half_rect_merge_preview(self):
        if self.same_id_split_view:
            return True
        left_cam_id = self.camera_roles.get("left")
        right_cam_id = self.camera_roles.get("right")
        if left_cam_id is None or right_cam_id is None:
            return False
        try:
            return int(left_cam_id) != int(right_cam_id)
        except Exception:
            return False

    def _build_half_rect_merge_preview(self, left_frame, right_frame):
        return self._build_half_rect_merge_preview_full(left_frame, right_frame)

    def _build_half_rect_merge_preview_full(self, left_frame, right_frame):
        if left_frame is None or right_frame is None:
            return None

        if left_frame.size == 0 or right_frame.size == 0:
            return None

        left_h, left_w = left_frame.shape[:2]
        right_h, right_w = right_frame.shape[:2]
        if left_h <= 0 or left_w <= 0 or right_h <= 0 or right_w <= 0:
            return None

        # Keep the merge preview stable: stitch full left/right views instead of crop-following the box.
        target_h = max(left_h, right_h)
        left_resized, left_scale = self._resize_frame_keep_aspect(left_frame, target_h)
        right_resized, right_scale = self._resize_frame_keep_aspect(right_frame, target_h)
        if left_resized is None or right_resized is None:
            return None

        merge = np.hstack([left_resized, right_resized])
        seam_x = left_resized.shape[1]
        prev_bbox = getattr(self, 'multi_merge_last_bbox', None)
        prev_miss = int(getattr(self, 'multi_merge_miss_frames', 0))
        merge_diag = float(max(1.0, math.hypot(merge.shape[1], merge.shape[0])))

        left_bbox, _left_pts = self._detect_role_shape_for_merge(left_frame, "left")
        right_bbox, _right_pts = self._detect_role_shape_for_merge(right_frame, "right")

        def _map_bbox_to_merge(bbox, side_key):
            if bbox is None:
                return None
            x1, y1, x2, y2 = [float(v) for v in bbox]
            if side_key == "left":
                sx = left_scale
                ox = 0
                max_w = left_resized.shape[1]
            else:
                sx = right_scale
                ox = seam_x
                max_w = right_resized.shape[1]
            mx1 = ox + int(round(x1 * sx))
            my1 = int(round(y1 * sx))
            mx2 = ox + int(round(x2 * sx))
            my2 = int(round(y2 * sx))
            mx1 = max(0, min(merge.shape[1] - 1, mx1))
            my1 = max(0, min(merge.shape[0] - 1, my1))
            if side_key == "left":
                mx2 = max(mx1 + 1, min(max_w, mx2))
            else:
                mx2 = max(mx1 + 1, min(merge.shape[1], mx2))
            my2 = max(my1 + 1, min(merge.shape[0], my2))
            return (mx1, my1, mx2, my2)

        left_local = _map_bbox_to_merge(left_bbox, "left")
        right_local = _map_bbox_to_merge(right_bbox, "right")

        def _bbox_area(bbox):
            if bbox is None:
                return 0.0
            return float(max(1, bbox[2] - bbox[0]) * max(1, bbox[3] - bbox[1]))

        def _candidate_score(bbox):
            if bbox is None:
                return -1.0
            area = _bbox_area(bbox)
            bw = max(1.0, float(bbox[2] - bbox[0]))
            bh = max(1.0, float(bbox[3] - bbox[1]))
            aspect = max(bw / bh, bh / bw)
            score = math.sqrt(max(1.0, area)) * (0.84 + 0.32 * min(1.0, 1.0 / max(1.0, aspect)))
            if prev_bbox is not None:
                prev_cx = (float(prev_bbox[0]) + float(prev_bbox[2])) * 0.5
                prev_cy = (float(prev_bbox[1]) + float(prev_bbox[3])) * 0.5
                cur_cx = (float(bbox[0]) + float(bbox[2])) * 0.5
                cur_cy = (float(bbox[1]) + float(bbox[3])) * 0.5
                dist = math.hypot(cur_cx - prev_cx, cur_cy - prev_cy)
                score *= 0.34 + 1.56 * max(0.0, 1.0 - dist / max(1.0, 0.42 * merge_diag))
            return score

        current_quad = None
        current_source = None
        cross_margin = max(18, int(round(min(left_resized.shape[1], right_resized.shape[1]) * 0.08)))
        if left_local is not None and right_local is not None:
            left_near_seam = left_local[2] >= left_resized.shape[1] - cross_margin
            right_near_seam = right_local[0] <= seam_x + cross_margin
            if left_near_seam and right_near_seam:
                current_quad = np.array(
                    [
                        [left_local[0], min(left_local[1], right_local[1])],
                        [max(right_local[0] + 1, right_local[2] - 1), min(left_local[1], right_local[1])],
                        [max(right_local[0] + 1, right_local[2] - 1), max(left_local[3] - 1, right_local[3] - 1)],
                        [left_local[0], max(left_local[3] - 1, right_local[3] - 1)],
                    ],
                    dtype=np.int32,
                )
                current_source = "side-cross"
            else:
                chosen = left_local if _candidate_score(left_local) >= _candidate_score(right_local) else right_local
                current_quad = np.array(
                    [
                        [chosen[0], chosen[1]],
                        [max(chosen[0] + 1, chosen[2] - 1), chosen[1]],
                        [max(chosen[0] + 1, chosen[2] - 1), max(chosen[1] + 1, chosen[3] - 1)],
                        [chosen[0], max(chosen[1] + 1, chosen[3] - 1)],
                    ],
                    dtype=np.int32,
                )
                current_source = "side"
        elif left_local is not None or right_local is not None:
            chosen = left_local if left_local is not None else right_local
            current_quad = np.array(
                [
                    [chosen[0], chosen[1]],
                    [max(chosen[0] + 1, chosen[2] - 1), chosen[1]],
                    [max(chosen[0] + 1, chosen[2] - 1), max(chosen[1] + 1, chosen[3] - 1)],
                    [chosen[0], max(chosen[1] + 1, chosen[3] - 1)],
                ],
                dtype=np.int32,
            )
            current_source = "side"
        else:
            merged_bbox = self._detect_merge_preview_box_bbox(merge, seam_x=seam_x)
            if merged_bbox is None:
                merged_bbox = self._detect_half_black_rect_bbox(merge, None)
            if merged_bbox is not None:
                mx1, my1, mx2, my2 = [int(v) for v in merged_bbox]
                merged_w = max(1, mx2 - mx1)
                merged_h = max(1, my2 - my1)
                merged_area = float(merged_w * merged_h)
                seam_margin = max(10, int(round(min(left_resized.shape[1], right_resized.shape[1]) * 0.04)))
                crosses_seam = mx1 <= seam_x + seam_margin and mx2 >= seam_x - seam_margin
                too_large = (
                    merged_w > merge.shape[1] * 0.74
                    or merged_h > merge.shape[0] * 0.82
                    or merged_area > float(merge.shape[0] * merge.shape[1]) * 0.45
                )
                if crosses_seam and not too_large:
                    current_quad = np.array(
                        [[mx1, my1], [mx2, my1], [mx2, my2], [mx1, my2]],
                        dtype=np.int32,
                    )
                    current_source = "merged"

        current_bbox = self._points_to_bbox(current_quad, merge.shape) if current_quad is not None else None
        if current_bbox is not None and prev_bbox is not None:
            prev_cx = (float(prev_bbox[0]) + float(prev_bbox[2])) * 0.5
            prev_cy = (float(prev_bbox[1]) + float(prev_bbox[3])) * 0.5
            cur_cx = (float(current_bbox[0]) + float(current_bbox[2])) * 0.5
            cur_cy = (float(current_bbox[1]) + float(current_bbox[3])) * 0.5
            dist = math.hypot(cur_cx - prev_cx, cur_cy - prev_cy)
            if current_source == "merged" and prev_miss < 3 and dist > max(54.0, 0.16 * merge_diag):
                current_bbox = None
                current_quad = None
            elif dist <= max(36.0, 0.10 * max(merge.shape[0], merge.shape[1])):
                current_bbox = tuple(
                    int(round(float(prev_bbox[idx]) * 0.64 + float(current_bbox[idx]) * 0.36))
                    for idx in range(4)
                )
                bx1, by1, bx2, by2 = current_bbox
                current_quad = np.array(
                    [[bx1, by1], [bx2, by1], [bx2, by2], [bx1, by2]],
                    dtype=np.int32,
                )
        if current_bbox is not None:
            self.multi_merge_last_bbox = current_bbox
            self.multi_merge_miss_frames = 0
        elif prev_bbox is not None and prev_miss < 4:
            current_bbox = tuple(int(v) for v in prev_bbox)
            bx1, by1, bx2, by2 = current_bbox
            current_quad = np.array(
                [[bx1, by1], [bx2, by1], [bx2, by2], [bx1, by2]],
                dtype=np.int32,
            )
            self.multi_merge_miss_frames = prev_miss + 1
        else:
            self.multi_merge_last_bbox = None
            self.multi_merge_miss_frames = 0

        if current_quad is not None:
            cv2.polylines(merge, [current_quad], True, (255, 255, 255), 5, cv2.LINE_AA)
            cv2.polylines(merge, [current_quad], True, (0, 0, 0), 3, cv2.LINE_AA)
        current_center = None
        if current_quad is not None:
            try:
                center = np.mean(np.array(current_quad, dtype=np.float32), axis=0)
                current_center = (int(round(float(center[0]))), int(round(float(center[1]))))
            except Exception:
                current_center = None

        return {
            "frame": merge,
            "quad": current_quad,
            "bbox": current_bbox,
            "center": current_center,
        }

        left_bbox, left_pts = self._detect_role_shape_for_merge(left_frame, "left")
        right_bbox, right_pts = self._detect_role_shape_for_merge(right_frame, "right")

        pad_x = 4
        pad_y = 4
        if left_bbox is not None and right_bbox is not None:
            left_w = max(1, int(left_bbox[2] - left_bbox[0]))
            right_w = max(1, int(right_bbox[2] - right_bbox[0]))
            left_h = max(1, int(left_bbox[3] - left_bbox[1]))
            right_h = max(1, int(right_bbox[3] - right_bbox[1]))
            pad_x = max(2, int(max(left_w, right_w) * 0.02))
            pad_y = max(2, int(max(left_h, right_h) * 0.02))

        left_crop, left_crop_rect = self._crop_frame_with_padding(left_frame, left_bbox, pad_x, pad_y)
        right_crop, right_crop_rect = self._crop_frame_with_padding(right_frame, right_bbox, pad_x, pad_y)
        if left_crop is None or right_crop is None:
            return None

        if left_pts is not None and left_bbox is not None:
            left_crop = self._mask_crop_to_polygon(left_crop, left_pts, left_crop_rect)
        if right_pts is not None and right_bbox is not None:
            right_crop = self._mask_crop_to_polygon(right_crop, right_pts, right_crop_rect)

        target_h = max(left_crop.shape[0], right_crop.shape[0])
        left_resized, left_scale = self._resize_frame_keep_aspect(left_crop, target_h)
        right_resized, right_scale = self._resize_frame_keep_aspect(right_crop, target_h)
        if left_resized is None or right_resized is None:
            return None

        merge = np.hstack([left_resized, right_resized])
        seam_x = left_resized.shape[1]
        cv2.line(merge, (seam_x, 0), (seam_x, merge_h - 1), (0, 200, 255), 1, cv2.LINE_AA)

        left_local = None
        right_local = None
        if left_bbox is not None:
            lx1 = int(round((left_bbox[0] - left_crop_rect[0]) * left_scale))
            ly1 = int(round((left_bbox[1] - left_crop_rect[1]) * left_scale))
            lx2 = int(round((left_bbox[2] - left_crop_rect[0]) * left_scale))
            ly2 = int(round((left_bbox[3] - left_crop_rect[1]) * left_scale))
            left_local = (
                max(0, min(left_resized.shape[1] - 1, lx1)),
                max(0, min(merge_h - 1, ly1)),
                max(1, min(left_resized.shape[1], lx2)),
                max(1, min(merge_h, ly2)),
            )

        if right_bbox is not None:
            rx1 = int(round((right_bbox[0] - right_crop_rect[0]) * right_scale))
            ry1 = int(round((right_bbox[1] - right_crop_rect[1]) * right_scale))
            rx2 = int(round((right_bbox[2] - right_crop_rect[0]) * right_scale))
            ry2 = int(round((right_bbox[3] - right_crop_rect[1]) * right_scale))
            right_local = (
                seam_x + max(0, min(right_resized.shape[1] - 1, rx1)),
                max(0, min(merge_h - 1, ry1)),
                seam_x + max(1, min(right_resized.shape[1], rx2)),
                max(1, min(merge_h, ry2)),
            )

        try:
            if left_local is not None:
                cv2.rectangle(
                    merge,
                    (left_local[0], left_local[1]),
                    (max(left_local[0] + 1, left_local[2] - 1), max(left_local[1] + 1, left_local[3] - 1)),
                    (255, 255, 0),
                    1,
                    cv2.LINE_AA,
                )
            if right_local is not None:
                cv2.rectangle(
                    merge,
                    (right_local[0], right_local[1]),
                    (max(right_local[0] + 1, right_local[2] - 1), max(right_local[1] + 1, right_local[3] - 1)),
                    (255, 255, 0),
                    1,
                    cv2.LINE_AA,
                )
        except Exception:
            pass

        current_quad = None
        if left_local is not None and right_local is not None:
            right_x = max(right_local[0] + 1, right_local[2] - 1)
            full_quad = np.array(
                [
                    [left_local[0], left_local[1]],
                    [right_x, right_local[1]],
                    [right_x, max(right_local[1] + 1, right_local[3] - 1)],
                    [left_local[0], max(left_local[1] + 1, left_local[3] - 1)],
                ],
                dtype=np.int32,
            )
            cv2.polylines(merge, [full_quad], True, (255, 255, 255), 5, cv2.LINE_AA)
            cv2.polylines(merge, [full_quad], True, (0, 0, 0), 3, cv2.LINE_AA)
            current_quad = full_quad
        elif left_local is not None:
            left_quad = np.array(
                [
                    [left_local[0], left_local[1]],
                    [max(left_local[0] + 1, left_local[2] - 1), left_local[1]],
                    [max(left_local[0] + 1, left_local[2] - 1), max(left_local[1] + 1, left_local[3] - 1)],
                    [left_local[0], max(left_local[1] + 1, left_local[3] - 1)],
                ],
                dtype=np.int32,
            )
            cv2.polylines(merge, [left_quad], True, (255, 255, 255), 5, cv2.LINE_AA)
            cv2.polylines(merge, [left_quad], True, (0, 0, 0), 3, cv2.LINE_AA)
            current_quad = left_quad
        elif right_local is not None:
            right_quad = np.array(
                [
                    [right_local[0], right_local[1]],
                    [max(right_local[0] + 1, right_local[2] - 1), right_local[1]],
                    [max(right_local[0] + 1, right_local[2] - 1), max(right_local[1] + 1, right_local[3] - 1)],
                    [right_local[0], max(right_local[1] + 1, right_local[3] - 1)],
                ],
                dtype=np.int32,
            )
            cv2.polylines(merge, [right_quad], True, (255, 255, 255), 5, cv2.LINE_AA)
            cv2.polylines(merge, [right_quad], True, (0, 0, 0), 3, cv2.LINE_AA)
            current_quad = right_quad

        # 兜底：如果左右单独检测不稳定，就在已经拼好的预览图上再做一次整体黑框检测。
        merged_bbox = self._detect_half_black_rect_bbox(merge, None)
        merged_bbox = self._detect_merge_preview_box_bbox(merge, seam_x=seam_x)
        if merged_bbox is None:
            merged_bbox = self._detect_half_black_rect_bbox(merge, None)
        merged_quad = None
        if merged_bbox is not None:
            mx1, my1, mx2, my2 = [int(v) for v in merged_bbox]
            merged_quad = np.array(
                [[mx1, my1], [mx2, my1], [mx2, my2], [mx1, my2]],
                dtype=np.int32,
            )

        if merged_quad is not None:
            cur_bbox = self._points_to_bbox(current_quad, merge.shape) if current_quad is not None else None
            cur_area = 0.0
            if cur_bbox is not None:
                cur_area = float(max(1, cur_bbox[2] - cur_bbox[0]) * max(1, cur_bbox[3] - cur_bbox[1]))
            merged_area = float(max(1, merged_bbox[2] - merged_bbox[0]) * max(1, merged_bbox[3] - merged_bbox[1]))
            if current_quad is None or merged_area > cur_area * 1.15:
                current_quad = merged_quad
                cv2.polylines(merge, [merged_quad], True, (255, 255, 255), 5, cv2.LINE_AA)
                cv2.polylines(merge, [merged_quad], True, (0, 0, 0), 3, cv2.LINE_AA)

        current_bbox = self._points_to_bbox(current_quad, merge.shape) if current_quad is not None else None
        current_center = None
        if current_quad is not None:
            try:
                center = np.mean(np.array(current_quad, dtype=np.float32), axis=0)
                current_center = (int(round(float(center[0]))), int(round(float(center[1]))))
            except Exception:
                current_center = None

        return {
            "frame": merge,
            "quad": current_quad,
            "bbox": current_bbox,
            "center": current_center,
        }

    def start_camera_stream(self, source_id):
        cam_id = int(source_id.split("_")[1])
        self.cap = self.open_camera_capture_with_fallback(cam_id)
        if self.cap is None or not self.cap.isOpened():
            raise ConnectionError(f"无法打开摄像头 {source_id}")
        self.video_timer.start(33)  # ~30fps

    def start_video_file_stream(self, source_id):
        file_path = source_id.replace("file_", "", 1)
        self.cap = cv2.VideoCapture(file_path)
        if not self.cap.isOpened():
            raise ConnectionError(f"无法打开视频文件: {file_path}")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.video_timer.start(int(1000 / fps) if fps > 0 else 33)

    def stop_all_streams(self):
        if self.is_recording:
            self.ui.recordBtn.setChecked(False)

        self.video_timer.stop()

        if self.cap:
            self.cap.release()
            self.cap = None

        if self.multi_cap:
            try:
                self.multi_cap.release()
            except Exception:
                pass
            self.multi_cap = None

        if self.multi_caps:
            for _role, cap in list(self.multi_caps.items()):
                try:
                    cap.release()
                except Exception:
                    pass
            self.multi_caps = {}
            self.multi_last_frames = {}
            self.multi_panel_rects = {}
            self.multi_panel_content_rects = {}
            self.multi_composite_size = None
            self.multi_annotated_main_frame = None
        self.multi_half_rect_overlay_frame = None
        self.multi_half_rect_overlay_meta = None
        self.multi_preview_rect = None
        self.multi_preview_content_rect = None
        self.multi_merge_last_bbox = None
        self.multi_merge_miss_frames = 0
        self._clear_tilt_gap_measurements()
        try:
            detect_top.clear_gap_measurement()
        except Exception:
            pass
        try:
            detect_front.clear_gap_measurement()
        except Exception:
            pass

        self.source = None
        self.current_frame_for_snapshot = None
        self.original_image_frame = None
        self.same_id_split_view = False

        font = QFont("Microsoft YaHei UI", 24)
        self.ui.videoDisplayLabel.setFont(font)
        self.ui.videoDisplayLabel.clear()
        self.ui.videoDisplayLabel.setText("预制梁吊装位置识别系统\n\n请在下方选择视频源或打开文件")

        self.update_status("所有视频流已关闭。")
        print("所有视频流已停止。")

    #------------------------------------------------------------------


    #------------------------------ 摄像头帧处理 ------------------------------

    def process_camera_video_frame(self):
        if self.source == "multi_roles":
            self.process_multi_camera_frames()
            return

        if self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                display_frame = frame
                if isinstance(self.source, str) and self.source.startswith("role_") and self.is_4ch_composite_mode():
                    if self.same_id_split_view:
                        role_frames = self.split_4ch_frame(frame)
                        display_frame = role_frames.get(self.current_role_key)
                        if display_frame is None:
                            display_frame = frame
                    else:
                        # 同 ID 共享模式：每个角色都看同一完整画面
                        display_frame = frame

                self.current_frame_for_snapshot = display_frame.copy()
                self.original_image_frame = display_frame.copy()
                # 单视角仅走主绘制流程，避免预标注残留导致 NONE 仍显示蓝框
                self.update_display_frame(display_frame)

                if self.is_recording and self.video_writer:
                    self.video_writer.write(display_frame)
            else:
                self.stop_all_streams()
                QMessageBox.information(self, "提示", "视频播放结束或摄像头断开。")

    def process_multi_camera_frames(self):
        if self.multi_cap and self.multi_cap.isOpened():
            ret, composite_frame = self.multi_cap.read()
            if ret and composite_frame is not None:
                if self.same_id_split_view:
                    frames = self.split_4ch_frame(composite_frame)
                else:
                    # 同 ID 共享模式：四个角色都使用同一整帧
                    frames = {role_key: composite_frame.copy() for role_key in self.multi_roles_order}
                self.multi_last_frames = {
                    role_key: frm.copy() if frm is not None else None
                    for role_key, frm in frames.items()
                }
            else:
                frames = {
                    role_key: (frm.copy() if frm is not None else None)
                    for role_key, frm in self.multi_last_frames.items()
                }

            preview_data = None
            if self._can_build_half_rect_merge_preview():
                preview_data = self._build_half_rect_merge_preview(
                    frames.get("left"),
                    frames.get("right"),
                )
            self.multi_half_rect_overlay_meta = preview_data
            self.multi_half_rect_overlay_frame = self._annotate_merge_preview_frame(preview_data) if preview_data is not None else None

            if self.multi_main_role not in self.multi_roles_order:
                self.multi_main_role = "top"

            annotated_frames = {}
            for role_key, frm in frames.items():
                if frm is not None:
                    mod = _role_detect_modules.get(role_key)
                    if mod is not None:
                        # 传递 YOLO 开关状态
                        annotated_frames[role_key] = mod.annotate_frame(frm, yolo_enabled=self.yolo_enabled)
                    else:
                        annotated_frames[role_key] = frm.copy()
                else:
                    annotated_frames[role_key] = None
            self._sync_gap_measurements_from_modules(frames)

            main_frame = frames.get(self.multi_main_role)
            if main_frame is not None:
                if self.multi_half_rect_overlay_frame is None:
                    self.current_frame_for_snapshot = main_frame.copy()
                    self.original_image_frame = main_frame.copy()
                    self.update_display_frame(main_frame.copy())
                    if self.multi_annotated_main_frame is not None:
                        annotated_frames[self.multi_main_role] = self.multi_annotated_main_frame.copy()
                if self.is_recording and self.video_writer:
                    self.video_writer.write(main_frame)

            self.render_multi_view(annotated_frames)
            return

        if not self.multi_caps:
            self.multi_half_rect_overlay_frame = None
            self._clear_tilt_gap_measurements()
            self.render_multi_view({})
            return

        frames = {}
        alive_caps = {}

        for role_key, cap in list(self.multi_caps.items()):
            if cap is None or not cap.isOpened():
                continue
            ret, frame = cap.read()
            if ret and frame is not None:
                frames[role_key] = frame
                self.multi_last_frames[role_key] = frame
                alive_caps[role_key] = cap
            else:
                # 读帧失败时尝试使用上一帧，避免画面瞬时黑屏
                if role_key in self.multi_last_frames:
                    frames[role_key] = self.multi_last_frames[role_key]
                    alive_caps[role_key] = cap
                else:
                    try:
                        cap.release()
                    except Exception:
                        pass

        self.multi_caps = alive_caps
        preview_data = None
        if self._can_build_half_rect_merge_preview():
            preview_data = self._build_half_rect_merge_preview(
                frames.get("left"),
                frames.get("right"),
            )
        self.multi_half_rect_overlay_meta = preview_data
        self.multi_half_rect_overlay_frame = self._annotate_merge_preview_frame(preview_data) if preview_data is not None else None

        if self.multi_main_role not in self.multi_roles_order:
            self.multi_main_role = "top"

        # 对所有画面独立运行检测并标注（按角色调用各自的检测脚本）
        annotated_frames = {}
        for role_key, frm in frames.items():
            if frm is not None:
                mod = _role_detect_modules.get(role_key)
                if mod is not None:
                    annotated_frames[role_key] = mod.annotate_frame(frm, yolo_enabled=self.yolo_enabled)
                else:
                    annotated_frames[role_key] = frm.copy()
            else:
                annotated_frames[role_key] = None
        self._sync_gap_measurements_from_modules(frames)

        main_frame = frames.get(self.multi_main_role)
        if main_frame is not None:
            if self.multi_half_rect_overlay_frame is None:
                self.current_frame_for_snapshot = main_frame.copy()
                self.original_image_frame = main_frame.copy()
                # 主画面额外运行完整算法更新侧栏信息
                self.update_display_frame(main_frame.copy())
                # 用主画面完整标注覆盖简单标注
                if self.multi_annotated_main_frame is not None:
                    annotated_frames[self.multi_main_role] = self.multi_annotated_main_frame.copy()
            if self.is_recording and self.video_writer:
                self.video_writer.write(main_frame)

        self.render_multi_view(annotated_frames)

    def _fit_frame_to_rect(self, frame, target_w, target_h, mode="contain"):
        if frame is None or target_w <= 0 or target_h <= 0:
            return None
        src_h, src_w = frame.shape[:2]
        if src_h <= 0 or src_w <= 0:
            return None

        if mode == "cover":
            scale = max(float(target_w) / float(src_w), float(target_h) / float(src_h))
        else:
            scale = min(float(target_w) / float(src_w), float(target_h) / float(src_h))
        new_w = max(1, int(round(src_w * scale)))
        new_h = max(1, int(round(src_h * scale)))
        interpolation = cv2.INTER_LINEAR if scale >= 1.0 else cv2.INTER_AREA
        resized = cv2.resize(frame, (new_w, new_h), interpolation=interpolation)

        if mode == "cover":
            start_x = max(0, (new_w - target_w) // 2)
            start_y = max(0, (new_h - target_h) // 2)
            end_x = start_x + target_w
            end_y = start_y + target_h
            return resized[start_y:end_y, start_x:end_x]

        canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        # 用深灰填充留白，比纯黑更柔和
        canvas[:, :] = (20, 20, 20)
        offset_x = max(0, (target_w - new_w) // 2)
        offset_y = max(0, (target_h - new_h) // 2)
        canvas[offset_y:offset_y + new_h, offset_x:offset_x + new_w] = resized
        return canvas

    def _get_fitted_content_rect(self, frame, target_w, target_h, mode="contain"):
        if frame is None or target_w <= 0 or target_h <= 0:
            return None
        src_h, src_w = frame.shape[:2]
        if src_h <= 0 or src_w <= 0:
            return None
        if mode == "cover":
            return (0, 0, target_w, target_h)
        scale = min(float(target_w) / float(src_w), float(target_h) / float(src_h))
        new_w = max(1, int(round(src_w * scale)))
        new_h = max(1, int(round(src_h * scale)))
        offset_x = max(0, (target_w - new_w) // 2)
        offset_y = max(0, (target_h - new_h) // 2)
        return (offset_x, offset_y, new_w, new_h)

    def _build_move_hint_lines_for_frame(self, frame_w, frame_h):
        if frame_w is None or frame_h is None:
            return None
        frame_w = int(frame_w)
        frame_h = int(frame_h)
        if frame_w <= 0 or frame_h <= 0:
            return None

        try:
            cur_x = int(round(float(self.current_center[0])))
            cur_y = int(round(float(self.current_center[1])))
        except Exception:
            return None

        if getattr(self, 'target_center', None) is not None:
            try:
                tx, ty = self.target_center
            except Exception:
                tx, ty = frame_w // 2, frame_h // 2
        else:
            tx, ty = frame_w // 2, frame_h // 2

        tx = max(0, min(frame_w - 1, int(round(tx))))
        ty = max(0, min(frame_h - 1, int(round(ty))))
        cur_x = max(0, min(frame_w - 1, cur_x))
        cur_y = max(0, min(frame_h - 1, cur_y))

        dir_x = tx - cur_x
        dir_y = ty - cur_y
        px_x = abs(int(dir_x))
        px_y = abs(int(dir_y))

        if getattr(self, 'calibrated', False) and getattr(self, 'mm_per_pixel', None) is not None:
            m_x = (px_x * float(self.mm_per_pixel)) / 1000.0
            m_y = (px_y * float(self.mm_per_pixel)) / 1000.0
            if dir_x > 0:
                horiz_text = f"向右: {m_x:.3f} m"
            elif dir_x < 0:
                horiz_text = f"向左: {m_x:.3f} m"
            else:
                horiz_text = "向左/向右: 0.000 m"

            if dir_y > 0:
                vert_text = f"向后: {m_y:.3f} m"
            elif dir_y < 0:
                vert_text = f"向前: {m_y:.3f} m"
            else:
                vert_text = "向前/向后: 0.000 m"
        else:
            if dir_x > 0:
                horiz_text = f"向右: {px_x} 像素"
            elif dir_x < 0:
                horiz_text = f"向左: {px_x} 像素"
            else:
                horiz_text = "向左/向右: 0 像素"

            if dir_y > 0:
                vert_text = f"向下: {px_y} 像素"
            elif dir_y < 0:
                vert_text = f"向上: {px_y} 像素"
            else:
                vert_text = "向前/向后: 0 像素"

        return horiz_text, vert_text

    def _paint_move_hint_on_pixmap(self, pixmap, anchor_rect, frame_w, frame_h):
        if pixmap is None or anchor_rect is None:
            return

        lines = self._build_move_hint_lines_for_frame(frame_w, frame_h)
        if not lines:
            return

        try:
            ax, ay, aw, ah = [int(v) for v in anchor_rect]
        except Exception:
            return
        if aw < 120 or ah < 80:
            return

        painter = QPainter(pixmap)
        try:
            try:
                painter.setRenderHint(QPainter.TextAntialiasing, True)
                painter.setRenderHint(QPainter.Antialiasing, True)
            except Exception:
                pass

            margin = max(10, int(min(aw, ah) * 0.018))
            font_px = max(12, min(18, int(min(aw, ah) / 30)))
            padding = max(7, int(font_px * 0.42))
            line_gap = max(2, int(font_px * 0.12))

            fm = None
            rect_w = 0
            rect_h = 0
            while font_px >= 11:
                font = QFont("Microsoft YaHei", font_px)
                font.setBold(True)
                painter.setFont(font)
                fm = painter.fontMetrics()
                rect_w = max(fm.horizontalAdvance(line) for line in lines) + padding * 2
                rect_h = fm.height() * len(lines) + line_gap * (len(lines) - 1) + padding * 2
                if rect_w <= max(40, aw - margin * 2) and rect_h <= max(32, ah - margin * 2):
                    break
                font_px -= 1
                padding = max(6, int(font_px * 0.42))
                line_gap = max(2, int(font_px * 0.14))

            if fm is None:
                return

            rect_x = ax + aw - rect_w - margin
            rect_y = ay + margin
            painter.fillRect(rect_x, rect_y, rect_w, rect_h, QColor(0, 0, 0, 90))
            painter.setPen(QColor(255, 255, 255))

            text_x = rect_x + padding
            text_y = rect_y + padding + fm.ascent()
            for idx, line in enumerate(lines):
                painter.drawText(text_x, text_y + idx * (fm.height() + line_gap), line)
        finally:
            painter.end()

    def _update_alignment_ui_from_centers(self, current_center, target_center, box_half_w, box_half_h, per_axis_tol):
        try:
            current_center = (int(round(current_center[0])), int(round(current_center[1])))
            target_center = (int(round(target_center[0])), int(round(target_center[1])))
        except Exception:
            return

        def corners(center, half_w, half_h):
            cx, cy = center
            tl = (cx - half_w, cy - half_h)
            tr = (cx + half_w, cy - half_h)
            bl = (cx - half_w, cy + half_h)
            br = (cx + half_w, cy + half_h)
            return tl, tr, bl, br

        t_tl, t_tr, t_bl, t_br = corners(target_center, box_half_w, box_half_h)
        c_tl, c_tr, c_bl, c_br = corners(current_center, box_half_w, box_half_h)

        target_text = (
            f"中心: ({target_center[0]}, {target_center[1]})\n"
            f"左上: ({t_tl[0]}, {t_tl[1]})  右上: ({t_tr[0]}, {t_tr[1]})\n"
            f"左下: ({t_bl[0]}, {t_bl[1]})  右下: ({t_br[0]}, {t_br[1]})"
        )
        current_text = (
            f"中心: ({current_center[0]}, {current_center[1]})\n"
            f"左上: ({c_tl[0]}, {c_tl[1]})  右上: ({c_tr[0]}, {c_tr[1]})\n"
            f"左下: ({c_bl[0]}, {c_bl[1]})  右下: ({c_br[0]}, {c_br[1]})"
        )
        self.ui.targetPointLabel.setText(target_text)
        self.ui.currentPointLabel.setText(current_text)

        dir_x = target_center[0] - current_center[0]
        dir_y = target_center[1] - current_center[1]
        px_x = abs(int(dir_x))
        px_y = abs(int(dir_y))

        success_flag = (px_x <= per_axis_tol and px_y <= per_axis_tol)
        if success_flag:
            if getattr(self, 'calibrated', False) and getattr(self, 'mm_per_pixel', None) is not None:
                m_x = (px_x * float(self.mm_per_pixel)) / 1000.0
                m_y = (px_y * float(self.mm_per_pixel)) / 1000.0
                direction_text = f"已对齐 ({px_x} px, {px_y} px)  SUCCESS - ({m_x:.3f} m, {m_y:.3f} m)"
            else:
                direction_text = f"已对齐 ({px_x}, {px_y})  SUCCESS"
        else:
            parts = []
            if dir_x > 0:
                parts.append(f"向右 {px_x} 像素")
            elif dir_x < 0:
                parts.append(f"向左 {px_x} 像素")

            if dir_y > 0:
                parts.append(f"向下 {px_y} 像素")
            elif dir_y < 0:
                parts.append(f"向上 {px_y} 像素")

            if getattr(self, 'calibrated', False) and getattr(self, 'mm_per_pixel', None) is not None:
                m_x = (px_x * float(self.mm_per_pixel)) / 1000.0
                m_y = (px_y * float(self.mm_per_pixel)) / 1000.0
                metric_parts = []
                if px_x > 0:
                    metric_parts.append(f"{m_x:.3f} m")
                if px_y > 0:
                    metric_parts.append(f"{m_y:.3f} m")
                metric_text = ", ".join(metric_parts)
                direction_text = ", ".join(parts) + f" ({metric_text})"
            else:
                direction_text = ", ".join(parts) + f" (dx={dir_x}, dy={dir_y})"

        self.ui.moveDirectionLabel.setText(direction_text)

        try:
            max_abs = max(px_x, px_y)
            if getattr(self, 'manual_target', False) and getattr(self, 'initial_alignment_error', None) is None:
                self.initial_alignment_error = float(max(max_abs, per_axis_tol * 1.0, 1.0))

            if getattr(self, 'initial_alignment_error', None) is not None:
                denom = float(max(self.initial_alignment_error, per_axis_tol, 1.0))
            else:
                denom = float(max(per_axis_tol * 4.0, 1.0))

            raw_prog = (1.0 - (float(max_abs) / denom)) * 100.0
            raw_prog = max(0.0, min(100.0, raw_prog))

            if getattr(self, 'alignment_progress_ema', None) is None:
                self.alignment_progress_ema = 100.0 if success_flag else raw_prog
            else:
                if success_flag:
                    self.alignment_progress_ema = 100.0
                else:
                    a = getattr(self, 'progress_smooth_alpha', 0.25)
                    self.alignment_progress_ema = a * raw_prog + (1.0 - a) * float(self.alignment_progress_ema)

            progress = int(round(max(0.0, min(100.0, float(self.alignment_progress_ema)))))
        except Exception:
            progress = 0

        self.ui.alignmentProgressBar.setValue(progress)

    def _annotate_merge_preview_frame(self, preview_data):
        if not isinstance(preview_data, dict):
            return None

        preview_frame = preview_data.get("frame")
        if preview_frame is None or getattr(preview_frame, "size", 0) == 0:
            return None

        frame = preview_frame.copy()
        h, w = frame.shape[:2]
        if h <= 0 or w <= 0:
            return None

        try:
            if hasattr(self, 'box_width_spin'):
                self.box_half_w = int(self.box_width_spin.value())
            if hasattr(self, 'box_height_spin'):
                self.box_half_h = int(self.box_height_spin.value())
        except Exception:
            pass
        box_half_w = int(self.box_half_w)
        box_half_h = int(self.box_half_h)
        max_half = max(box_half_w, box_half_h)

        if not getattr(self, 'manual_target', False) and not getattr(self, 'shape_locked', False):
            self.target_center = (w // 2, h // 2)

        if getattr(self, 'target_center', None) is not None:
            try:
                tx, ty = self.target_center
            except Exception:
                tx, ty = w // 2, h // 2
        else:
            tx, ty = w // 2, h // 2
        tx = max(0, min(w - 1, int(round(tx))))
        ty = max(0, min(h - 1, int(round(ty))))
        target_center = (tx, ty)

        current_quad = preview_data.get("quad")
        if current_quad is not None:
            try:
                current_quad = np.array(current_quad, dtype=np.int32).reshape(-1, 2)
            except Exception:
                current_quad = None

        current_center = preview_data.get("center")
        if current_center is None and current_quad is not None:
            try:
                centroid = np.mean(current_quad.astype(np.float32), axis=0)
                current_center = (int(round(float(centroid[0]))), int(round(float(centroid[1]))))
            except Exception:
                current_center = None
        if current_center is None:
            try:
                prev_cx = int(round(float(self.current_center[0])))
                prev_cy = int(round(float(self.current_center[1])))
                current_center = (prev_cx, prev_cy)
            except Exception:
                current_center = (w // 2, h // 2)

        cx = max(0, min(w - 1, int(round(current_center[0]))))
        cy = max(0, min(h - 1, int(round(current_center[1]))))
        current_center = (cx, cy)
        self.current_center = (float(cx), float(cy))

        try:
            slider_val = self.ui.toleranceSlider.value()
            slider_min = self.ui.toleranceSlider.minimum()
            slider_max = self.ui.toleranceSlider.maximum()
            per_axis_tol = 3.0 + (
                float(slider_val - slider_min) * (10.0 - 3.0) / max(1.0, float(slider_max - slider_min))
            )
        except Exception:
            per_axis_tol = 5.0

        if current_quad is not None and len(current_quad) >= 3:
            cv2.polylines(frame, [current_quad], True, (0, 0, 255), 2, cv2.LINE_AA)
        else:
            cv2.rectangle(
                frame,
                (max(0, cx - box_half_w), max(0, cy - box_half_h)),
                (min(w - 1, cx + box_half_w), min(h - 1, cy + box_half_h)),
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

        try:
            if hasattr(self, 'target_shape_base') and self.target_shape_base is not None:
                base = np.array(self.target_shape_base, dtype=np.float32)
                pts = (base + np.array(target_center, dtype=np.float32)).astype(np.int32)
                self.target_shape = pts
                self._last_target_frame_size = (w, h)
                cv2.polylines(frame, [pts], isClosed=True, color=(0, 255, 0), thickness=2, lineType=cv2.LINE_AA)
            else:
                self.target_shape = None
                cv2.rectangle(
                    frame,
                    (max(0, tx - box_half_w), max(0, ty - box_half_h)),
                    (min(w - 1, tx + box_half_w), min(h - 1, ty + box_half_h)),
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
        except Exception:
            self.target_shape = None
            cv2.rectangle(
                frame,
                (max(0, tx - box_half_w), max(0, ty - box_half_h)),
                (min(w - 1, tx + box_half_w), min(h - 1, ty + box_half_h)),
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

        cv2.drawMarker(
            frame,
            current_center,
            (0, 0, 255),
            markerType=cv2.MARKER_CROSS,
            markerSize=max(10, int(max_half * 0.55)),
            thickness=2,
            line_type=cv2.LINE_AA,
        )
        cv2.drawMarker(
            frame,
            target_center,
            (0, 255, 255) if getattr(self, 'manual_target', False) else (255, 255, 0),
            markerType=cv2.MARKER_CROSS,
            markerSize=max(10, int(max_half * 0.55)),
            thickness=2,
            line_type=cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "Current",
            (max(0, current_center[0] - box_half_w), max(18, current_center[1] - box_half_h - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "Target",
            (max(0, target_center[0] - box_half_w), max(18, target_center[1] - box_half_h - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )

        self.current_frame_for_snapshot = frame.copy()
        self.original_image_frame = frame.copy()
        self._update_alignment_ui_from_centers(current_center, target_center, box_half_w, box_half_h, per_axis_tol)
        return frame

    def render_multi_view_old(self, frames):
        if not isinstance(frames, dict):
            return

        main_frame = frames.get(self.multi_main_role)
        if main_frame is None and frames:
            main_frame = next(iter(frames.values()))

        if main_frame is None:
            base_w, base_h = 1280, 720
        else:
            base_h, base_w = main_frame.shape[:2]

        canvas = np.zeros((base_h, base_w, 3), dtype=np.uint8)
        canvas[:, :] = (12, 12, 14)

        # 紧凑拼接：无留白、无间隙
        gap = 6
        min_preview_w = 80
        desired_right_w = max(96, int(round(base_w * 0.34)))
        max_right_w = max(1, base_w - gap - min_preview_w)
        right_w = max(1, min(desired_right_w, max_right_w))
        preview_w = max(1, base_w - gap - right_w)
        right_x = min(base_w - 1, preview_w + gap)

        preview_rect = (0, 0, preview_w, base_h)
        col_gap = gap if right_w >= 2 else 0
        row_gap = gap if base_h >= 2 else 0
        cell_w_left = max(1, (right_w - col_gap) // 2)
        cell_w_right = max(1, right_w - cell_w_left - col_gap)
        cell_h_top = max(1, (base_h - row_gap) // 2)
        cell_h_bottom = max(1, base_h - cell_h_top - row_gap)

        panel_rects = {
            "top": (right_x, 0, cell_w_left, cell_h_top),
            "front": (right_x + cell_w_left + col_gap, 0, cell_w_right, cell_h_top),
            "left": (right_x, cell_h_top + row_gap, cell_w_left, cell_h_bottom),
            "right": (
                right_x + cell_w_left + col_gap,
                cell_h_top + row_gap,
                cell_w_right,
                cell_h_bottom,
            ),
        }

        small_roles = [r for r in self.multi_roles_order if r != self.multi_main_role]
        # 确保即使角色顺序变化也最多显示 3 个小窗
        small_roles = small_roles[:3]

        for i, role_key in enumerate(small_roles):
            y0 = int(i * base_h / 3)
            y1 = int((i + 1) * base_h / 3)
            panel_rects[role_key] = (right_x, y0, right_w, max(1, y1 - y0))

        # 绘制各面板
        for role_key, (x, y, w, h) in panel_rects.items():
            role_frame = frames.get(role_key)
            if role_frame is not None:
                fit_mode = "cover" if role_key == self.multi_main_role else "contain"
                fitted = self._fit_frame_to_rect(role_frame, w, h, mode=fit_mode)
                if fitted is not None:
                    canvas[y:y + h, x:x + w] = fitted
            else:
                cv2.rectangle(canvas, (x, y), (x + w, y + h), (35, 35, 35), -1)
                missing_text = "Not found"
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 1.0 if h >= 200 else 0.7
                thick = 2
                (tw, th), _ = cv2.getTextSize(missing_text, font, font_scale, thick)
                tx = x + max(8, (w - tw) // 2)
                ty = y + max(th + 8, (h + th) // 2)
                cv2.putText(canvas, missing_text, (tx, ty), font, font_scale, (255, 255, 255), thick, cv2.LINE_AA)

            is_main = role_key == self.multi_main_role
            # 主视场深红色，次视场深蓝色
            border_color = (32, 0, 128)  
            border_thick = 2
            if is_main:
                border_color = (32, 0, 128) 
                border_thick = 4
            cv2.rectangle(canvas, (x, y), (x + w, y + h), border_color, border_thick)

            role_name_map = {
                "top": "TOP",
                "front": "FRONT",
                "left": "LEFT",
                "right": "RIGHT",
            }
            role_name = role_name_map.get(role_key, str(role_key).upper())
            port_text = self.get_role_port_text(role_key)
            text = f"{role_name} {port_text}"
            if w < 420:
                font_scale = 0.26
            elif w < 720:
                font_scale = 0.32
            else:
                font_scale = 0.40
            text_y = y + (18 if w < 420 else 22)
            cv2.putText(canvas, text, (x + 8, text_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA)

        preview = getattr(self, 'multi_half_rect_overlay_frame', None)
        main_rect = panel_rects.get(self.multi_main_role)
        if preview is not None and main_rect is not None:
            rx, ry, rw, rh = main_rect
            avail_w = max(1, rw - 24)
            avail_h = max(1, rh - 24)
            overlay_w = min(max(220, int(rw * 0.34)), avail_w)
            overlay_h = min(max(140, int(rh * 0.30)), avail_h)
            if overlay_w >= 120 and overlay_h >= 90:
                fitted_preview = self._fit_frame_to_rect(preview, overlay_w, overlay_h, mode="contain")
                if fitted_preview is not None:
                    overlay_x = rx + max(8, rw - overlay_w - 12)
                    overlay_y = ry + max(8, rh - overlay_h - 12)
                    cv2.rectangle(
                        canvas,
                        (overlay_x - 4, overlay_y - 4),
                        (overlay_x + overlay_w + 4, overlay_y + overlay_h + 4),
                        (18, 18, 18),
                        -1,
                    )
                    canvas[overlay_y:overlay_y + overlay_h, overlay_x:overlay_x + overlay_w] = fitted_preview
                    cv2.rectangle(
                        canvas,
                        (overlay_x - 2, overlay_y - 2),
                        (overlay_x + overlay_w + 2, overlay_y + overlay_h + 2),
                        (0, 200, 255),
                        2,
                    )

        self.multi_panel_rects = panel_rects
        self.multi_composite_size = (base_w, base_h)

        rgb_image = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        q_image = QImage(rgb_image.data, w, h, ch * w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(q_image)
        scaled_pixmap = pixmap.scaled(
            self.ui.videoDisplayLabel.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.ui.videoDisplayLabel.setPixmap(scaled_pixmap)

    def render_multi_view(self, frames):
        if not isinstance(frames, dict):
            return

        main_frame = frames.get(self.multi_main_role)
        if main_frame is None and frames:
            main_frame = next(iter(frames.values()))

        label_rect = self.ui.videoDisplayLabel.contentsRect()
        label_w = max(1, int(label_rect.width()))
        label_h = max(1, int(label_rect.height()))
        if label_w > 32 and label_h > 32:
            base_w, base_h = label_w, label_h
        elif main_frame is None:
            base_w, base_h = 1280, 720
        else:
            base_h, base_w = main_frame.shape[:2]

        canvas = np.zeros((base_h, base_w, 3), dtype=np.uint8)
        canvas[:, :] = (12, 12, 14)

        gap = 6
        min_preview_w = 80
        desired_right_w = max(96, int(round(base_w * 0.34)))
        max_right_w = max(1, base_w - gap - min_preview_w)
        right_w = max(1, min(desired_right_w, max_right_w))
        preview_w = max(1, base_w - gap - right_w)
        right_x = min(base_w - 1, preview_w + gap)

        preview_rect = (0, 0, preview_w, base_h)
        col_gap = gap if right_w >= 2 else 0
        row_gap = gap if base_h >= 2 else 0
        cell_w = max(1, (right_w - col_gap) // 2)
        cell_h = max(1, (base_h - row_gap) // 2)

        panel_rects = {
            "top": (right_x, 0, cell_w, cell_h),
            "front": (right_x + cell_w + col_gap, 0, max(1, right_w - cell_w - col_gap), cell_h),
            "left": (right_x, cell_h + row_gap, cell_w, max(1, base_h - cell_h - row_gap)),
            "right": (
                right_x + cell_w + col_gap,
                cell_h + row_gap,
                max(1, right_w - cell_w - col_gap),
                max(1, base_h - cell_h - row_gap),
            ),
        }

        self.multi_preview_rect = preview_rect
        self.multi_preview_content_rect = preview_rect

        preview = getattr(self, 'multi_half_rect_overlay_frame', None)
        px, py, pw, ph = preview_rect
        preview_frame = preview
        if preview_frame is None:
            preview_frame = np.zeros((ph, pw, 3), dtype=np.uint8)
            preview_frame[:, :] = (18, 18, 20)

        if pw > 0 and ph > 0:
            fitted_preview = self._fit_frame_to_rect(preview_frame, pw, ph, mode="contain")
            if fitted_preview is not None:
                canvas[py:py + ph, px:px + pw] = fitted_preview
            preview_content = self._get_fitted_content_rect(preview_frame, pw, ph, mode="contain")
            if preview_content is not None:
                ox, oy, cw, ch = preview_content
                self.multi_preview_content_rect = (px + ox, py + oy, cw, ch)
            cv2.rectangle(canvas, (px, py), (px + max(1, pw - 1), py + max(1, ph - 1)), (0, 200, 255), 1)
            cv2.putText(
                canvas,
                "MERGE PREVIEW",
                (px + 10, py + 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.70,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        role_name_map = {
            "top": "TOP",
            "front": "FRONT",
            "left": "LEFT",
            "right": "RIGHT",
        }
        panel_content_rects = {}

        for role_key in self.multi_roles_order:
            x, y, w, h = panel_rects[role_key]
            x = max(0, min(base_w - 1, int(x)))
            y = max(0, min(base_h - 1, int(y)))
            w = max(1, min(int(w), base_w - x))
            h = max(1, min(int(h), base_h - y))
            role_frame = frames.get(role_key)
            if role_frame is not None:
                fit_mode = "contain"
                fitted = self._fit_frame_to_rect(role_frame, w, h, mode=fit_mode)
                if fitted is not None:
                    canvas[y:y + h, x:x + w] = fitted
                content_rect = self._get_fitted_content_rect(role_frame, w, h, mode=fit_mode)
                if content_rect is not None:
                    ox, oy, cw, ch = content_rect
                    panel_content_rects[role_key] = (x + ox, y + oy, cw, ch)
            else:
                cv2.rectangle(canvas, (x, y), (x + w, y + h), (35, 35, 35), -1)
                missing_text = "Not found"
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.7 if h < 220 else 0.9
                thick = 2
                (tw, th), _ = cv2.getTextSize(missing_text, font, font_scale, thick)
                tx = x + max(8, (w - tw) // 2)
                ty = y + max(th + 8, (h + th) // 2)
                cv2.putText(canvas, missing_text, (tx, ty), font, font_scale, (255, 255, 255), thick, cv2.LINE_AA)

            is_main = role_key == self.multi_main_role
            border_color = (48, 48, 92)
            border_thick = 1
            if is_main:
                border_color = (0, 200, 255)
                border_thick = 2
            cv2.rectangle(canvas, (x, y), (x + w, y + h), border_color, border_thick)

            role_name = role_name_map.get(role_key, str(role_key).upper())
            port_text = self.get_role_port_text(role_key)
            suffix = " MAIN" if is_main else ""
            text = f"{role_name} {port_text}{suffix}".strip()
            font_scale = 0.70 if w < 360 else 0.76
            text_y = y + (26 if w < 360 else 30)
            cv2.putText(canvas, text, (x + 8, text_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA)

        self.multi_panel_rects = panel_rects
        self.multi_panel_content_rects = panel_content_rects
        self.multi_composite_size = (base_w, base_h)

        rgb_image = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        q_image = QImage(rgb_image.data, w, h, ch * w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(q_image)
        hint_frame = getattr(self, 'current_frame_for_snapshot', None)
        if hint_frame is None:
            hint_frame = main_frame
        if hint_frame is not None:
            try:
                hint_h, hint_w = hint_frame.shape[:2]
                self._paint_move_hint_on_pixmap(pixmap, preview_rect, hint_w, hint_h)
            except Exception:
                pass
        self.ui.videoDisplayLabel.setPixmap(pixmap)

    def update_display_frame(self, frame):
        if frame is None:
            return

#------------------------------ 主识别流程：初始化与状态读取 ------------------------------
        # 模拟视觉识别：假设目标点固定在画面中心（除非用户手动设置 target_center）
        h, w = frame.shape[:2]
        raw_frame_for_gap = frame.copy()

        # 读取几何中心（黄点）平移量（像素）
        try:
            geom_dx = int(getattr(self, 'geom_center_offset_dx', 0))
            geom_dy = int(getattr(self, 'geom_center_offset_dy', 0))
        except Exception:
            geom_dx, geom_dy = 0, 0
        # 初始化：目标点在画面中心，红框位置保存在 self.current_center
        if hasattr(self, 'target_center') and self.target_center is not None:
            tx, ty = self.target_center
            # 保证坐标在当前帧范围内
            tx = max(0, min(w - 1, int(tx)))
            ty = max(0, min(h - 1, int(ty)))
            target_center = (tx, ty)
        else:
            target_center = (w // 2, h // 2)
        if not hasattr(self, 'sim_angle'):
            self.sim_angle = 0.0
        if not hasattr(self, 'current_center'):
            # 初始将红框中心设为 (0, 0)（屏幕坐标系的左上角）
            self.current_center = (0.0, 0.0)
        # 绘制与移动逻辑：先计算纠偏量，再按纠偏值移动红框，最后绘制并显示
        # 矩形框半边长度，可通过侧边输入调整
        try:
            if hasattr(self, 'box_width_spin'):
                self.box_half_w = int(self.box_width_spin.value())
            if hasattr(self, 'box_height_spin'):
                self.box_half_h = int(self.box_height_spin.value())
        except Exception:
            pass
        box_half_w = int(self.box_half_w)
        box_half_h = int(self.box_half_h)
        max_half = max(box_half_w, box_half_h)

        # 计算中心点距离（纠偏量）
        dx = target_center[0] - int(self.current_center[0])
        dy = target_center[1] - int(self.current_center[1])
        distance = math.hypot(dx, dy)

        # 读取滑块阈值并映射为每轴容差（px）
        slider_val = self.ui.toleranceSlider.value()
        slider_min = self.ui.toleranceSlider.minimum()
        slider_max = self.ui.toleranceSlider.maximum()
        # 将滑块值线性映射为每轴容差：滑块最小时 3 像素，最大时 10 像素
        try:
            per_axis_tol = 3.0 + (float(slider_val - slider_min) * (10.0 - 3.0) / max(1.0, float(slider_max - slider_min)))
        except Exception:
            per_axis_tol = float(slider_val)


#------------------------------ 主识别流程：执行识别（YOLO/传统视觉） ------------------------------
        # 优先使用方形检测结果作为当前红框位置；若未检测到则回退到平滑移动逻辑
        active_role = self.get_active_processing_role()
        _active_mod = _role_detect_modules.get(active_role, detect_top)
        outer_pts, inner_pts = _active_mod.detect_squares(frame, yolo_enabled=self.yolo_enabled)
        current_detection_method = 'none'
        # 更新侧栏显示：当前使用的检测方法
        try:
            _dm = _active_mod.get_detection_method()
            current_detection_method = _dm if _dm else 'none'
            if hasattr(self, 'processingMethodLabel') and self.processingMethodLabel is not None:
                self.processingMethodLabel.setText(_dm.upper() if _dm else 'NONE')
            if hasattr(self, 'templateSimilarityLabel') and self.templateSimilarityLabel is not None:
                sim_val = None
                if hasattr(_active_mod, 'get_template_similarity_score'):
                    sim_val = _active_mod.get_template_similarity_score()
                if sim_val is None:
                    self.templateSimilarityLabel.setText("--")
                else:
                    self.templateSimilarityLabel.setText(f"{float(sim_val) * 100.0:.1f}%")
        except Exception:
            pass
        gap_measurement = None
        if active_role in ("top", "front"):
            if self.source == "multi_roles":
                gap_measurement = bar_gap_detector.clone_measurement(self.role_gap_measurements.get(active_role))
            elif hasattr(_active_mod, "measure_bar_gap"):
                try:
                    gap_measurement = _active_mod.measure_bar_gap(raw_frame_for_gap, smooth=True)
                except Exception:
                    gap_measurement = None
                self._set_role_gap_measurement(active_role, gap_measurement)
                other_role = "front" if active_role == "top" else "top"
                self._set_role_gap_measurement(other_role, None)
                self._refresh_tilt_gap_display()
        elif self.source != "multi_roles":
            self._clear_tilt_gap_measurements()
        detected_pts = None

#------------------------------ 主识别流程：可视化YOLO结果 ------------------------------
        # 可视化：最佳 YOLO 框（蓝框 + cls/conf），只画一个
        if self.yolo_enabled:
            try:
                best = getattr(yolo_detector, 'last_best', None)
                if best is not None and len(best) >= 6:
                    x1, y1, x2, y2, conf, cls = best
                    x1 = int(max(0, min(w - 1, x1)))
                    y1 = int(max(0, min(h - 1, y1)))
                    x2 = int(max(0, min(w - 1, x2)))
                    y2 = int(max(0, min(h - 1, y2)))
                    if x2 > x1 and y2 > y1:
                        blue = (255, 0, 0)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), blue, 2, lineType=cv2.LINE_AA)
                        label = f"YOLO cls:{int(cls)} conf:{float(conf):.2f}"
                        ty = y1 - 8 if y1 - 8 > 10 else y1 + 18
                        cv2.putText(frame, label, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, blue, 2, cv2.LINE_AA)
            except Exception:
                pass

        #------------------------------ 主识别流程：可视化轮廓与中心 ------------------------------
        # 可视化：将检测到的矩形轮廓用蓝色线条描出，并标记中心
        try:
            blue = (255, 0, 0)
            yellow = (0, 255, 255)
            use_half_black_outline = "half-black" in str(current_detection_method).lower()
            if outer_pts is not None:
                outer_poly = outer_pts.astype(np.int32)
                if use_half_black_outline:
                    cv2.polylines(frame, [outer_poly], True, (255, 255, 255), 5, lineType=cv2.LINE_AA)
                    cv2.polylines(frame, [outer_poly], True, (0, 0, 0), 3, lineType=cv2.LINE_AA)
                else:
                    cv2.polylines(frame, [outer_poly], True, blue, 2, lineType=cv2.LINE_AA)
            if inner_pts is not None:
                cv2.polylines(frame, [inner_pts.astype(np.int32)], True, blue, 2, lineType=cv2.LINE_AA)
            # 额外标记矩形中心点（黄点+坐标文字）
            pts_for_center = outer_pts if outer_pts is not None else inner_pts
            if pts_for_center is not None:
                cx_cy = np.mean(pts_for_center, axis=0)
                cx_i = int(round(float(cx_cy[0]) + float(geom_dx)))
                cy_i = int(round(float(cx_cy[1]) + float(geom_dy)))
                # 裁剪到画面内，避免偏移后越界
                cx_i = max(0, min(w - 1, cx_i))
                cy_i = max(0, min(h - 1, cy_i))
                cv2.circle(frame, (cx_i, cy_i), 4, yellow, -1, lineType=cv2.LINE_AA)
                cv2.putText(frame, f"({cx_i}, {cy_i})", (cx_i + 6, cy_i - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, yellow, 1, cv2.LINE_AA)
        except Exception:
            pass
        try:
            if gap_measurement is not None:
                bar_gap_detector.draw_gap_measurement(
                    frame,
                    gap_measurement,
                    label=f"{active_role.upper()} GAP",
                    mm_per_pixel=getattr(self, "mm_per_pixel", None),
                )
        except Exception:
            pass

        #------------------------------ 主识别流程：识别结果驱动框体移动 ------------------------------
        if outer_pts is not None or inner_pts is not None:
            detected_pts = outer_pts if outer_pts is not None else inner_pts
            cx, cy = np.mean(detected_pts, axis=0)
            cur_x = float(cx) + float(geom_dx)
            cur_y = float(cy) + float(geom_dy)
            # 裁剪到画面内，避免偏移后越界
            cur_x = float(max(0, min(w - 1, cur_x)))
            cur_y = float(max(0, min(h - 1, cur_y)))
            # 检测到的形状不再直接覆盖已锁定或默认的 target_shape_base
            # 仅记录最近一次检测到的形状以供参考（但不覆盖 target_shape_base）
            try:
                self.last_detected_shape = np.array(detected_pts, dtype=np.int32)
            except Exception:
                self.last_detected_shape = None
            # 如果当前未手动设置目标位置且目标未被锁定，则将目标位置固定在画面中心
            if not getattr(self, 'manual_target', False) and not getattr(self, 'shape_locked', False):
                self.target_center = (w // 2, h // 2)
        else:
            # 将红框按纠偏值平滑移动：每轴每帧最多移动 self.max_step 像素，避免瞬移
            cur_x = float(self.current_center[0])
            cur_y = float(self.current_center[1])
            max_step = float(self.max_step)

            # 计算每轴的移动量（不超过 max_step）
            move_x = min(max_step, abs(dx))
            move_y = min(max_step, abs(dy))

            if dx > 0:
                cur_x += move_x
            elif dx < 0:
                cur_x -= move_x

            if dy > 0:
                cur_y += move_y
            elif dy < 0:
                cur_y -= move_y

        #------------------------------ 主识别流程：目标框绘制与叠加 ------------------------------
        # 如果接近目标且剩余偏差小于等于 1 像素，则直接取目标位置，保证能完全重合
        if abs(target_center[0] - cur_x) <= 1 and abs(target_center[1] - cur_y) <= 1:
            cur_x, cur_y = float(target_center[0]), float(target_center[1])

        self.current_center = (cur_x, cur_y)
        current_center = (int(round(cur_x)), int(round(cur_y)))

        # 在新位置绘制矩形框和标签
        cv2.rectangle(frame,
                  (current_center[0] - box_half_w, current_center[1] - box_half_h),
                  (current_center[0] + box_half_w, current_center[1] + box_half_h),
                  (0, 0, 255), 2)  # 红色框
        # 根据 base 形状与目标位置计算实际要绘制的目标形状（优先使用 self.target_shape_base）
        try:
            if hasattr(self, 'target_shape_base') and self.target_shape_base is not None:
                # 如果未手动设置位置，每帧都保持位于画面中心
                # 仅当形状未被锁定时，检测更新会使目标保持在画面中心
                if not getattr(self, 'shape_locked', False):
                    if not getattr(self, 'manual_target', False):
                        self.target_center = (w // 2, h // 2)

                base = np.array(self.target_shape_base, dtype=np.float32)
                # pos 使用 self.target_center（若为 None 则使用局部 target_center）
                pos = np.array(self.target_center if getattr(self, 'target_center', None) is not None else target_center, dtype=np.float32)
                pts = (base + pos).astype(np.int32)
                # 保存用于其它地方的 target_shape
                self.target_shape = pts
                # 记录 target_shape 对应的帧尺寸，便于后续在不同分辨率下映射坐标
                try:
                    self._last_target_frame_size = (w, h)
                except Exception:
                    self._last_target_frame_size = None
                cv2.polylines(frame, [pts], isClosed=True, color=(0, 255, 0), thickness=2, lineType=cv2.LINE_AA)
                # 将文本位置设置为多边形中心
                tx, ty = int(np.mean(pts[:, 0])), int(np.mean(pts[:, 1]))
                target_center = (tx, ty)
            else:
                # 没有检测到形状基形时使用矩形框（behavior same as before）
                cv2.rectangle(frame,
                              (target_center[0] - box_half_w, target_center[1] - box_half_h),
                              (target_center[0] + box_half_w, target_center[1] + box_half_h),
                              (0, 255, 0), 2)  # 绿色框
                self.target_shape = None
        except Exception:
            # 退回到矩形显示
            cv2.rectangle(frame,
                          (target_center[0] - box_half_w, target_center[1] - box_half_h),
                          (target_center[0] + box_half_w, target_center[1] + box_half_h),
                          (0, 255, 0), 2)
            self.target_shape = None
        # 可视化框选过程：如果正在框选，绘制半透明填充与边框
        try:
            if getattr(self, 'selection_rect', None) is not None and getattr(self, 'selecting', False):
                x0, y0, x1, y1 = self.selection_rect
                # 保证坐标在图像范围内
                x0, y0 = max(0, x0), max(0, y0)
                x1, y1 = min(frame.shape[1]-1, x1), min(frame.shape[0]-1, y1)
                overlay = frame.copy()
                cv2.rectangle(overlay, (x0, y0), (x1, y1), (255, 0, 0), -1)  # blue fill
                alpha = 0.25
                cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
                cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 0, 255), 2)  # red border
        except Exception:
            pass
        # 在目标点位置绘制一个小十字，用于清晰标注点击或设置的目标
        try:
            tx, ty = int(round(target_center[0])), int(round(target_center[1]))
            # 手动设置的目标使用黄色十字，否则使用青色
            if hasattr(self, 'manual_target') and self.manual_target:
                cross_color = (0, 255, 255)  # 黄色 (BGR)
                cross_size = max(8, int(max_half * 0.6))
                thickness = 2
            else:
                cross_color = (255, 255, 0)  # 青色 (BGR)
                cross_size = max(6, int(max_half * 0.5))
                thickness = 1
            # 使用 drawMarker 绘制十字
            cv2.drawMarker(frame, (tx, ty), cross_color, markerType=cv2.MARKER_CROSS,
                           markerSize=cross_size, thickness=thickness, line_type=cv2.LINE_AA)
        except Exception:
            pass
        # 绘制标定点和连线（如果处于标定过程中或已测量像素间隔）
        try:
            if getattr(self, 'calib_points', None) and len(self.calib_points) > 0:
                # 在帧上标记点和连线
                for i, p in enumerate(self.calib_points):
                    px, py = int(p[0]), int(p[1])
                    cv2.drawMarker(frame, (px, py), (0, 255, 255), markerType=cv2.MARKER_TILTED_CROSS,
                                   markerSize=12, thickness=2, line_type=cv2.LINE_AA)
                if len(self.calib_points) == 2:
                    p0 = self.calib_points[0]
                    p1 = self.calib_points[1]
                    cv2.line(frame, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), (0, 255, 255), 2)
                    # 在连线中点显示像素距离和（若有）实际距离
                    midx = int((p0[0] + p1[0]) / 2)
                    midy = int((p0[1] + p1[1]) / 2)
                    if getattr(self, 'calib_pixel_distance', None) is not None:
                        pd = float(self.calib_pixel_distance)
                        text = f"{int(round(pd))} px"
                        if getattr(self, 'calibrated', False) and getattr(self, 'mm_per_pixel', None) is not None:
                            # 将标定阶段显示的毫米改为厘米（保留三位小数）
                            mm = pd * float(self.mm_per_pixel)
                            cm = mm / 10.0
                            text = f"{cm:.3f} cm ({int(round(pd))} px)"
                        cv2.putText(frame, text, (midx + 6, midy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        except Exception:
            pass

        # 绘制测距时的点与连线（如果用户正在测距或有测量点）
        try:
            if getattr(self, 'measure_points', None) and len(self.measure_points) > 0:
                # 画点
                for i, p in enumerate(self.measure_points):
                    px, py = int(p[0]), int(p[1])
                    cv2.drawMarker(frame, (px, py), (255, 0, 0), markerType=cv2.MARKER_TILTED_CROSS,
                                   markerSize=12, thickness=2, line_type=cv2.LINE_AA)
                if len(self.measure_points) == 2:
                    p0 = self.measure_points[0]
                    p1 = self.measure_points[1]
                    cv2.line(frame, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), (255, 0, 0), 2)
                    # 在连线中点显示实际距离（米，保留三位小数）
                    midx = int((p0[0] + p1[0]) / 2)
                    midy = int((p0[1] + p1[1]) / 2)
                    px_dist = float(np.linalg.norm(np.array(p1, dtype=float) - np.array(p0, dtype=float)))
                    mm_per_px = getattr(self, 'mm_per_pixel', None)
                    if mm_per_px is not None:
                        dist_m = (px_dist * float(mm_per_px)) / 1000.0
                        text = f"{dist_m:.3f} m"
                    else:
                        text = f"{int(round(px_dist))} px"
                    cv2.putText(frame, text, (midx + 6, midy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        except Exception:
            pass
        cv2.putText(frame, "Box",
                (current_center[0] - box_half_w, current_center[1] - box_half_h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 0, 255), 1, cv2.LINE_AA)  # 红色文字
        cv2.putText(frame, "Target",
                (target_center[0] - box_half_w, target_center[1] - box_half_h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 255, 0), 1, cv2.LINE_AA)  # 绿色文字

        # 不在画面内绘制 SUCCESS（将在侧边标签显示）

        #------------------------------ 主识别流程：显示输出与侧栏同步 ------------------------------

        # 之后把 BGR 转为 RGB 并显示到 QLabel
        # 准备将 OpenCV BGR 帧转换为 QPixmap，但暂不立即显示，
        # 我们将在计算出移动建议后在 pixmap 上绘制右上角大字再显示。
        self.ui.videoDisplayLabel.setFont(QFont())
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        q_image = QImage(rgb_image.data, w, h, ch * w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(q_image)
        # 重新计算用于显示的偏移量（在移动后）
        dir_x = target_center[0] - current_center[0]
        dir_y = target_center[1] - current_center[1]
        distance = math.hypot(dir_x, dir_y)

        # 计算并更新目标点和当前位置的四角坐标（左上/右上/左下/右下）及中心
        def corners(center, half_w, half_h):
            cx, cy = center
            tl = (cx - half_w, cy - half_h)
            tr = (cx + half_w, cy - half_h)
            bl = (cx - half_w, cy + half_h)
            br = (cx + half_w, cy + half_h)
            return tl, tr, bl, br

        t_tl, t_tr, t_bl, t_br = corners(target_center, box_half_w, box_half_h)
        c_tl, c_tr, c_bl, c_br = corners(current_center, box_half_w, box_half_h)

        # 格式化为多行文本，包含中心和四角
        target_text = (
            f"中心: ({target_center[0]}, {target_center[1]})\n"
            f"左上: ({t_tl[0]}, {t_tl[1]})  右上: ({t_tr[0]}, {t_tr[1]})\n"
            f"左下: ({t_bl[0]}, {t_bl[1]})  右下: ({t_br[0]}, {t_br[1]})"
        )

        current_text = (
            f"中心: ({current_center[0]}, {current_center[1]})\n"
            f"左上: ({c_tl[0]}, {c_tl[1]})  右上: ({c_tr[0]}, {c_tr[1]})\n"
            f"左下: ({c_bl[0]}, {c_bl[1]})  右下: ({c_br[0]}, {c_br[1]})"
        )

        self.ui.targetPointLabel.setText(target_text)
        self.ui.currentPointLabel.setText(current_text)

        # 计算移动方向建议（包括具体像素偏移）
        dir_x = target_center[0] - current_center[0]
        dir_y = target_center[1] - current_center[1]
        # 绝对像素数
        px_x = abs(int(dir_x))
        px_y = abs(int(dir_y))

        # SUCCESS 判定：当两个轴的绝对误差都小于等于每轴容差时视为对齐成功
        success_flag = (px_x <= per_axis_tol and px_y <= per_axis_tol)
        if success_flag:
            # 显示已对齐，同时若已标定则显示为米（保留三位小数）
            if getattr(self, 'calibrated', False) and getattr(self, 'mm_per_pixel', None) is not None:
                m_x = (px_x * float(self.mm_per_pixel)) / 1000.0
                m_y = (px_y * float(self.mm_per_pixel)) / 1000.0
                direction_text = f"已对齐 ({px_x} px, {px_y} px)  SUCCESS — ({m_x:.3f} m, {m_y:.3f} m)"
            else:
                direction_text = f"已对齐 ({px_x}, {px_y})  SUCCESS"
        else:
            parts = []
            if dir_x > 0:
                parts.append(f"向右 {px_x} 像素")
            elif dir_x < 0:
                parts.append(f"向左 {px_x} 像素")

            if dir_y > 0:
                parts.append(f"向下 {px_y} 像素")
            elif dir_y < 0:
                parts.append(f"向上 {px_y} 像素")

            # 如果已标定，附加实际距离信息（使用米，保留三位小数）
            if getattr(self, 'calibrated', False) and getattr(self, 'mm_per_pixel', None) is not None:
                m_x = (px_x * float(self.mm_per_pixel)) / 1000.0
                m_y = (px_y * float(self.mm_per_pixel)) / 1000.0
                m_parts = []
                if px_x > 0:
                    m_parts.append(f"{m_x:.3f} m")
                if px_y > 0:
                    m_parts.append(f"{m_y:.3f} m")
                mm_text = "，".join(m_parts)
                # 合并为中文逗号分隔，并附带原始 dx/dy 值作为参考
                direction_text = "，".join(parts) + f" ({mm_text})"
            else:
                direction_text = "，".join(parts) + f" (dx={dir_x}, dy={dir_y})"

        self.ui.moveDirectionLabel.setText(direction_text)

        # 多画面模式下，不直接刷新 videoDisplayLabel，避免与拼接渲染互相覆盖导致闪烁
        if self.source == "multi_roles":
            self.multi_annotated_main_frame = frame.copy()
        else:
            # 最后将带有右上角建议的 pixmap 缩放并显示
            scaled_pixmap = pixmap.scaled(
                self.ui.videoDisplayLabel.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation,
            )
            try:
                self._paint_move_hint_on_pixmap(
                    scaled_pixmap,
                    (0, 0, scaled_pixmap.width(), scaled_pixmap.height()),
                    w,
                    h,
                )
            except Exception:
                pass
            self.ui.videoDisplayLabel.setPixmap(scaled_pixmap)

        # 进度条：使用每轴容差来计算对齐进度，取两个轴中误差较大的轴决定进度
        try:
            max_abs = max(px_x, px_y)
            # 进度基准选择：
            # - 如果用户通过手动设置/框选启动对齐（self.manual_target），则使用 initial_alignment_error
            #   作为进度的起点，使进度从 0 开始并基于初始误差线性增加。
            # - 否则使用 per_axis_tol 的放大倍数作为基准，以便在未手动设置时也能逐步显示进度。
            try:
                if getattr(self, 'manual_target', False) and getattr(self, 'initial_alignment_error', None) is None:
                    # 初始化为当前最大轴误差的三倍容差/当前误差中的较大者，避免初始就为0
                    self.initial_alignment_error = float(max(max_abs, per_axis_tol * 1.0, 1.0))

                if getattr(self, 'initial_alignment_error', None) is not None:
                    denom = float(max(self.initial_alignment_error, per_axis_tol, 1.0))
                else:
                    denom = float(max(per_axis_tol * 4.0, 1.0))

                raw_prog = (1.0 - (float(max_abs) / denom)) * 100.0
                raw_prog = max(0.0, min(100.0, raw_prog))
            except Exception:
                raw_prog = 0.0

            # 当已满足 SUCCESS（两个轴都在容差内）时，立即将显示进度置为 100
            success_flag = (px_x <= per_axis_tol and px_y <= per_axis_tol)

            # 使用 EMA 对进度进行平滑，避免帧间突变
            if getattr(self, 'alignment_progress_ema', None) is None:
                # 首次赋值：若当前已成功直接设为 100，反之设为 raw_prog
                self.alignment_progress_ema = 100.0 if success_flag else raw_prog
            else:
                if success_flag:
                    # 成功时直接置为100，避免用户看到 SUCCESS 但进度很低的困惑
                    self.alignment_progress_ema = 100.0
                else:
                    a = getattr(self, 'progress_smooth_alpha', 0.25)
                    # EMA 更新（仅在非成功时平滑）
                    self.alignment_progress_ema = a * raw_prog + (1.0 - a) * float(self.alignment_progress_ema)

            progress = int(round(max(0.0, min(100.0, float(self.alignment_progress_ema)))))
        except Exception:
            progress = 0

        # 将平滑后的进度值显示到进度条
        self.ui.alignmentProgressBar.setValue(progress)

    def eventFilter(self, source, event):
        # 处理 videoDisplayLabel 的鼠标点击，用以设置目标坐标
        if source == self.ui.videoDisplayLabel:
            try:
                if self.ui.videoDisplayLabel.pixmap() is None or self.current_frame_for_snapshot is None:
                    return False

                def map_pos_to_pixmap(pos):
                    label_w = self.ui.videoDisplayLabel.width()
                    label_h = self.ui.videoDisplayLabel.height()
                    pixmap = self.ui.videoDisplayLabel.pixmap()
                    pix_w = pixmap.width()
                    pix_h = pixmap.height()
                    offset_x = max(0, (label_w - pix_w) // 2)
                    offset_y = max(0, (label_h - pix_h) // 2)
                    rel_x = pos.x() - offset_x
                    rel_y = pos.y() - offset_y
                    if rel_x < 0 or rel_y < 0 or rel_x >= pix_w or rel_y >= pix_h:
                        return None
                    return rel_x, rel_y, pix_w, pix_h

                def pick_multi_role_at_pos(pos):
                    if self.source != "multi_roles":
                        return None
                    if not self.multi_panel_rects or not self.multi_composite_size:
                        return None
                    mapped = map_pos_to_pixmap(pos)
                    if mapped is None:
                        return None
                    rel_x, rel_y, pix_w, pix_h = mapped
                    comp_w, comp_h = self.multi_composite_size
                    cx = int(rel_x * comp_w / max(1, pix_w))
                    cy = int(rel_y * comp_h / max(1, pix_h))
                    for role_key, (x, y, w, h) in self.multi_panel_rects.items():
                        if x <= cx < x + w and y <= cy < y + h:
                            return role_key
                    return None

                # Helper: map mouse pos (QPoint) on QLabel -> frame coords
                def map_pos_to_frame(pos):
                    mapped = map_pos_to_pixmap(pos)
                    if mapped is None:
                        return None
                    rel_x, rel_y, pix_w, pix_h = mapped

                    if self.source == "multi_roles":
                        if not self.multi_panel_rects or not self.multi_composite_size:
                            return None
                        comp_w, comp_h = self.multi_composite_size
                        cx = int(rel_x * comp_w / max(1, pix_w))
                        cy = int(rel_y * comp_h / max(1, pix_h))
                        preview_rect = self.multi_preview_content_rect or self.multi_preview_rect
                        if preview_rect is not None and self.current_frame_for_snapshot is not None:
                            prx, pry, prw, prh = preview_rect
                            if prx <= cx < prx + prw and pry <= cy < pry + prh:
                                frame_h, frame_w = self.current_frame_for_snapshot.shape[:2]
                                frame_x = int((cx - prx) * frame_w / max(1, prw))
                                frame_y = int((cy - pry) * frame_h / max(1, prh))
                                frame_x = max(0, min(frame_w - 1, frame_x))
                                frame_y = max(0, min(frame_h - 1, frame_y))
                                return (frame_x, frame_y)
                        main_rect = self.multi_panel_content_rects.get(self.multi_main_role)
                        if main_rect is None:
                            main_rect = self.multi_panel_rects.get(self.multi_main_role)
                        if main_rect is None:
                            return None
                        rx, ry, rw, rh = main_rect
                        if not (rx <= cx < rx + rw and ry <= cy < ry + rh):
                            return None
                        frame_h, frame_w = self.current_frame_for_snapshot.shape[:2]
                        frame_x = int((cx - rx) * frame_w / max(1, rw))
                        frame_y = int((cy - ry) * frame_h / max(1, rh))
                        frame_x = max(0, min(frame_w - 1, frame_x))
                        frame_y = max(0, min(frame_h - 1, frame_y))
                        return (frame_x, frame_y)

                    frame_h, frame_w = self.current_frame_for_snapshot.shape[:2]
                    frame_x = int(rel_x * frame_w / pix_w)
                    frame_y = int(rel_y * frame_h / pix_h)
                    return (frame_x, frame_y)

                # 鼠标按下：开始框选或设置位置
                if event.type() == QEvent.MouseButtonPress and event.button() == Qt.LeftButton:
                    pos = event.pos()

                    # 四机位拼接模式：点击小窗切换主画面
                    if self.source == "multi_roles":
                        clicked_role = pick_multi_role_at_pos(pos)
                        if clicked_role is not None and clicked_role != self.multi_main_role:
                            self.multi_main_role = clicked_role
                            self.multi_annotated_main_frame = None
                            role_name = self.get_role_display_name(clicked_role)
                            self.update_status(f"主画面已切换到：{role_name}", 2000)
                            self.render_multi_view(self.multi_last_frames if self.multi_last_frames else {})
                            return True

                    mapped = map_pos_to_frame(pos)
                    if mapped is None:
                        return False
                    fx, fy = mapped

                    # 距离测定模式：记录两个点并计算实际距离（cm）
                    if getattr(self, 'measuring_distance', False):
                        try:
                            if not hasattr(self, 'measure_points'):
                                self.measure_points = []
                            self.measure_points.append((fx, fy))
                            if len(self.measure_points) == 1:
                                self.update_status("距离测定：第1点已记录，请点击第2点。", 3000)
                            elif len(self.measure_points) == 2:
                                p0 = np.array(self.measure_points[0], dtype=float)
                                p1 = np.array(self.measure_points[1], dtype=float)
                                px_dist = float(np.linalg.norm(p1 - p0))
                                mm_per_px = getattr(self, 'mm_per_pixel', None)
                                if mm_per_px is None:
                                    raise ValueError("未找到标定比例 (mm_per_pixel)")
                                distance_m = (px_dist * float(mm_per_px)) / 1000.0
                                try:
                                    self.measure_result_display.setText(f"{distance_m:.3f} m")
                                except Exception:
                                    pass
                                self.update_status(f"测量完成: {distance_m:.3f} m", 5000)
                                # 结束测距模式并重置状态
                                self.measuring_distance = False
                                try:
                                    self.measureDistBtn.setChecked(False)
                                except Exception:
                                    pass
                                self.ui.videoDisplayLabel.setCursor(Qt.ArrowCursor)
                            return True
                        except Exception as e:
                            print(f"距离测定出错: {e}")
                            self.update_status(f"距离测定失败: {e}", 3000)
                            self.measuring_distance = False
                            try:
                                self.measureDistBtn.setChecked(False)
                            except Exception:
                                pass
                            self.ui.videoDisplayLabel.setCursor(Qt.ArrowCursor)
                            return True

                    # 标定模式下：记录两个点
                    if getattr(self, 'calibration_mode', False):
                        try:
                            if not hasattr(self, 'calib_points'):
                                self.calib_points = []
                            self.calib_points.append((fx, fy))
                            if len(self.calib_points) == 2:
                                p0 = np.array(self.calib_points[0], dtype=float)
                                p1 = np.array(self.calib_points[1], dtype=float)
                                self.calib_pixel_distance = float(np.linalg.norm(p1 - p0))
                                self.calib_pixel_display.setText(str(int(round(self.calib_pixel_distance))))
                                # 提示输入实际距离（mm）并点击完成
                                self.update_status("已测量像素间隔，请在实际距离处输入 cm 值后点击 '完成标定'。", 5000)
                                # remain in calibration mode until user clicks 完成或 取消
                            else:
                                self.update_status("标定点 1 已记录，请点击第二个点。", 3000)
                        except Exception as e:
                            print(f"标定记录点出错: {e}")
                        return True

                    # 如果处于框选模式，开始拖拽
                    if getattr(self, 'select_mode', False):
                        self.selecting = True
                        self.select_start = (fx, fy)
                        self.select_current = (fx, fy)
                        self.selection_rect = None
                        # 使用十字光标提醒
                        self.ui.videoDisplayLabel.setCursor(Qt.CrossCursor)
                        return True
                    else:
                        # 非框选模式：单击设置目标中心（只改变位置，不改变形状）
                        self.target_center = (fx, fy)
                        self.manual_target = True
                        try:
                            if hasattr(self, 'target_x_spin'):
                                self.target_x_spin.setValue(fx)
                                self.target_y_spin.setValue(fy)
                        except Exception:
                            pass
                        self.update_status(f"已通过点击设置目标位置: ({fx}, {fy})", 2000)
                        return True

                # 鼠标移动：更新拖拽矩形（仅在框选过程中）
                if event.type() == QEvent.MouseMove and getattr(self, 'selecting', False):
                    pos = event.pos()
                    mapped = map_pos_to_frame(pos)
                    if mapped is None:
                        return False
                    self.select_current = mapped
                    # 更新 selection_rect
                    x0 = min(self.select_start[0], self.select_current[0])
                    x1 = max(self.select_start[0], self.select_current[0])
                    y0 = min(self.select_start[1], self.select_current[1])
                    y1 = max(self.select_start[1], self.select_current[1])
                    self.selection_rect = (x0, y0, x1, y1)
                    return True

                # 鼠标释放：完成框选
                if event.type() == QEvent.MouseButtonRelease and event.button() == Qt.LeftButton and getattr(self, 'selecting', False):
                    pos = event.pos()
                    mapped = map_pos_to_frame(pos)
                    if mapped is None:
                        # 结束选择
                        self.selecting = False
                        self.select_start = None
                        self.select_current = None
                        self.selection_rect = None
                        self.ui.videoDisplayLabel.setCursor(Qt.ArrowCursor)
                        return False
                    self.select_current = mapped
                    x0 = min(self.select_start[0], self.select_current[0])
                    x1 = max(self.select_start[0], self.select_current[0])
                    y0 = min(self.select_start[1], self.select_current[1])
                    y1 = max(self.select_start[1], self.select_current[1])
                    self.selection_rect = (x0, y0, x1, y1)

                    # 生成基形：(四角点相对于中心)
                    pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
                    centroid = np.mean(pts, axis=0)
                    self.target_shape_base = pts - centroid
                    # 锁定形状，设置目标中心为所选区域中心
                    self.shape_locked = True
                    self.target_center = (int(centroid[0]), int(centroid[1]))
                    self.manual_target = True
                    # 结束框选状态
                    self.selecting = False
                    self.select_mode = False
                    self.selectAreaBtn.setChecked(False)
                    self.selectAreaBtn.setText("框选目标范围")
                    self.ui.videoDisplayLabel.setCursor(Qt.ArrowCursor)
                    self.update_status(f"已完成框选，目标形状已锁定。中心: ({int(centroid[0])}, {int(centroid[1])})", 3000)
                    return True
            except Exception as e:
                print(f"处理点击/拖拽出错: {e}")
                return False

        return super().eventFilter(source, event)

    def set_target_from_inputs(self):
        try:
            # 如果手动输入控件被移除，提示用户使用画面点击设置目标
            if not hasattr(self, 'target_x_spin'):
                QMessageBox.information(self, "提示", "已移除手动输入控件。请在画面上点击以设置目标位置。")
                return
            x = int(self.target_x_spin.value())
            y = int(self.target_y_spin.value())
            self.target_center = (x, y)
            self.manual_target = True
            # 更新框半宽/半高（如果控件存在）
            try:
                if hasattr(self, 'box_width_spin'):
                    self.box_half_w = int(self.box_width_spin.value())
                if hasattr(self, 'box_height_spin'):
                    self.box_half_h = int(self.box_height_spin.value())
            except Exception:
                pass
            self.update_status(f"已通过输入设置目标: ({x}, {y}), 框宽: {self.box_half_w}, 框高: {self.box_half_h}", 3000)
        except Exception as e:
            QMessageBox.warning(self, "设置失败", f"无法设置目标: {e}")

    def toggle_select_mode(self):
        # 切换框选模式：按下进入框选，按下再次退出（如果正在框选则取消）
        if getattr(self, 'select_mode', False):
            # 退出框选模式
            self.select_mode = False
            self.selecting = False
            self.select_start = None
            self.select_current = None
            self.selection_rect = None
            self.ui.videoDisplayLabel.setCursor(Qt.ArrowCursor)
            self.selectAreaBtn.setText("框选目标范围")
            self.selectAreaBtn.setChecked(False)
            self.update_status("已退出框选模式。", 2000)
        else:
            # 进入框选模式
            self.select_mode = True
            self.selecting = False
            self.select_start = None
            self.select_current = None
            self.selection_rect = None
            self.ui.videoDisplayLabel.setCursor(Qt.CrossCursor)
            self.selectAreaBtn.setText("取消框选")
            self.selectAreaBtn.setChecked(True)
            self.update_status("已进入框选模式：在视频上拖动以框选目标形状。", 4000)

    def clear_manual_target(self):
        self.target_center = None
        self.manual_target = False
        # 清除初始对齐误差，使下一次设置目标时重新初始化
        self.initial_alignment_error = None
        self.update_status("已清除手动目标，恢复使用画面中心作为目标", 3000)

    def toggle_calibration_mode(self):
        # 切换标定模式
        if getattr(self, 'calibration_mode', False):
            # 退出标定模式
            self.calibration_mode = False
            self.calib_points = []
            self.calib_pixel_distance = None
            self.calib_pixel_display.setText("")
            self.calibBtn.setChecked(False)
            self.ui.videoDisplayLabel.setCursor(Qt.ArrowCursor)
            self.update_status("已退出标定模式。", 2000)
        else:
            # 进入标定模式（等待两次点击）
            self.calibration_mode = True
            self.calib_points = []
            self.calib_pixel_distance = None
            self.calib_pixel_display.setText("")
            self.calibBtn.setChecked(True)
            self.ui.videoDisplayLabel.setCursor(Qt.CrossCursor)
            self.update_status("已进入标定模式：请在图像上点击两个点以测量像素间隔。", 5000)

    def toggle_measure_mode(self, checked):
        # 切换距离测定模式：需要已标定
        if checked:
            if not getattr(self, 'calibrated', False) or getattr(self, 'mm_per_pixel', None) is None:
                QMessageBox.warning(self, "无法测量", "请先完成标定（输入实际距离并点击 '完成标定'）。")
                self.measureDistBtn.setChecked(False)
                return
            self.measuring_distance = True
            self.measure_points = []
            self.ui.videoDisplayLabel.setCursor(Qt.CrossCursor)
            self.update_status("距离测定：请在图像上依次点击两个点。", 5000)
        else:
            self.measuring_distance = False
            self.measure_points = []
            self.ui.videoDisplayLabel.setCursor(Qt.ArrowCursor)
            self.update_status("已取消距离测定。", 2000)

    def cancel_calibration(self):
        # 取消当前标定过程
        self.calibration_mode = False
        self.calib_points = []
        self.calib_pixel_distance = None
        self.calib_pixel_display.setText("")
        self.calibBtn.setChecked(False)
        self.ui.videoDisplayLabel.setCursor(Qt.ArrowCursor)
        self.update_status("已取消标定。")

    def finish_calibration(self):
        # 完成标定：需要已测量像素数和输入实际距离（mm）
        try:
            if getattr(self, 'calib_pixel_distance', None) is None or self.calib_pixel_distance <= 0:
                QMessageBox.warning(self, "标定失败", "请先在图像上点击两个点以测量像素间隔。")
                return
            # 现在输入为 cm，转换为 mm 用于内部计算
            actual_cm = float(self.calib_mm_input.value())
            if actual_cm <= 0:
                QMessageBox.warning(self, "标定失败", "请输入有效的实际距离（> 0 cm）。")
                return
            actual_mm = actual_cm * 10.0
            self.mm_per_pixel = actual_mm / float(self.calib_pixel_distance)
            self.calibrated = True
            # 完成后清除用于绘制的点/连线，使屏幕上不再显示标定点与连线
            self.calib_points = []
            # 保留 calib_pixel_distance 以便在侧边显示或记录，但不再绘制
            self.calibration_mode = False
            self.calibBtn.setChecked(False)
            self.ui.videoDisplayLabel.setCursor(Qt.ArrowCursor)
            # 标定阶段显示实际距离用厘米；标定后显示比例用米/px
            actual_cm = actual_mm / 10.0
            m_per_pixel = float(self.mm_per_pixel) / 1000.0
            self.update_status(f"标定完成：{self.calib_pixel_distance:.1f} px = {actual_cm:.3f} cm，比例 {m_per_pixel:.6f} m/px", 5000)
        except Exception as e:
            QMessageBox.critical(self, "标定失败", f"标定过程出现错误: {e}")


    #------------------------------------------------------------------


    #------------------------------ 打开图片/视频/回放 ------------------------------

    def open_image_file(self):
        self.stop_all_streams()
        file_path, _ = QFileDialog.getOpenFileName(
            self, "打开图片", "", "图片文件 (*.jpg *.jpeg *.png *.bmp)"
        )
        if not file_path:
            return
        image = tools.img_cvread(file_path)
        if image is None:
            QMessageBox.critical(self, "错误", "无法读取图片文件。")
            return

        self.current_frame_for_snapshot = image.copy()
        self.original_image_frame = image.copy()
        self.source = "image_file"
        self.update_display_frame(self.original_image_frame)
        msg = f"图片 '{os.path.basename(file_path)}' 已加载。"
        print(msg)
        self.update_status(msg)

    def open_video_file(self):
        self.stop_all_streams()
        file_path, _ = QFileDialog.getOpenFileName(
            self, "打开视频", "", "视频文件 (*.mp4 *.avi *.mov)"
        )
        if not file_path:
            return
        self.update_status(f"正在打开视频: {os.path.basename(file_path)}...")
        self.start_stream(f"file_{file_path}")

    def playback_recorded_video(self):
        self.stop_all_streams()
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择回放视频", Config.recordings_path, "视频文件 (*.mp4 *.avi)"
        )
        if not file_path:
            return
        self.update_status(f"正在回放视频: {os.path.basename(file_path)}...")
        self.start_stream(f"file_{file_path}")

    #------------------------------------------------------------------


    #------------------------------ 录制/拍照 ------------------------------

    def toggle_recording(self, checked):
        if checked:
            if self.current_frame_for_snapshot is None:
                QMessageBox.warning(self, "无法录制", "请先启动一个视频源！")
                self.ui.recordBtn.setChecked(False)
                return

            self.is_recording = True
            self.ui.recordBtn.setText("📹 停止录制")

            h, w, _ = self.current_frame_for_snapshot.shape
            fps = 30.0
            if self.cap and self.cap.isOpened():
                fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            filename = f"recording_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
            save_path = os.path.join(Config.recordings_path, filename)

            try:
                self.video_writer = cv2.VideoWriter(save_path, fourcc, fps, (w, h))
                if not self.video_writer.isOpened():
                    raise IOError("无法创建视频文件")
                self.update_status(f"开始录制到: {save_path}")
                print(f"开始录制到: {save_path}")
            except Exception as e:
                QMessageBox.critical(self, "录制失败", f"创建录像文件出错: {e}")
                self.update_status(f"录制失败: {e}")
                self.ui.recordBtn.setChecked(False)
        else:
            self.is_recording = False
            self.ui.recordBtn.setText("📹 开始录制")
            if self.video_writer:
                self.video_writer.release()
                self.video_writer = None
            msg = f"录制完成，视频已保存到 {Config.recordings_path} 文件夹。"
            QMessageBox.information(self, "录制完成", msg)
            self.update_status(msg, 5000)

    def take_snapshot(self):
        if self.current_frame_for_snapshot is None:
            QMessageBox.warning(self, "提示", "没有活动的视频流或图片，无法拍照。")
            return

        frame_to_save = self.current_frame_for_snapshot.copy()
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.8
        font_thickness = 2
        text_color = (0, 255, 0)

        (text_width, _), _ = cv2.getTextSize(
            timestamp, font, font_scale, font_thickness
        )
        position = (
            frame_to_save.shape[1] - text_width - 10,
            frame_to_save.shape[0] - 10,
        )
        cv2.putText(
            frame_to_save,
            timestamp,
            position,
            font,
            font_scale,
            text_color,
            font_thickness,
            cv2.LINE_AA,
        )

        filename = f"snapshot_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
        save_path = os.path.join(Config.snapshot_path, filename)

        try:
            is_success, buffer = cv2.imencode(".jpg", frame_to_save)
            if is_success:
                with open(save_path, "wb") as f:
                    f.write(buffer)
                self.snapshot_paths.append(save_path)
                self.snapshot_display_index = max(0, len(self.snapshot_paths) - 2)
                self.update_snapshot_display()
                self.update_status(f"照片已保存: {filename}", 3000)

                # 额外：若存在目标形状或 YOLO 结果，则同时保存裁剪图
                try:
                    crop_saved = False
                    crop_pad = 8
                    # 优先使用原始未缩放帧进行裁剪（如果可用），以避免显示缩放导致坐标不匹配
                    if getattr(self, 'original_image_frame', None) is not None:
                        src_frame = self.original_image_frame.copy()
                    else:
                        src_frame = frame_to_save

                    src_h, src_w = src_frame.shape[:2]

                    # 优先使用已锁定的 target_shape（注意可能需要按比例映射到 src_frame）
                    if getattr(self, 'target_shape', None) is not None:
                        try:
                            pts = np.array(self.target_shape, dtype=float)
                            if getattr(self, '_last_target_frame_size', None) is not None:
                                last_w, last_h = self._last_target_frame_size
                                if last_w > 0 and last_h > 0 and (last_w != src_w or last_h != src_h):
                                    sx = float(src_w) / float(last_w)
                                    sy = float(src_h) / float(last_h)
                                    pts[:, 0] = pts[:, 0] * sx
                                    pts[:, 1] = pts[:, 1] * sy
                            pts = pts.astype(int)
                            x0 = max(0, int(np.min(pts[:, 0])) - crop_pad)
                            y0 = max(0, int(np.min(pts[:, 1])) - crop_pad)
                            x1 = min(src_w - 1, int(np.max(pts[:, 0])) + crop_pad)
                            y1 = min(src_h - 1, int(np.max(pts[:, 1])) + crop_pad)
                            if x1 > x0 and y1 > y0:
                                crop = src_frame[y0:y1, x0:x1]
                                crop_name = f"snapshot_crop_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
                                crop_path = os.path.join(Config.snapshot_path, crop_name)
                                ok, buf2 = cv2.imencode('.jpg', crop)
                                if ok:
                                    with open(crop_path, 'wb') as f2:
                                        f2.write(buf2)
                                    crop_saved = True
                        except Exception:
                            pass

                    # 其次尝试使用 YOLO 的最佳框（坐标通常与当前帧一致）
                    if (not crop_saved) and hasattr(yolo_detector, 'last_best') and getattr(yolo_detector, 'last_best', None) is not None:
                        try:
                            b = yolo_detector.last_best
                            if len(b) >= 6:
                                bx1, by1, bx2, by2, conf, cls = b
                                # 如果 last_best 是基于不同分辨率的帧，需要映射；我们尝试基于 current_frame_for_snapshot 的尺寸做保守映射
                                ref_frame = getattr(self, 'current_frame_for_snapshot', None)
                                if ref_frame is not None:
                                    ref_h, ref_w = ref_frame.shape[:2]
                                else:
                                    ref_w, ref_h = src_w, src_h
                                if ref_w > 0 and ref_h > 0 and (ref_w != src_w or ref_h != src_h):
                                    sx = float(src_w) / float(ref_w)
                                    sy = float(src_h) / float(ref_h)
                                    x1 = max(0, int(bx1 * sx) - crop_pad)
                                    y1 = max(0, int(by1 * sy) - crop_pad)
                                    x2 = min(src_w - 1, int(bx2 * sx) + crop_pad)
                                    y2 = min(src_h - 1, int(by2 * sy) + crop_pad)
                                else:
                                    x1 = max(0, int(bx1) - crop_pad)
                                    y1 = max(0, int(by1) - crop_pad)
                                    x2 = min(src_w - 1, int(bx2) + crop_pad)
                                    y2 = min(src_h - 1, int(by2) + crop_pad)

                                if x2 > x1 and y2 > y1:
                                    crop = src_frame[y1:y2, x1:x2]
                                    crop_name = f"snapshot_crop_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
                                    crop_path = os.path.join(Config.snapshot_path, crop_name)
                                    ok, buf2 = cv2.imencode('.jpg', crop)
                                    if ok:
                                        with open(crop_path, 'wb') as f2:
                                            f2.write(buf2)
                                        crop_saved = True
                        except Exception:
                            pass
                except Exception:
                    pass
            else:
                raise IOError("cv2.imencode 失败")
        except Exception as e:
            QMessageBox.critical(self, "保存失败", f"保存照片出错: {e}")
            self.update_status(f"照片保存失败: {e}", 3000)

    #------------------------------------------------------------------


    #------------------------------ YOLO推理（按钮触发） ------------------------------
    def run_yolo_detection_now(self):
        """对当前帧运行 YOLO 检测并在界面上显示检测框（覆盖当前帧预览）。"""
        if self.current_frame_for_snapshot is None:
            QMessageBox.warning(self, "提示", "没有活动的视频流或图片，无法运行检测。")
            return

        frame = self.current_frame_for_snapshot.copy()
        try:
            # 确保检测器运行并更新 last_boxes
            _ = yolo_detector.detect(frame)
        except Exception as e:
            QMessageBox.critical(self, "YOLO 错误", f"检测失败: {e}")
            return

        # 在副本上绘制检测结果
        try:
            boxes = getattr(yolo_detector, 'last_boxes', []) or []
            for b in boxes:
                if len(b) >= 6:
                    x1, y1, x2, y2, conf, cls = b
                elif len(b) >= 5:
                    x1, y1, x2, y2, conf = b
                    cls = 0
                else:
                    continue
                x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
                color = (255, 0, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, lineType=cv2.LINE_AA)
                label = f"cls:{int(cls)} {float(conf):.2f}"
                ty = y1 - 8 if y1 - 8 > 10 else y1 + 18
                cv2.putText(frame, label, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
        except Exception:
            pass

        # 设置为当前预览帧并刷新显示
        try:
            self.current_frame_for_snapshot = frame
            self.original_image_frame = frame
            self.update_display_frame(frame)
            self.update_status("YOLO 检测完成。", 3000)
        except Exception as e:
            QMessageBox.warning(self, "显示失败", f"检测结果无法显示: {e}")

    def remember_current_target_template(self):
        """记忆当前视场下正确目标的形状特征模板。"""
        if self.current_frame_for_snapshot is None:
            QMessageBox.warning(self, "提示", "当前没有可用于记忆的画面。")
            return

        frame = self.current_frame_for_snapshot.copy()
        active_role = self.get_active_processing_role()
        mod = _role_detect_modules.get(active_role, detect_top)

        if not hasattr(mod, "capture_target_template"):
            QMessageBox.information(self, "提示", f"当前视场({active_role})暂不支持模板记忆。")
            return

        try:
            # 优先使用非 YOLO 特征记忆黑色矩形模板；失败再按当前开关重试。
            ok, msg = mod.capture_target_template(frame, yolo_enabled=False)
            if not ok:
                ok, msg = mod.capture_target_template(frame, yolo_enabled=self.yolo_enabled)
            if ok:
                self.update_status(f"[{active_role}] {msg}", 5000)
            else:
                self.update_status(f"[{active_role}] 模板记忆失败: {msg}", 5000)
        except Exception as e:
            QMessageBox.warning(self, "提示", f"记忆模板失败: {e}")

    def save_yolo_detection(self):
        """将当前帧（若已检测则包含检测框）保存到 detected_results 文件夹。"""
        if self.current_frame_for_snapshot is None:
            QMessageBox.warning(self, "提示", "没有活动的视频流或图片，无法保存检测结果。")
            return

        save_dir = os.path.join(os.getcwd(), "detected_results")
        os.makedirs(save_dir, exist_ok=True)

        frame = self.current_frame_for_snapshot.copy()
        # 若 last_boxes 可用且尚未绘制，则再绘制一次以保证保存为可视化结果
        try:
            boxes = getattr(yolo_detector, 'last_boxes', []) or []
            for b in boxes:
                if len(b) >= 6:
                    x1, y1, x2, y2, conf, cls = b
                elif len(b) >= 5:
                    x1, y1, x2, y2, conf = b
                    cls = 0
                else:
                    continue
                x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
                color = (255, 0, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, lineType=cv2.LINE_AA)
                label = f"cls:{int(cls)} {float(conf):.2f}"
                ty = y1 - 8 if y1 - 8 > 10 else y1 + 18
                cv2.putText(frame, label, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
        except Exception:
            pass

        filename = f"detection_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
        save_path = os.path.join(save_dir, filename)
        try:
            is_success, buffer = cv2.imencode('.jpg', frame)
            if is_success:
                with open(save_path, 'wb') as f:
                    f.write(buffer)
                QMessageBox.information(self, "保存成功", f"已保存检测结果: {save_path}")
                self.update_status(f"检测结果已保存: {filename}", 3000)

                # 额外：将每个检测框裁剪并保存到 detected_results/crops
                try:
                    crops_dir = os.path.join(save_dir, 'crops')
                    os.makedirs(crops_dir, exist_ok=True)
                    # 优先使用原始帧，避免显示缩放导致坐标不匹配
                    if getattr(self, 'original_image_frame', None) is not None:
                        frame_src = self.original_image_frame.copy()
                    else:
                        frame_src = self.current_frame_for_snapshot.copy() if getattr(self, 'current_frame_for_snapshot', None) is not None else frame
                    pad = 8
                    idx = 0
                    ref_frame = getattr(self, 'current_frame_for_snapshot', None)
                    if ref_frame is not None:
                        ref_h, ref_w = ref_frame.shape[:2]
                    else:
                        ref_w, ref_h = frame_src.shape[1], frame_src.shape[0]

                    src_h, src_w = frame_src.shape[:2]

                    for b in boxes:
                        if len(b) >= 6:
                            bx1, by1, bx2, by2, conf, cls = b
                        elif len(b) >= 5:
                            bx1, by1, bx2, by2, conf = b
                            cls = 0
                        else:
                            continue

                        # 若检测框基于不同尺寸的帧（ref != src），做比例映射
                        if ref_w > 0 and ref_h > 0 and (ref_w != src_w or ref_h != src_h):
                            sx = float(src_w) / float(ref_w)
                            sy = float(src_h) / float(ref_h)
                            x1c = max(0, int(bx1 * sx) - pad)
                            y1c = max(0, int(by1 * sy) - pad)
                            x2c = min(src_w - 1, int(bx2 * sx) + pad)
                            y2c = min(src_h - 1, int(by2 * sy) + pad)
                        else:
                            x1c = max(0, int(bx1) - pad)
                            y1c = max(0, int(by1) - pad)
                            x2c = min(src_w - 1, int(bx2) + pad)
                            y2c = min(src_h - 1, int(by2) + pad)

                        if x2c > x1c and y2c > y1c:
                            crop = frame_src[y1c:y2c, x1c:x2c]
                            crop_name = f"crop_{time.strftime('%Y%m%d_%H%M%S')}_{idx}.jpg"
                            crop_path = os.path.join(crops_dir, crop_name)
                            ok, buf = cv2.imencode('.jpg', crop)
                            if ok:
                                with open(crop_path, 'wb') as cf:
                                    cf.write(buf)
                        idx += 1
                except Exception:
                    pass
            else:
                raise IOError('cv2.imencode 失败')
        except Exception as e:
            QMessageBox.critical(self, "保存失败", f"保存检测结果出错: {e}")

    #------------------------------------------------------------------


    #------------------------------ 快照缩略图 ------------------------------

    def show_previous_snapshots(self):
        if self.snapshot_display_index > 0:
            self.snapshot_display_index = max(0, self.snapshot_display_index - 2)
            self.update_snapshot_display()

    def show_next_snapshots(self):
        if self.snapshot_display_index + 2 < len(self.snapshot_paths):
            self.snapshot_display_index += 2
            self.update_snapshot_display()

    def update_snapshot_display(self):
        paths_to_show = self.snapshot_paths[
            self.snapshot_display_index : self.snapshot_display_index + 2
        ]
        for i, label in enumerate(self.ui.snapshotLabels):
            if i < len(paths_to_show):
                path = paths_to_show[i]
                if os.path.exists(path):
                    try:
                        cv_img = cv2.imread(path)
                        if cv_img is None:
                            raise IOError(f"OpenCV 无法读取图片: {path}")
                        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
                        h, w, ch = rgb_image.shape
                        q_image = QImage(rgb_image.data, w, h, ch * w, QImage.Format_RGB888)
                        pixmap = QPixmap.fromImage(q_image)
                        if not pixmap.isNull():
                            # 缩小快照显示尺寸，避免右侧提示区域过于拥挤
                            thumb_size = QSize(140, 90)
                            label.setFixedSize(thumb_size)
                            scaled_pixmap = pixmap.scaled(
                                thumb_size,
                                Qt.KeepAspectRatio,
                                Qt.SmoothTransformation,
                            )
                            label.setPixmap(scaled_pixmap)
                        else:
                            label.setText("转换失败")
                    except Exception as e:
                        print(f"更新快照时出错: {e}")
                        label.setText("加载错误")
                else:
                    label.clear()
                    label.setText("文件丢失")
            else:
                label.clear()
                label.setText("无照片")

        self.ui.prevSnapshotBtn.setEnabled(self.snapshot_display_index > 0)
        self.ui.nextSnapshotBtn.setEnabled(
            self.snapshot_display_index + 2 < len(self.snapshot_paths)
        )

    #------------------------------------------------------------------


    #------------------------------ 全屏/主题/窗口事件 ------------------------------

    def toggle_full_screen(self):
        if not self.is_video_fullscreen:
            self.is_video_fullscreen = True
            self.ui.fullScreenBtn.setText("📺 退出全屏")
            self.ui.topBarWidget.hide()
            self.ui.sidebarWidget.hide()
            self.ui.bottomControlBar.hide()
            self.ui.videoDisplayLabel.setParent(self.ui.centralWidget)
            self.ui.videoDisplayLabel.show()
            self.showFullScreen()
            self.exit_fullscreen_button.show()
            self.position_fullscreen_exit_button()
            self.update_status("已进入全屏模式。按 F11 或点击按钮退出。")
        else:
            self.is_video_fullscreen = False
            self.ui.fullScreenBtn.setText("📺 全屏显示")
            self.exit_fullscreen_button.hide()
            self.showMaximized()
            self.ui.videoDisplayLabel.setParent(self.ui.centralWidget)
            self.ui.contentLayout.insertWidget(0, self.ui.videoDisplayLabel, 65)
            self.ui.topBarWidget.show()
            self.ui.sidebarWidget.show()
            self.ui.bottomControlBar.show()
            self.update_status("已退出全屏模式。", 3000)

    def position_fullscreen_exit_button(self):
        if not self.exit_fullscreen_button.isVisible():
            return
        btn_size = self.exit_fullscreen_button.sizeHint()
        display_rect = self.ui.videoDisplayLabel.geometry()
        x_pos = display_rect.width() - btn_size.width() - 15
        y_pos = 15
        self.exit_fullscreen_button.move(x_pos, y_pos)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_F11:
            self.toggle_full_screen()
        else:
            super().keyPressEvent(event)

    def toggle_theme(self):
        if self.current_theme == "dark":
            self.load_stylesheet("light_style.qss")
            self.current_theme = "light"
        else:
            self.load_stylesheet("dark_style.qss")
            self.current_theme = "dark"
        msg = f"主题已切换为: {self.current_theme}"
        print(msg)
        self.update_status(msg, 3000)

    def change_speed(self, delta):
        """改变红框的每帧最大移动步长并在状态栏显示当前值。
        delta: +1 或 -1，变化步长为 0.1 像素/帧
        """
        # 使用浮点步长 0.1，限制速度在 0.1..50.0 之间
        step = 0.1
        new = max(0.1, min(50.0, float(self.max_step) + float(delta) * step))
        self.max_step = new
        self.update_status(f"移动速度 (像素/帧) 已设置为: {self.max_step:.1f}", 2000)

    def load_stylesheet(self, filename):
        try:
            style_path = filename if os.path.isabs(filename) else app_path(filename)
            with open(style_path, "r", encoding="utf-8") as f:
                self.setStyleSheet(f.read())
        except Exception as e:
            print(f"加载样式表 '{filename}' 失败: {e}")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.is_video_fullscreen:
            QTimer.singleShot(0, self.position_fullscreen_exit_button)
        QTimer.singleShot(50, self.update_snapshot_display)
        if self.source:
            if self.source == "multi_roles":
                if self.multi_last_frames:
                    QTimer.singleShot(50, lambda: self.render_multi_view(self.multi_last_frames))
                return
            if self.source == "image_file" and self.original_image_frame is not None:
                frame = self.original_image_frame
            else:
                frame = self.current_frame_for_snapshot
            if frame is not None:
                QTimer.singleShot(50, lambda: self.update_display_frame(frame))

    def closeEvent(self, event):
        print("正在关闭应用程序...")
        self.stop_all_streams()
        event.accept()


#------------------------------------------------------------------


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = MainWindow()
    win.showMaximized()
    sys.exit(app.exec_())
