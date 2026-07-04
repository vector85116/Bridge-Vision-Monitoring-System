# -*- coding: utf-8 -*-

from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtWidgets import QSizePolicy
# 确保 Qt 名称在所有运行环境中都可用（有时导入顺序或运行环境会导致 NameError）
try:
    from PyQt5.QtCore import Qt
except Exception:
    # 作为后备，直接从已导入的模块中获取
    Qt = QtCore.Qt

class Ui_MainWindow(object):
    def setupUi(self, MainWindow):
        MainWindow.setObjectName("MainWindow")
        MainWindow.resize(1440, 900)
        MainWindow.setWindowTitle("预制梁吊装位置识别系统")

        self.centralWidget = QtWidgets.QWidget(MainWindow)
        self.centralWidget.setObjectName("centralWidget")
        self.mainLayout = QtWidgets.QVBoxLayout(self.centralWidget)
        self.mainLayout.setSpacing(10)
        self.mainLayout.setContentsMargins(10, 10, 10, 10)

        # ---------- 顶部：校徽 + 标题 ----------
        self.topBarWidget = QtWidgets.QWidget(self.centralWidget)
        self.topBarWidget.setObjectName("topBarWidget")
        self.topBarLayout = QtWidgets.QHBoxLayout(self.topBarWidget)
        self.topBarLayout.setContentsMargins(10, 5, 10, 10)

        # 左侧两个 logo
        self.leftLogoContainer = QtWidgets.QWidget(self.topBarWidget)
        leftLogoLayout = QtWidgets.QHBoxLayout(self.leftLogoContainer)
        leftLogoLayout.setContentsMargins(0, 0, 0, 0)
        leftLogoLayout.setSpacing(15)

        self.logoLabel = QtWidgets.QLabel(self.leftLogoContainer)
        self.logoLabel.setObjectName("logoLabel")
        logo1_width, logo1_height = 180, 50
        self.logoLabel.setFixedSize(QtCore.QSize(logo1_width, logo1_height))
        self.logoLabel.setScaledContents(True)
        leftLogoLayout.addWidget(self.logoLabel)

        self.logoLabel2 = QtWidgets.QLabel(self.leftLogoContainer)
        self.logoLabel2.setObjectName("logoLabel2")
        logo2_width, logo2_height = 180, 50
        self.logoLabel2.setFixedSize(QtCore.QSize(logo2_width, logo2_height))
        self.logoLabel2.setScaledContents(True)
        leftLogoLayout.addWidget(self.logoLabel2)

        self.topBarLayout.addWidget(self.leftLogoContainer)
        self.topBarLayout.addStretch(1)

        # 中间标题
        self.titleLabel = QtWidgets.QLabel("预制梁吊装位置识别系统", self.topBarWidget)
        self.titleLabel.setObjectName("titleLabel")
        self.titleLabel.setAlignment(QtCore.Qt.AlignCenter)
        self.topBarLayout.addWidget(self.titleLabel)
        self.topBarLayout.addStretch(1)

        # 右侧占位（和左边 logo 一样宽，让标题居中）
        self.rightPlaceholderContainer = QtWidgets.QWidget(self.topBarWidget)
        rightPlaceholderLayout = QtWidgets.QHBoxLayout(self.rightPlaceholderContainer)
        rightPlaceholderLayout.setContentsMargins(0, 0, 0, 0)
        rightPlaceholderLayout.setSpacing(15)
        placeholder1 = QtWidgets.QWidget(self.rightPlaceholderContainer)
        placeholder1.setFixedSize(QtCore.QSize(logo1_width, logo1_height))
        rightPlaceholderLayout.addWidget(placeholder1)
        placeholder2 = QtWidgets.QWidget(self.rightPlaceholderContainer)
        placeholder2.setFixedSize(QtCore.QSize(logo2_width, logo2_height))
        rightPlaceholderLayout.addWidget(placeholder2)
        self.topBarLayout.addWidget(self.rightPlaceholderContainer)

        self.mainLayout.addWidget(self.topBarWidget)

        # ---------- 中间内容：左视频 + 右侧栏 ----------
        self.contentLayout = QtWidgets.QHBoxLayout()
        self.contentLayout.setSpacing(10)

        # 左侧视频显示
        self.videoDisplayLabel = QtWidgets.QLabel(self.centralWidget)
        self.videoDisplayLabel.setObjectName("videoDisplayLabel")
        self.videoDisplayLabel.setAlignment(QtCore.Qt.AlignCenter)
        self.videoDisplayLabel.setSizePolicy(QtWidgets.QSizePolicy.Expanding,
                                             QtWidgets.QSizePolicy.Expanding)
        self.videoDisplayLabel.setMinimumSize(QtCore.QSize(640, 480))
        self.contentLayout.addWidget(self.videoDisplayLabel, 65)

        # 右侧栏
        self.sidebarWidget = QtWidgets.QWidget(self.centralWidget)
        self.sidebarLayout = QtWidgets.QVBoxLayout(self.sidebarWidget)
        self.sidebarLayout.setContentsMargins(0, 0, 0, 0)
        self.sidebarLayout.setSpacing(10)

        # ---- 位置信息 ----
        self.positionGroupBox = QtWidgets.QGroupBox("位置信息", self.sidebarWidget)
        self.positionGroupBox.setObjectName("positionGroupBox")
        self.positionLayout = QtWidgets.QFormLayout(self.positionGroupBox)
        self.positionLayout.setSpacing(10)

        self.targetPointTitleLabel = QtWidgets.QLabel("目标点坐标:", self.positionGroupBox)
        self.targetPointLabel = QtWidgets.QLabel("(x, y) 未设置", self.positionGroupBox)
        self.positionLayout.addRow(self.targetPointTitleLabel, self.targetPointLabel)

        self.currentPointTitleLabel = QtWidgets.QLabel("当前位置坐标:", self.positionGroupBox)
        self.currentPointLabel = QtWidgets.QLabel("(x, y) 未检测", self.positionGroupBox)
        self.positionLayout.addRow(self.currentPointTitleLabel, self.currentPointLabel)

        self.moveDirectionTitleLabel = QtWidgets.QLabel("移动方向建议:", self.positionGroupBox)
        self.moveDirectionLabel = QtWidgets.QLabel("暂无", self.positionGroupBox)
        self.moveDirectionLabel.setWordWrap(True)
        self.positionLayout.addRow(self.moveDirectionTitleLabel, self.moveDirectionLabel)

                # 调大“位置信息”区域的字体，让文字更清晰
        title_font = QtGui.QFont()
        title_font.setPointSize(30)     # 标题字号（可根据需要再调大一点）
        title_font.setBold(True)

        value_font = QtGui.QFont()
        value_font.setPointSize(30)     # 内容字号

        # 标题：目标点坐标 / 当前位置坐标 / 移动方向建议
        for label in (
            self.targetPointTitleLabel,
            self.currentPointTitleLabel,
            self.moveDirectionTitleLabel,
        ):
            label.setFont(title_font)

        # 内容：(x, y) 未设置 / (x, y) 未检测 / 暂无
        for label in (
            self.targetPointLabel,
            self.currentPointLabel,
            self.moveDirectionLabel,
        ):
            label.setFont(value_font)

        # ui_modern_qt.py（在 setupUi 中，将下面代码插入到 moveDirectionLabel 行之后）
        self.toleranceSlider = QtWidgets.QSlider(QtCore.Qt.Horizontal, self.positionGroupBox)
        self.toleranceSlider.setRange(5, 50)             # 滑块取值范围 5–50 像素
        self.toleranceSlider.setValue(10)                # 默认值（可根据需要调整）
        self.positionLayout.addRow("对齐容差 (像素):", self.toleranceSlider)

        self.alignmentProgressBar = QtWidgets.QProgressBar(self.positionGroupBox)
        self.alignmentProgressBar.setRange(0, 100)       # 进度条范围 0–100%
        self.alignmentProgressBar.setValue(0)            # 初始进度为 0%
        self.positionLayout.addRow("对齐程度:", self.alignmentProgressBar)

        self.sidebarLayout.addWidget(self.positionGroupBox)

        # ---- 拍摄照片 ----
        self.snapshotsGroupBox = QtWidgets.QGroupBox("拍摄照片", self.sidebarWidget)
        self.snapshotsGroupBox.setObjectName("snapshotsGroupBox")
        self.snapshotsLayout = QtWidgets.QHBoxLayout(self.snapshotsGroupBox)

        self.prevSnapshotBtn = QtWidgets.QPushButton("◀", self.snapshotsGroupBox)
        self.prevSnapshotBtn.setObjectName("prevSnapshotBtn")
        self.prevSnapshotBtn.setFixedWidth(30)
        self.snapshotsLayout.addWidget(self.prevSnapshotBtn)

        self.snapshotLabels = []
        for i in range(2):
            label = QtWidgets.QLabel(self.snapshotsGroupBox)
            label.setObjectName(f"snapshotLabel_{i + 1}")
            label.setAlignment(QtCore.Qt.AlignCenter)
            label.setFrameShape(QtWidgets.QFrame.StyledPanel)
            label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
            label.setMinimumHeight(200)
            self.snapshotsLayout.addWidget(label)
            self.snapshotLabels.append(label)

        self.nextSnapshotBtn = QtWidgets.QPushButton("▶", self.snapshotsGroupBox)
        self.nextSnapshotBtn.setObjectName("nextSnapshotBtn")
        self.nextSnapshotBtn.setFixedWidth(30)
        self.snapshotsLayout.addWidget(self.nextSnapshotBtn)

        self.sidebarLayout.addWidget(self.snapshotsGroupBox)
        self.sidebarLayout.addStretch()
        # ---- YOLO 检测开关 ----
        self.yoloEnableCheckbox = QtWidgets.QCheckBox("启用YOLO检测", self.sidebarWidget)
        self.yoloEnableCheckbox.setChecked(False)
        self.sidebarLayout.addWidget(self.yoloEnableCheckbox)
        self.contentLayout.addWidget(self.sidebarWidget, 35)

        self.mainLayout.addLayout(self.contentLayout, 1)

        # ---------- 底部控制栏 ----------
        self.bottomControlBar = QtWidgets.QWidget(self.centralWidget)
        self.bottomControlBar.setObjectName("bottomControlBar")
        self.bottomControlBar.setSizePolicy(QtWidgets.QSizePolicy.Preferred,
                                            QtWidgets.QSizePolicy.Maximum)
        self.bottomLayout = QtWidgets.QHBoxLayout(self.bottomControlBar)
        self.bottomLayout.setContentsMargins(0, 5, 0, 0)

        # 左：视频源
        self.bottomLayout.addWidget(QtWidgets.QLabel("视频源:"))
        self.sourceComboBox = QtWidgets.QComboBox(self.bottomControlBar)
        self.sourceComboBox.setMinimumWidth(200)
        self.bottomLayout.addWidget(self.sourceComboBox)
        self.closeStreamBtn = QtWidgets.QPushButton("❌ 关闭视频", self.bottomControlBar)
        self.closeStreamBtn.setObjectName("closeStreamBtn")
        self.bottomLayout.addWidget(self.closeStreamBtn)
        self.bottomLayout.addSpacing(20)

        # 中：录像 / 拍照 / 全屏   （已经删除“🔬 辅助诊疗”按钮）
        self.recordBtn = QtWidgets.QPushButton("📹 开始录制", self.bottomControlBar)
        self.recordBtn.setCheckable(True)
        self.snapshotBtn = QtWidgets.QPushButton("📸 开始拍照", self.bottomControlBar)
        self.fullScreenBtn = QtWidgets.QPushButton("📺 全屏显示", self.bottomControlBar)
        self.fullScreenBtn.setObjectName("fullScreenBtn")

        self.bottomLayout.addWidget(self.recordBtn)
        self.bottomLayout.addWidget(self.snapshotBtn)
        self.bottomLayout.addWidget(self.fullScreenBtn)

        self.bottomLayout.addSpacing(10)

        # 中部：状态提示文本
        self.statusDisplayWidget = QtWidgets.QWidget(self.bottomControlBar)
        self.statusDisplayWidget.setObjectName("statusDisplayWidget")
        self.statusDisplayWidget.setMinimumWidth(350)
        statusLayout = QtWidgets.QHBoxLayout(self.statusDisplayWidget)
        statusLayout.setContentsMargins(10, 5, 10, 5)
        self.statusLabel = QtWidgets.QLabel("准备就绪", self.statusDisplayWidget)
        self.statusLabel.setObjectName("statusLabel")
        self.statusLabel.setAlignment(QtCore.Qt.AlignCenter)
        statusLayout.addWidget(self.statusLabel)
        self.bottomLayout.addWidget(self.statusDisplayWidget)

        # 右：打开文件 / 主题 / 退出
        self.bottomLayout.addStretch(1)
        self.openImageBtn = QtWidgets.QPushButton("🖼️ 打开图片", self.bottomControlBar)
        self.openVideoBtn = QtWidgets.QPushButton("🎞️ 打开视频", self.bottomControlBar)
        self.playbackBtn = QtWidgets.QPushButton("🔄 视频回放", self.bottomControlBar)
        self.themeBtn = QtWidgets.QPushButton("🎨 切换主题", self.bottomControlBar)
        self.exitBtn = QtWidgets.QPushButton("🚪 退出软件", self.bottomControlBar)
        self.exitBtn.setObjectName("exitBtn")

        self.bottomLayout.addWidget(self.openImageBtn)
        self.bottomLayout.addWidget(self.openVideoBtn)
        self.bottomLayout.addWidget(self.playbackBtn)
        self.bottomLayout.addWidget(self.themeBtn)
        self.bottomLayout.addWidget(self.exitBtn)

        self.mainLayout.addWidget(self.bottomControlBar)
        MainWindow.setCentralWidget(self.centralWidget)

        # 欢迎文本
        font = QtGui.QFont("Microsoft YaHei UI", 24)
        self.videoDisplayLabel.setFont(font)
        self.videoDisplayLabel.setText("预制梁吊装位置识别系统\n\n请在下方选择视频源或打开文件")

        QtCore.QMetaObject.connectSlotsByName(MainWindow)
