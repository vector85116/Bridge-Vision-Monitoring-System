# main_app_qt5.py 行范围说明

下面是 `main_app_qt5.py` 的主要分区及对应行号范围，便于快速定位与阅读。

- Lines 1-9: 文件头与 ultralytics 导入（编码与尝试导入 YOLO）
- Lines 10-44: YOLO 检测器类（`YoloDetector`）
- Lines 45-94: 全局检测器与早期导入 / Qt 插件路径调整（`yolo_detector` 实例化与环境修正）
- Lines 95-116: 基础配置类 `Config`（路径、默认相机角色、文件夹创建）
- Lines 117-130: 通用工具 `Tools`（兼容中文路径的读图）
- Lines 131-136: 分隔线
- Lines 137-178: 相机角色配置加载 `load_camera_role_config()`（读写 camera_roles.json）
- Lines 179-181: 分隔线
- Lines 182-283: 图像预处理与方形检测辅助函数（CLAHE、gamma、滤波、阈值与边缘预处理）
- Lines 284-316: `detect_squares()` 第一阶段：YOLO 优先检测
- Lines 317-359: `detect_squares()` 第二阶段：传统视觉回退（轮廓查找，contours/hierarchy 处理）
- Lines 360-366: `detect_squares()` 第三阶段：阈值法检测（使用预处理阈值图）
- Lines 367-382: `detect_squares()` 第四阶段：边缘法兜底（Canny + 形态学闭运算）
- Lines 383-425: `annotate_frame_with_detection()` （对单帧绘制 YOLO 框 / 轮廓 / 中心点）
- Lines 426-428: 分隔线
- Lines 429-658: 主窗口类开始：`MainWindow.__init__()`（状态初始化、UI 绑定与侧栏控件创建）
- Lines 659-669: 状态栏相关方法（`update_status()` / `clear_status_if_unchanged()`）
- Lines 670-672: 分隔线
- Lines 673-720: 顶部 logo / 图标 加载（`load_logo_and_icon()` / `make_white_background_transparent()`）
- Lines 721-723: 分隔线
- Lines 724-746: 全屏退出按钮初始化（`init_fullscreen_exit_button()`）
- Lines 747-749: 分隔线
- Lines 750-769: 信号连接（`connect_signals()`）
- Lines 770-772: 分隔线
- Lines 773-953: 视频源管理（`init_sources()`、`select_source()`、`start_stream()` 等；含 multi_roles 切换）
- Lines 954-956: 分隔线
- Lines 957-1148: 摄像头帧处理（`process_camera_video_frame()` 与 `process_multi_camera_frames()`；多画面拼接逻辑与 `render_multi_view()` 调用）
- Lines 1149-1201: 主识别流程开头：初始化与状态读取（`update_display_frame()` 开始）
- Lines 1202-1212: 主识别流程：执行识别（调用 `detect_squares()`，更新处理方法标签）
- Lines 1213-1231: 主识别流程：可视化 YOLO 结果（绘制最佳框与标签）
- Lines 1232-1255: 主识别流程：可视化轮廓与中心点（绘制外/内轮廓与黄色中心点）
- Lines 1256-1293: 主识别流程：识别结果驱动框体移动逻辑（检测->位置更新 / 平滑移动）
- Lines 1294-1431: 主识别流程：目标框绘制与叠加（目标形状、多边形、框选、标定点与测距点）
- Lines 1432-1994: 主识别流程：显示输出与侧栏同步（BGR->RGB, QPixmap, 右上建议文本与进度条更新；multi_roles 下的保存逻辑）
- Lines 1995-1997: 分隔线
- Lines 1998-2039: 打开图片/视频/回放（`open_image_file()` / `open_video_file()` / `playback_recorded_video()`）
- Lines 2040-2042: 分隔线
- Lines 2043-2131: 录制/拍照（`toggle_recording()` / `take_snapshot()`）
- Lines 2132-2134: 分隔线
- Lines 2135-2222: YOLO 推理（按钮触发）：`run_yolo_detection_now()` 与 `save_yolo_detection()`
- Lines 2223-2225: 分隔线
- Lines 2226-2280: 快照缩略图相关（`show_previous_snapshots()` / `show_next_snapshots()` / `update_snapshot_display()`）
- Lines 2281-2283: 分隔线
- Lines 2284-2376: 全屏/主题/窗口事件（`toggle_full_screen()`、`resizeEvent()`、`keyPressEvent()`、`toggle_theme()`、`change_speed()`、`load_stylesheet()`）
- Lines 2377-2384: 程序入口（`if __name__ == "__main__"`，启动 QApplication 并执行主循环）

如果你需要更细的逐行注释（例如把 `update_display_frame()` 按每 50 行细化解释），回复想要细化的函数名或行号区间，我会继续生成并追加到本文件。
