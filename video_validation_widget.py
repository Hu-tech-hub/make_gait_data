"""
video_validation_widget_new.py - 분리된 모듈을 사용하는 새로운 비디오 검증 위젯

이 모듈은 기능별로 분리된 모듈들을 통합하여 비디오 검증 기능을 제공합니다.

Author: Assistant
Date: 2025-06-14
"""

# MediaPipe 임포트 (PyQt5보다 먼저 import 필수!)
try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False

import os
import cv2
import time
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QLabel, QPushButton,
    QSlider, QCheckBox, QMessageBox
)
from PyQt5.QtCore import QTimer, Qt

# 분리된 모듈들 임포트
from session_manager import SessionManager
from video_player_core import VideoPlayerCore
from skeleton_analyzer import SkeletonAnalyzer
from gait_analyzer import GaitAnalyzer
from stride_analyzer import StrideAnalyzer
from ui_renderer import UIRenderer


class IntegratedVideoPlayer(VideoPlayerCore):
    """통합 비디오 플레이어 (분리된 모듈 사용)"""
    
    def __init__(self, session_manager):
        super().__init__(session_manager)
        
        # 분석기들 초기화
        try:
            self.skeleton_analyzer = SkeletonAnalyzer()
        except ImportError as e:
            print(f"Warning: skeleton_analyzer 모듈을 가져올 수 없습니다: {e}")
            self.skeleton_analyzer = None
        
        try:
            self.ui_renderer = UIRenderer()
        except ImportError as e:
            print(f"Warning: ui_renderer 모듈을 가져올 수 없습니다: {e}")
            self.ui_renderer = None
        
        # 시각화 옵션들
        self.show_joints = True
        self.show_support_labels = True
        self.show_gait_cycle = True
        self.show_stride_info = True
        self.show_advanced_stride = True
    
    @property
    def external_support_labels(self):
        """SessionManager의 external_support_labels에 접근"""
        return getattr(self.session_manager, 'external_support_labels', None)
    
    @property 
    def external_gait_data(self):
        """SessionManager의 external_gait_data에 접근"""
        return getattr(self.session_manager, 'external_gait_data', None)
    
    def process_frame(self, frame):
        """프레임 처리 및 시각화"""
        if frame is None:
            return None
        
        try:
            # 성능 최적화: 골격 감지는 매 프레임 실행으로 변경
            current_frame_num = getattr(self, 'current_frame', 0)
            # skip_heavy_processing 제거 - 골격은 항상 표시
            
            # 1. 패딩이 추가된 프레임 생성
            if self.ui_renderer:
                padded_frame = self.ui_renderer.create_padded_frame(frame)
                if padded_frame is None:
                    padded_frame = frame
            else:
                padded_frame = frame
            
            # 2. MediaPipe 골격 감지 (개선된 설정)
            pose_results = None
            joint_coords = None
            
            if self.skeleton_analyzer and hasattr(self.skeleton_analyzer, 'mp_pose'):
                with self.skeleton_analyzer.mp_pose.Pose(
                    static_image_mode=False,
                    model_complexity=1,  # 성능과 정확도 균형
                    enable_segmentation=False,
                    min_detection_confidence=0.5,  # 더 민감하게 감지
                    min_tracking_confidence=0.5,   # 더 부드러운 추적
                    smooth_landmarks=True
                ) as pose:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    pose_results = pose.process(frame_rgb)
                    
                    # 골격 분석 및 시각화
                    if pose_results and pose_results.pose_landmarks:
                        # 골격 그리기 (원본 프레임 영역에)
                        height, width = frame.shape[:2]
                        padding_width = 300
                        
                        # 원본 프레임 영역에 골격 표시
                        frame_region = padded_frame[:, padding_width:padding_width + width]
                        joint_coords = self.skeleton_analyzer.draw_enhanced_skeleton(frame_region, pose_results)
                        
                        # 골격 분석기에 gait 데이터 설정
                        if self.external_support_labels:
                            self.skeleton_analyzer.set_gait_data(self.external_support_labels, self.fps)
                    else:
                        # 골격을 찾지 못했을 때 디버그 정보
                        if current_frame_num % 30 == 0:  # 1초마다 한 번
                            print(f"🔍 DEBUG - 골격 감지 실패: frame={current_frame_num}")
            
            # 3. 모든 UI 요소 렌더링 (패딩 영역에) - 항상 실행
            if self.ui_renderer:
                current_time = getattr(self, 'current_frame', 0) / self.fps
                
                # 현재 라벨 찾기
                current_label = self.find_current_label(current_time)
                
                # 디버그 정보 (매 30프레임마다만 - 1초에 한 번)
                if current_frame_num % 30 == 0:
                    debug_labels_count = len(self.external_support_labels) if self.external_support_labels else 0
                    skeleton_status = "감지됨" if (pose_results and pose_results.pose_landmarks) else "감지안됨"
                    print(f"🎨 DEBUG - 골격={skeleton_status}, labels={debug_labels_count}, current_label={'있음' if current_label else '없음'}, time={current_time:.2f}s")
                
                # 좌측 상단: 현재 stance 정보
                if self.show_support_labels and current_label:
                    self.ui_renderer.draw_left_stance_info(padded_frame, current_label, current_time)
                
                # 중앙 상단: 보행 주기 진행 그래프
                if self.show_gait_cycle and self.external_support_labels:
                    self.ui_renderer.draw_center_gait_progress(
                        padded_frame, self.external_support_labels, current_time, self.fps
                    )
                
                # 좌측 중앙: 주기 진행 원형 그림
                if self.show_gait_cycle and self.external_support_labels:
                    self.ui_renderer.draw_left_gait_cycle_circle(
                        padded_frame, self.external_support_labels, current_time, self.fps
                    )
                
                # 우측 중앙: 보폭 검출 설명
                if self.show_stride_info and self.external_support_labels:
                    self.ui_renderer.draw_right_stride_detection(
                        padded_frame, self.external_support_labels, current_time, self.fps, joint_coords
                    )
            
            # 4. 성능 최적화 (UI만)
            if self.ui_renderer:
                self.ui_renderer.update_visualization_performance()
            
            return padded_frame
            
        except Exception as e:
            print(f"ERROR: process_frame 처리 중 오류 발생: {e}")
            import traceback
            traceback.print_exc()
            return frame
    
    def render_integrated_overlays(self, frame_rgb, pose_results=None):
        """통합 오버레이 렌더링 (분리된 모듈 사용)"""
        if not self.ui_renderer.visualization_state['rendering_enabled']:
            return frame_rgb
        
        # 성능 모니터링
        self.ui_renderer.update_visualization_performance()
        
        # 프레임 스킵 (성능 모드)
        if (self.ui_renderer.visualization_state['performance_mode'] and 
            self.current_frame % self.ui_renderer.optimization_settings['skip_frames'] != 0):
            return frame_rgb
        
        height, width = frame_rgb.shape[:2]
        current_time = self.current_frame / self.fps
        
        # 1. 골격 시각화 그룹
        if self.ui_renderer.visualization_groups['skeleton']['enabled']:
            if pose_results and self.show_joints:
                self.ui_renderer.safe_render_with_error_handling(
                    self.skeleton_analyzer.draw_enhanced_skeleton, frame_rgb, pose_results
                )
                
                # 관절 라벨 표시
                if self.show_joint_labels:
                    joint_coords = self.skeleton_analyzer.extract_joint_coordinates(pose_results, height, width)
                    self.skeleton_analyzer.draw_joint_labels(frame_rgb, joint_coords)
                
                # 관절 좌표 표시
                if self.show_joint_coords:
                    self.skeleton_analyzer.draw_joint_coordinates(frame_rgb, pose_results)
        
        # 2. 보행 분석 그룹
        if self.ui_renderer.visualization_groups['gait_analysis']['enabled']:
            support_labels = self.session_manager.external_support_labels
            
            # 지지 라벨 표시
            if support_labels and self.show_support_labels:
                self.render_support_labels(frame_rgb, support_labels, current_time, height, width)
        
        # 3. 보폭 분석 그룹
        if self.ui_renderer.visualization_groups['stride_analysis']['enabled'] and self.show_stride_info:
            if pose_results:
                joint_coords = self.skeleton_analyzer.extract_joint_coordinates(pose_results, height, width)
                self.stride_analyzer.update_stride_positions(joint_coords, self.current_frame, self.fps)
                
                # 보폭 시각화
                self.stride_analyzer.draw_foot_trajectories(frame_rgb)
                self.stride_analyzer.draw_stride_measurements(frame_rgb)
                self.stride_analyzer.draw_stride_info_panel(frame_rgb)
                
                # 고급 보폭 분석
                if self.show_advanced_stride:
                    self.stride_analyzer.draw_advanced_stride_analysis(frame_rgb)
        
        # 4. 통합 상태 표시
        self.ui_renderer.draw_integrated_status_panel(frame_rgb)
        
        return frame_rgb    
    
    def draw_support_labels(self, frame_rgb, support_labels=None):
        """이전 방식 호환성을 위한 메소드 (deprecated)"""
        if support_labels is None:
            support_labels = self.session_manager.external_support_labels
        
        if not support_labels:
            return frame_rgb
            
        height, width = frame_rgb.shape[:2]
        current_time = self.current_frame / self.fps
        
        # 새로운 방식으로 리다이렉트
        self.render_support_labels(frame_rgb, support_labels, current_time, height, width)
        return frame_rgb
    
    def render_support_labels(self, frame_rgb, support_labels, current_time, height, width):
        """지지 라벨 렌더링"""
        # 현재 라벨 찾기
        current_label = self.find_current_label(current_time)
        
        if current_label:
            # 메인 stance 표시 (상단)
            self.draw_main_stance_display(frame_rgb, current_label, width)
            
            # 타임라인 (하단)
            self.gait_analyzer.draw_gait_timeline(frame_rgb, support_labels, current_time, width, height, self.fps)
        else:
            # 라벨이 없을 때 안내 메시지
            self.draw_no_labels_message(frame_rgb, width, height)
    
    def draw_main_stance_display(self, frame_rgb, current_label, width):
        """메인 stance 표시 (상단 중앙)"""
        phase = current_label.get('phase', 'unknown')
        
        # 메인 표시 영역
        display_width = 400
        display_height = 80
        display_x = (width - display_width) // 2
        display_y = 20
        
        # 배경
        overlay = frame_rgb.copy()
        cv2.rectangle(overlay, (display_x, display_y), (display_x + display_width, display_y + display_height), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.8, frame_rgb, 0.2, 0, frame_rgb)
        
        # 테두리
        cv2.rectangle(frame_rgb, (display_x, display_y), (display_x + display_width, display_y + display_height), (255, 255, 255), 2)
        
        # Phase별 색상 및 텍스트
        phase_info = {
            'left_stance': ('LEFT STANCE', (0, 255, 0)),
            'right_stance': ('RIGHT STANCE', (255, 0, 0)),
            'double_stance': ('DOUBLE STANCE', (255, 255, 0)),
            'double_support': ('DOUBLE SUPPORT', (255, 255, 0)),
            'swing_left': ('LEFT SWING', (100, 255, 100)),
            'swing_right': ('RIGHT SWING', (100, 100, 255))
        }
        
        phase_text, phase_color = phase_info.get(phase, (phase.upper(), (255, 255, 255)))
        
        # 메인 텍스트
        text_size = cv2.getTextSize(phase_text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 2)[0]
        text_x = display_x + (display_width - text_size[0]) // 2
        text_y = display_y + 45
        
        cv2.putText(frame_rgb, phase_text, (text_x, text_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, phase_color, 3)
        
        # 시간 정보
        current_time = self.current_frame / self.fps
        time_text = f"Time: {current_time:.2f}s"
        cv2.putText(frame_rgb, time_text, (display_x + 10, display_y + 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)    
    
    def draw_no_labels_message(self, frame_rgb, width, height):
        """라벨이 없을 때 안내 메시지"""
        message = "No gait labels available for current time"
        text_size = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        text_x = (width - text_size[0]) // 2
        text_y = height // 2
        
        # 배경
        bg_x = text_x - 20
        bg_y = text_y - 30
        bg_width = text_size[0] + 40
        bg_height = 50
        
        overlay = frame_rgb.copy()
        cv2.rectangle(overlay, (bg_x, bg_y), (bg_x + bg_width, bg_y + bg_height), (100, 100, 100), -1)
        cv2.addWeighted(overlay, 0.7, frame_rgb, 0.3, 0, frame_rgb)
        
        cv2.putText(frame_rgb, message, (text_x, text_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    def render_padding_info(self, padded_frame, original_width, padding_width):
        """패딩 영역에 정보 표시"""
        height = padded_frame.shape[0]
        
        # 좌측 패널에 정보 표시
        self.ui_renderer.draw_left_panel_info(padded_frame, height, padding_width, self)
        
        # 우측 패널에 정보 표시
        self.ui_renderer.draw_right_panel_info(padded_frame, height, padding_width, original_width, self, self.session_manager)

    def find_current_label(self, current_time):
        """현재 시간에 해당하는 라벨 찾기"""
        if not self.external_support_labels:
            return None
        
        for label in self.external_support_labels:
            start_time = label.get('start_frame', 0) / self.fps
            end_time = label.get('end_frame', 0) / self.fps
            if start_time <= current_time <= end_time:
                return label
        return None


class VideoValidationWidget(QWidget):
    """비디오 검증 위젯 - 분리된 모듈 사용"""
    
    def __init__(self):
        super().__init__()
        self.session_manager = SessionManager()
        self.init_ui()
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_video)
        self.playing = False
        self.playback_speed = 1.0  # 재생 속도 (1.0 = 정상 속도)
        self.frame_skip = 1  # 프레임 건너뛰기
        
    def init_ui(self):
        """UI 초기화"""
        layout = QVBoxLayout(self)
        
        # 세션 상태 패널
        self.add_session_status_panel(layout)
        
        # 비디오 플레이어 (분리된 모듈 사용)
        self.video_player = IntegratedVideoPlayer(self.session_manager)
        layout.addWidget(self.video_player)
        
        # 통합 제어 패널
        self.add_integrated_control_panel(layout)
        
        # 비디오 컨트롤
        self.add_video_controls(layout)
        
        self.setLayout(layout)    
    
    def add_session_status_panel(self, layout):
        """세션 상태 패널"""
        status_group = QGroupBox("📊 세션 상태")
        status_layout = QHBoxLayout(status_group)
        
        self.session_status_label = QLabel("외부 데이터 대기 중...")
        self.session_status_label.setStyleSheet("color: orange; font-weight: bold;")
        
        self.refresh_session_btn = QPushButton("🔄 세션 새로고침")
        self.refresh_session_btn.clicked.connect(self.refresh_session_status)
        
        status_layout.addWidget(self.session_status_label)
        status_layout.addWidget(self.refresh_session_btn)
        status_layout.addStretch()
        
        layout.addWidget(status_group)
    
    def add_integrated_control_panel(self, layout):
        """통합 제어 패널 추가"""
        # 고급 제어 그룹
        advanced_group = QGroupBox("🚀 통합 제어 및 최적화")
        advanced_layout = QVBoxLayout(advanced_group)
        
        # 성능 모드 컨트롤
        performance_layout = QHBoxLayout()
        
        self.performance_mode_check = QCheckBox("⚡ 성능 우선 모드")
        self.performance_mode_check.setChecked(False)
        self.performance_mode_check.toggled.connect(self.toggle_performance_mode)
        
        self.auto_optimize_check = QCheckBox("🤖 자동 최적화")
        self.auto_optimize_check.setChecked(True)
        
        self.error_recovery_check = QCheckBox("🛡️ 오류 복구")
        self.error_recovery_check.setChecked(True)
        
        performance_layout.addWidget(self.performance_mode_check)
        performance_layout.addWidget(self.auto_optimize_check)
        performance_layout.addWidget(self.error_recovery_check)
        performance_layout.addStretch()
        
        # 그룹 제어
        group_layout = QHBoxLayout()
        
        self.skeleton_group_check = QCheckBox("🦴 골격 그룹")
        self.skeleton_group_check.setChecked(True)
        self.skeleton_group_check.toggled.connect(self.toggle_skeleton_group)
        
        self.gait_group_check = QCheckBox("🔄 보행 그룹")
        self.gait_group_check.setChecked(True)
        self.gait_group_check.toggled.connect(self.toggle_gait_group)
        
        self.stride_group_check = QCheckBox("🚶 보폭 그룹")
        self.stride_group_check.setChecked(True)
        self.stride_group_check.toggled.connect(self.toggle_stride_group)
        
        group_layout.addWidget(self.skeleton_group_check)
        group_layout.addWidget(self.gait_group_check)
        group_layout.addWidget(self.stride_group_check)
        group_layout.addStretch()
        
        advanced_layout.addLayout(performance_layout)
        advanced_layout.addLayout(group_layout)
        
        layout.addWidget(advanced_group)    
    def add_video_controls(self, layout):
        """비디오 컨트롤 추가"""
        control_group = QGroupBox("🎮 비디오 컨트롤")
        control_layout = QVBoxLayout(control_group)
        
        # 재생 컨트롤
        play_layout = QHBoxLayout()
        
        self.play_btn = QPushButton("▶️ 재생")
        self.play_btn.clicked.connect(self.toggle_play)
        
        self.stop_btn = QPushButton("⏹️ 정지")
        self.stop_btn.clicked.connect(self.stop_video)
        
        self.load_btn = QPushButton("📂 비디오 로드")
        self.load_btn.clicked.connect(self.load_video)
        
        self.save_skeleton_btn = QPushButton("💾 골격 영상 저장")
        self.save_skeleton_btn.clicked.connect(self.save_skeleton_video)
        self.save_skeleton_btn.setEnabled(False)  # 비디오 로드 후 활성화
        
        play_layout.addWidget(self.play_btn)
        play_layout.addWidget(self.stop_btn)
        play_layout.addWidget(self.load_btn)
        play_layout.addWidget(self.save_skeleton_btn)
        play_layout.addStretch()
        
        # 프레임 슬라이더
        self.frame_slider = QSlider(Qt.Horizontal)
        self.frame_slider.setMinimum(0)
        self.frame_slider.setMaximum(0)
        self.frame_slider.valueChanged.connect(self.seek_frame)
        
        # 재생 속도 컨트롤
        speed_layout = QHBoxLayout()
        
        speed_layout.addWidget(QLabel("재생 속도:"))
        
        self.speed_0_5x_btn = QPushButton("0.5x")
        self.speed_1x_btn = QPushButton("1x")
        self.speed_2x_btn = QPushButton("2x")
        self.speed_4x_btn = QPushButton("4x")
        self.speed_8x_btn = QPushButton("8x")
        
        # 현재 속도 표시
        self.speed_1x_btn.setStyleSheet("background-color: #4CAF50; color: white;")
        
        self.speed_0_5x_btn.clicked.connect(lambda: self.set_playback_speed(0.5))
        self.speed_1x_btn.clicked.connect(lambda: self.set_playback_speed(1.0))
        self.speed_2x_btn.clicked.connect(lambda: self.set_playback_speed(2.0))
        self.speed_4x_btn.clicked.connect(lambda: self.set_playback_speed(4.0))
        self.speed_8x_btn.clicked.connect(lambda: self.set_playback_speed(8.0))
        
        speed_layout.addWidget(self.speed_0_5x_btn)
        speed_layout.addWidget(self.speed_1x_btn)
        speed_layout.addWidget(self.speed_2x_btn)
        speed_layout.addWidget(self.speed_4x_btn)
        speed_layout.addWidget(self.speed_8x_btn)
        speed_layout.addStretch()
        
        # 저장 진행 상태
        self.save_progress_label = QLabel("")
        self.save_progress_label.setStyleSheet("color: blue; font-weight: bold;")
        self.save_progress_label.hide()  # 기본적으로 숨김
        
        # 프레임 정보
        self.frame_info_label = QLabel("프레임: 0 / 0")
        
        control_layout.addLayout(play_layout)
        control_layout.addLayout(speed_layout)
        control_layout.addWidget(self.frame_slider)
        control_layout.addWidget(self.save_progress_label)
        control_layout.addWidget(self.frame_info_label)
        
        layout.addWidget(control_group)
    
    # ============== 이벤트 핸들러 메소드들 ==============
    
    def refresh_session_status(self):
        """세션 상태 새로고침"""
        progress, message = self.session_manager.get_session_status()
        
        if progress == 0:
            self.session_status_label.setText("❌ " + message)
            self.session_status_label.setStyleSheet("color: red; font-weight: bold;")
        elif progress == 1:
            self.session_status_label.setText("⚠️ " + message)
            self.session_status_label.setStyleSheet("color: orange; font-weight: bold;")
        elif progress == 3:
            self.session_status_label.setText("✅ " + message)
            self.session_status_label.setStyleSheet("color: green; font-weight: bold;")
        
        print(f"세션 상태 새로고침: {message}")
    
    def toggle_performance_mode(self, checked):
        """성능 모드 토글"""
        if checked:
            self.video_player.ui_renderer.enable_performance_mode()
        else:
            self.video_player.ui_renderer.disable_performance_mode()
    
    def toggle_skeleton_group(self, checked):
        """골격 그룹 토글"""
        self.video_player.ui_renderer.visualization_groups['skeleton']['enabled'] = checked
        print(f"골격 그룹: {'활성화' if checked else '비활성화'}")
    
    def toggle_gait_group(self, checked):
        """보행 그룹 토글"""
        self.video_player.ui_renderer.visualization_groups['gait_analysis']['enabled'] = checked
        print(f"보행 그룹: {'활성화' if checked else '비활성화'}")
    
    def toggle_stride_group(self, checked):
        """보폭 그룹 토글"""
        self.video_player.ui_renderer.visualization_groups['stride_analysis']['enabled'] = checked
        print(f"보폭 그룹: {'활성화' if checked else '비활성화'}")
    
    def load_video(self):
        """비디오 로드"""
        from PyQt5.QtWidgets import QFileDialog
        
        file_path, _ = QFileDialog.getOpenFileName(
            self, "비디오 파일 선택", "", 
            "Video files (*.mp4 *.avi *.mov *.mkv);;All files (*.*)"
        )
        
        if file_path:
            if self.video_player.load_video(file_path):
                self.frame_slider.setMaximum(self.video_player.total_frames - 1)
                self.update_frame_info()
                self.video_player.set_frame(0)
                self.save_skeleton_btn.setEnabled(True)  # 저장 버튼 활성화
                print(f"비디오 로드 완료: {file_path}")
    
    def toggle_play(self):
        """재생/일시정지 토글"""
        if self.playing:
            self.timer.stop()
            self.play_btn.setText("▶️ 재생")
            self.playing = False
        else:
            # 재생 속도에 따른 타이머 간격 조절
            timer_interval = max(1, int(16 / self.playback_speed))  # 최소 1ms
            self.timer.start(timer_interval)
            self.play_btn.setText("⏸️ 일시정지")
            self.playing = True
    
    def stop_video(self):
        """비디오 정지"""
        self.timer.stop()
        self.play_btn.setText("▶️ 재생")
        self.playing = False
        self.video_player.set_frame(0)
        self.frame_slider.setValue(0)
    
    def update_video(self):
        """비디오 업데이트 (타이머 콜백)"""
        if self.video_player.current_frame < self.video_player.total_frames - 1:
            # 재생 속도에 따른 프레임 건너뛰기
            frame_increment = max(1, int(self.playback_speed))
            next_frame = min(
                self.video_player.current_frame + frame_increment,
                self.video_player.total_frames - 1
            )
            self.video_player.set_frame(next_frame)
            self.frame_slider.setValue(next_frame)
            self.update_frame_info()
        else:
            # 비디오 끝에 도달
            self.timer.stop()
            self.play_btn.setText("▶️ 재생")
            self.playing = False
    
    def seek_frame(self, frame_number):
        """프레임 탐색"""
        if not self.playing:  # 재생 중이 아닐 때만 탐색
            self.video_player.set_frame(frame_number)
            self.update_frame_info()
    
    def update_frame_info(self):
        """프레임 정보 업데이트"""
        current = self.video_player.current_frame
        total = self.video_player.total_frames
        current_time = self.video_player.get_current_time()
        
        self.frame_info_label.setText(
            f"프레임: {current} / {total} | 시간: {current_time:.2f}s | 속도: {self.playback_speed}x"
        )
    
    def set_playback_speed(self, speed):
        """재생 속도 설정"""
        self.playback_speed = speed
        
        # 모든 속도 버튼 스타일 리셋
        for btn in [self.speed_0_5x_btn, self.speed_1x_btn, self.speed_2x_btn, 
                   self.speed_4x_btn, self.speed_8x_btn]:
            btn.setStyleSheet("")
        
        # 선택된 속도 버튼 하이라이트
        speed_buttons = {
            0.5: self.speed_0_5x_btn,
            1.0: self.speed_1x_btn,
            2.0: self.speed_2x_btn,
            4.0: self.speed_4x_btn,
            8.0: self.speed_8x_btn
        }
        
        if speed in speed_buttons:
            speed_buttons[speed].setStyleSheet("background-color: #4CAF50; color: white;")
        
        # 재생 중이면 타이머 간격 업데이트
        if self.playing:
            self.timer.stop()
            timer_interval = max(1, int(16 / self.playback_speed))
            self.timer.start(timer_interval)
        
        self.update_frame_info()
        print(f"재생 속도 변경: {speed}x")
    
    def save_skeleton_video(self):
        """골격 영상을 비디오 파일로 저장"""
        if not hasattr(self.video_player, 'cap') or self.video_player.cap is None:
            QMessageBox.warning(self, "오류", "먼저 비디오를 로드해주세요.")
            return
        
        # 저장 파일 경로 선택
        from PyQt5.QtWidgets import QFileDialog
        save_path, _ = QFileDialog.getSaveFileName(
            self, "골격 영상 저장", "", 
            "MP4 files (*.mp4);;AVI files (*.avi);;All files (*.*)"
        )
        
        if not save_path:
            return
        
        # 확장자 자동 추가
        if not save_path.lower().endswith(('.mp4', '.avi')):
            save_path += '.mp4'
        
        # 재생 중이면 일시정지
        was_playing = self.playing
        if self.playing:
            self.toggle_play()
        
        # 저장 시작
        self.save_progress_label.show()
        self.save_progress_label.setText("💾 골격 영상 저장 중...")
        self.save_skeleton_btn.setEnabled(False)
        
        try:
            self._process_skeleton_video_save(save_path)
            
            # 저장 완료
            self.save_progress_label.setText("✅ 골격 영상 저장 완료!")
            self.save_progress_label.setStyleSheet("color: green; font-weight: bold;")
            QMessageBox.information(self, "성공", f"골격 영상이 저장되었습니다:\n{save_path}")
            
            # 3초 후 메시지 숨김
            QTimer.singleShot(3000, self.save_progress_label.hide)
            
        except Exception as e:
            self.save_progress_label.setText("❌ 저장 실패")
            self.save_progress_label.setStyleSheet("color: red; font-weight: bold;")
            QMessageBox.critical(self, "오류", f"골격 영상 저장 중 오류가 발생했습니다:\n{str(e)}")
            print(f"골격 영상 저장 오류: {e}")
            import traceback
            traceback.print_exc()
        
        finally:
            self.save_skeleton_btn.setEnabled(True)
            self.save_progress_label.setStyleSheet("color: blue; font-weight: bold;")
            
            # 원래 재생 상태로 복원
            if was_playing:
                self.toggle_play()
    
    def _process_skeleton_video_save(self, save_path):
        """골격 영상 저장 처리"""
        # 원본 비디오 정보 가져오기
        original_fps = self.video_player.fps
        width = int(self.video_player.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.video_player.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = self.video_player.total_frames
        
        # 비디오 작성기 설정
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(save_path, fourcc, original_fps, (width + 600, height))  # 패딩 포함
        
        # 현재 프레임 위치 저장
        original_frame = self.video_player.current_frame
        
        try:
            # 모든 프레임 처리
            for frame_idx in range(total_frames):
                # 진행 상태 업데이트
                progress = int((frame_idx / total_frames) * 100)
                self.save_progress_label.setText(f"💾 골격 영상 저장 중... {progress}%")
                
                # 프레임 설정 및 처리
                self.video_player.set_frame(frame_idx)
                
                # 현재 프레임 가져오기 (골격 포함)
                frame = self.video_player.get_current_frame()
                if frame is not None:
                    # 골격 분석 및 시각화가 포함된 프레임 처리
                    processed_frame = self.video_player.process_frame(frame)
                    
                    if processed_frame is not None:
                        # BGR 형식으로 변환 (OpenCV 저장용)
                        if len(processed_frame.shape) == 3:
                            processed_frame_bgr = cv2.cvtColor(processed_frame, cv2.COLOR_RGB2BGR)
                        else:
                            processed_frame_bgr = processed_frame
                        
                        out.write(processed_frame_bgr)
                    else:
                        # 원본 프레임 저장 (처리 실패 시)
                        if len(frame.shape) == 3:
                            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                        else:
                            frame_bgr = frame
                        
                        # 패딩 추가
                        padded_frame = cv2.copyMakeBorder(
                            frame_bgr, 0, 0, 300, 300, 
                            cv2.BORDER_CONSTANT, value=(0, 0, 0)
                        )
                        out.write(padded_frame)
                
                # GUI 업데이트를 위한 이벤트 처리
                if frame_idx % 10 == 0:  # 10프레임마다 GUI 업데이트
                    QWidget.repaint(self)
                    
        finally:
            # 리소스 정리
            out.release()
            
            # 원래 프레임 위치로 복원
            self.video_player.set_frame(original_frame)
            self.frame_slider.setValue(original_frame)
            self.update_frame_info()
    
    # ============== 외부 인터페이스 메소드들 ==============
    
    def set_support_labels(self, support_labels, video_path=None):
        """지지 라벨 설정 (외부에서 호출)"""
        if hasattr(self.session_manager, 'external_support_labels'):
            self.session_manager.external_support_labels = support_labels
            print(f"지지 라벨 설정: {len(support_labels)}개")
            
            # 비디오 경로가 제공된 경우 함께 설정
            if video_path:
                self.set_video_path(video_path)
                print(f"비디오 경로도 함께 설정: {video_path}")
            
            # 디버그: external_support_labels 확인
            print(f"🔍 DEBUG - SessionManager에 설정된 라벨 수: {len(self.session_manager.external_support_labels)}")
            print(f"🔍 DEBUG - VideoPlayer에서 접근 가능한 라벨 수: {len(self.video_player.external_support_labels) if self.video_player.external_support_labels else 0}")
            
            self.refresh_session_status()
    
    def set_gait_data(self, gait_data):
        """보행 데이터 설정 (외부에서 호출)"""
        if hasattr(self.session_manager, 'external_gait_data'):
            self.session_manager.external_gait_data = gait_data
            print(f"보행 데이터 설정 완료")
            self.refresh_session_status()
    
    def set_video_path(self, video_path):
        """비디오 경로 설정 (외부에서 호출)"""
        if video_path and os.path.exists(video_path):
            if self.video_player.load_video(video_path):
                self.frame_slider.setMaximum(self.video_player.total_frames - 1)
                self.update_frame_info()
                self.video_player.set_frame(0)
                self.save_skeleton_btn.setEnabled(True)  # 저장 버튼 활성화
                print(f"외부에서 비디오 설정: {video_path}")
                self.refresh_session_status()
                return True
        return False
    
    def set_session_data(self, video_path, support_labels=None, gait_data=None, session_info=None):
        """세션 데이터 일괄 설정 (외부에서 호출)"""
        success = self.session_manager.set_external_data(
            video_path, support_labels, gait_data, session_info
        )
        
        if success and video_path:
            # 비디오 플레이어에도 비디오 로드
            if self.video_player.load_video(video_path):
                self.frame_slider.setMaximum(self.video_player.total_frames - 1)
                self.update_frame_info()
                self.video_player.set_frame(0)
                self.save_skeleton_btn.setEnabled(True)  # 저장 버튼 활성화
        
        self.refresh_session_status()
        return success