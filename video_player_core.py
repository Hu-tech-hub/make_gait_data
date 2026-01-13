"""
video_player_core.py - 기본 비디오 플레이어 기능

이 모듈은 비디오 로드, 프레임 표시, 기본 재생 기능을 제공합니다.

Author: Assistant
Date: 2025-06-14
"""

# MediaPipe 임포트 (PyQt5보다 먼저 import 필수!)
try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False

import cv2
import numpy as np
from PyQt5.QtWidgets import QLabel, QMessageBox
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap


class VideoPlayerCore(QLabel):
    """기본 비디오 플레이어 기능"""
    
    def __init__(self, session_manager):
        super().__init__()
        self.setMinimumSize(640, 480)
        self.setStyleSheet("border: 2px solid gray;")
        self.setAlignment(Qt.AlignCenter)
        self.setText("비디오를 로드하세요")
        
        # 세션 매니저 참조
        self.session_manager = session_manager
        
        # 비디오 관련 변수들
        self.cap = None
        self.current_frame = 0
        self.total_frames = 0
        self.fps = 30.0
        
        # MediaPipe 초기화
        if MEDIAPIPE_AVAILABLE:
            self.mp_pose = mp.solutions.pose
            self.mp_drawing = mp.solutions.drawing_utils
            self.pose = self.mp_pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                enable_segmentation=False,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
        
        # 기본 표시 옵션
        self.show_joints = True
        self.show_support_labels = True
        self.show_stride_info = True
        self.show_joint_labels = True
        self.show_joint_coords = False
        self.show_ankle_trajectory = True
        self.show_joint_angles = True
        self.show_gait_cycle = True
        self.show_phase_analysis = True
        self.show_advanced_stride = True
    
    def load_video(self, video_path):
        """비디오 로드"""
        if self.cap:
            self.cap.release()
            
        self.cap = cv2.VideoCapture(video_path)
        
        if not self.cap.isOpened():
            QMessageBox.warning(self, "오류", "비디오 파일을 열 수 없습니다.")
            return False
            
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        
        # 세션 매니저에 비디오 정보 저장
        self.session_manager.set_video_info(video_path, self.fps, self.total_frames)
        
        print(f"비디오 로드 완료: {self.total_frames} 프레임, {self.fps:.1f} FPS")
        return True
    
    def set_frame(self, frame_number):
        """특정 프레임으로 이동"""
        if not self.cap or frame_number < 0 or frame_number >= self.total_frames:
            return
            
        self.current_frame = frame_number
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = self.cap.read()
        
        if not ret:
            return
        
        # 서브클래스에서 오버라이드할 프레임 처리
        processed_frame = self.process_frame(frame)
        
        # Qt 이미지로 변환 및 표시
        self.display_frame(processed_frame)
    
    def display_frame(self, frame):
        """프레임을 Qt 위젯에 표시"""
        if frame is None:
            return
            
        height, width, channel = frame.shape
        bytes_per_line = 3 * width
        
        # BGR을 RGB로 변환
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # QImage 생성
        q_image = QImage(rgb_frame.data, width, height, bytes_per_line, QImage.Format_RGB888)
        
        # QPixmap으로 변환하고 위젯에 표시
        pixmap = QPixmap.fromImage(q_image)
        
        # 위젯 크기에 맞게 스케일링
        scaled_pixmap = pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.setPixmap(scaled_pixmap)
    
    def process_frame(self, frame):
        """프레임 처리 (서브클래스에서 오버라이드)"""
        # 기본적으로는 원본 프레임 반환
        return frame
    
    def get_current_time(self):
        """현재 재생 시간 반환"""
        return self.current_frame / self.fps if self.fps > 0 else 0
    
    def release_video(self):
        """비디오 리소스 해제"""
        if self.cap:
            self.cap.release()
            self.cap = None 