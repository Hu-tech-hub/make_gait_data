import os
import cv2
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.patches as patches
import time

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QLabel, QPushButton,
    QSlider, QTableWidget, QTableWidgetItem, QFileDialog, QMessageBox,
    QSplitter, QFrame, QCheckBox, QSpinBox, QComboBox, QProgressBar, QTabWidget
)
from PyQt5.QtCore import QTimer, Qt, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap, QFont, QPainter, QPen

# MediaPipe 임포트
try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False

# 보행 계산 엔진 임포트
try:
    from gait_calculation_engine import GaitCalculationEngine
    GAIT_ENGINE_AVAILABLE = True
except ImportError:
    GAIT_ENGINE_AVAILABLE = False


class SessionManager:
    """세션 간 데이터 관리 클래스 - 외부 데이터 연동 방식"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """모든 세션 데이터 초기화"""
        # 공통 데이터
        self.video_path = None
        self.video_fps = 30.0
        self.total_frames = 0
        
        # 외부 연동 데이터
        self.external_support_labels = None
        self.external_gait_data = None
        self.external_session_data = None
        
        # 내부 계산 데이터
        self.joint_data = None
        self.timestamps = None
        
        # 상태 플래그
        self.data_loaded = False
        self.visualization_ready = False
        
        print("🔄 세션 매니저 초기화 완료 (외부 연동 모드)")
    
    def set_external_data(self, video_path, support_labels=None, gait_data=None, session_data=None):
        """외부에서 데이터 설정 (data_sync_widget, gait_metrics_widget에서 호출)"""
        # 비디오 정보 추출
        if video_path and os.path.exists(video_path):
            import cv2
            cap = cv2.VideoCapture(video_path)
            if cap.isOpened():
                self.video_path = video_path
                self.video_fps = cap.get(cv2.CAP_PROP_FPS)
                self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.release()
                print(f"📹 비디오 정보 설정: {video_path}, {self.video_fps:.1f}fps, {self.total_frames}프레임")
            else:
                print(f"❌ 비디오 파일을 열 수 없습니다: {video_path}")
                return False
        
        # 외부 데이터 설정
        self.external_support_labels = support_labels
        self.external_gait_data = gait_data
        self.external_session_data = session_data
        
        # 데이터 로드 완료 플래그
        self.data_loaded = True
        self.visualization_ready = True
        
        print(f"✅ 외부 데이터 설정 완료:")
        print(f"   - 지지 라벨: {len(support_labels) if support_labels else 0}개")
        print(f"   - 보행 데이터: {'있음' if gait_data else '없음'}")
        print(f"   - 세션 정보: {'있음' if session_data else '없음'}")
        
        return True
    
    def get_session_status(self):
        """현재 세션 진행 상태 반환"""
        if not self.data_loaded:
            return 0, "외부 데이터를 먼저 로드하세요"
        elif not self.visualization_ready:
            return 1, "시각화 준비 중..."
        else:
            return 3, "시각화 준비 완료 - 모든 데이터가 로드되었습니다"
    
    def set_video_info(self, video_path, fps, total_frames):
        """비디오 정보 설정 (VideoPlayer에서 호출)"""
        self.video_path = video_path
        self.video_fps = fps
        self.total_frames = total_frames
        print(f"📹 비디오 정보 업데이트: {total_frames} 프레임, {fps:.1f} FPS")


class VideoPlayer(QLabel):
    """비디오 플레이어 위젯 (세션 통합형)"""
    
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
        
        # 오버레이 설정 (확장된 골격 옵션)
        self.show_joints = True
        self.show_support_labels = True
        self.show_stride_info = True
        
        # 새로운 골격 표현 옵션들
        self.show_joint_labels = True      # 관절 라벨 표시
        self.show_joint_coords = False     # 관절 좌표 패널 표시
        self.show_ankle_trajectory = True  # 발목 궤적 표시
        self.show_joint_angles = True      # 관절 각도 표시
        
        # 보행 주기 시각화 옵션들 (새로 추가)
        self.show_gait_cycle = True        # 보행 주기 표시
        self.show_phase_analysis = True    # phase 분석 패널 표시
        
        # 보폭 추론 시각화 옵션들 (Task 5 - 새로 추가)
        self.show_advanced_stride = True   # 고급 보폭 분석 표시
        
        # 통합 UI 시스템 초기화 (Task 6)
        self.init_integrated_ui_system()
        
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
        
        print(f"📹 비디오 로드 완료: {self.total_frames} 프레임, {self.fps:.1f} FPS")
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
            
        # 프레임 처리 및 오버레이 (통합 최적화 버전)
        frame = self.process_frame_optimized(frame)
        
        # Qt 이미지로 변환 및 표시
        self.display_frame(frame)
    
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
        """프레임 처리 및 오버레이 추가 (향상된 골격 표현)"""
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width = frame.shape[:2]
        
        # MediaPipe 관절 추정
        pose_results = None
        if self.show_joints and MEDIAPIPE_AVAILABLE:
            pose_results = self.pose.process(frame_rgb)
            
            # 1. 향상된 골격 표현 (발목/무릎 특화)
            self.draw_enhanced_skeleton(frame_rgb, pose_results)
        
        # 2. 지지 라벨 정보 오버레이 (세션 데이터 사용)
        if self.show_support_labels:
            frame_rgb = self.draw_support_labels(frame_rgb)
        
        # 3. 보폭 정보 오버레이 (세션 데이터 사용)
        if self.show_stride_info:
            frame_rgb = self.draw_stride_visualization(frame_rgb, pose_results.pose_landmarks.landmark if pose_results else None)
        
        # 4. 관절 좌표 정보 오버레이 (새로 추가)
        if hasattr(self, 'show_joint_coords') and self.show_joint_coords and pose_results:
            self.draw_joint_coordinates(frame_rgb, pose_results)
        
        # 5. 보행 주기 원형 다이어그램 (새로 추가)
        if hasattr(self, 'show_gait_cycle') and self.show_gait_cycle and self.session_manager.external_support_labels:
            self.draw_gait_cycle_diagram(frame_rgb, self.session_manager.external_support_labels, self.current_frame / self.fps)
        
        # 6. 보행 phase 분석 패널 (새로 추가)
        if hasattr(self, 'show_phase_analysis') and self.show_phase_analysis and self.session_manager.external_support_labels:
            self.draw_phase_analysis_panel(frame_rgb, self.session_manager.external_support_labels, self.current_frame / self.fps)
        
        # 7. 보폭 추론 시각화 (Task 5 - 새로 추가)
        if hasattr(self, 'show_stride_info') and self.show_stride_info:
            joint_coords = {}
            if pose_results and pose_results.pose_landmarks:
                landmarks = pose_results.pose_landmarks.landmark
                height, width = frame_rgb.shape[:2]
                
                # 발목 좌표 추출
                if self.mp_pose.PoseLandmark.LEFT_ANKLE.value < len(landmarks):
                    left_ankle = landmarks[self.mp_pose.PoseLandmark.LEFT_ANKLE.value]
                    joint_coords['left_ankle'] = {
                        'x': int(left_ankle.x * width),
                        'y': int(left_ankle.y * height),
                        'visibility': getattr(left_ankle, 'visibility', 1.0)
                    }
                
                if self.mp_pose.PoseLandmark.RIGHT_ANKLE.value < len(landmarks):
                    right_ankle = landmarks[self.mp_pose.PoseLandmark.RIGHT_ANKLE.value]
                    joint_coords['right_ankle'] = {
                        'x': int(right_ankle.x * width),
                        'y': int(right_ankle.y * height),
                        'visibility': getattr(right_ankle, 'visibility', 1.0)
                    }
                
            self.draw_stride_visualization(frame_rgb, joint_coords)
        
        return cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    
    def draw_enhanced_skeleton(self, frame_rgb, pose_results):
        """향상된 골격 표현 - 발목과 무릎에 특화된 시각화"""
        if not pose_results or not pose_results.pose_landmarks:
            return
            
        landmarks = pose_results.pose_landmarks.landmark
        height, width = frame_rgb.shape[:2]
        
        # MediaPipe 관절 인덱스 정의
        joint_indices = {
            # 무릎
            'left_knee': self.mp_pose.PoseLandmark.LEFT_KNEE.value,
            'right_knee': self.mp_pose.PoseLandmark.RIGHT_KNEE.value,
            # 발목
            'left_ankle': self.mp_pose.PoseLandmark.LEFT_ANKLE.value,
            'right_ankle': self.mp_pose.PoseLandmark.RIGHT_ANKLE.value,
            # 엉덩이 (참조점)
            'left_hip': self.mp_pose.PoseLandmark.LEFT_HIP.value,
            'right_hip': self.mp_pose.PoseLandmark.RIGHT_HIP.value,
            # 발가락 (추가 참조점)
            'left_foot_index': self.mp_pose.PoseLandmark.LEFT_FOOT_INDEX.value,
            'right_foot_index': self.mp_pose.PoseLandmark.RIGHT_FOOT_INDEX.value,
        }
        
        # 관절 좌표 추출 및 정규화
        joint_coords = {}
        for joint_name, idx in joint_indices.items():
            if idx < len(landmarks):
                landmark = landmarks[idx]
                # 화면 좌표로 변환
                x = int(landmark.x * width)
                y = int(landmark.y * height)
                visibility = landmark.visibility if hasattr(landmark, 'visibility') else 1.0
                joint_coords[joint_name] = {'x': x, 'y': y, 'visibility': visibility}
        
        # 1. 다리 골격 연결선 그리기 (강조된 선)
        self.draw_leg_connections(frame_rgb, joint_coords)
        
        # 2. 중요 관절 강조 표시
        self.draw_key_joints(frame_rgb, joint_coords)
        
        # 3. 발목-무릎 각도 표시
        self.draw_joint_angles(frame_rgb, joint_coords)
        
        # 4. 발목 좌표 히스토리 (궤적 표시)
        self.update_ankle_trajectory(joint_coords)
        if hasattr(self, 'show_ankle_trajectory') and self.show_ankle_trajectory:
            self.draw_ankle_trajectory(frame_rgb)
    
    def draw_leg_connections(self, frame_rgb, joint_coords):
        """다리 골격 연결선 그리기"""
        # 연결선 정의 (엉덩이 → 무릎 → 발목 → 발가락)
        connections = [
            ('left_hip', 'left_knee', (0, 255, 0)),      # 왼쪽 허벅지 - 초록
            ('left_knee', 'left_ankle', (0, 200, 0)),    # 왼쪽 정강이 - 진한 초록
            ('left_ankle', 'left_foot_index', (0, 150, 0)), # 왼쪽 발 - 더 진한 초록
            ('right_hip', 'right_knee', (255, 0, 0)),    # 오른쪽 허벅지 - 빨강
            ('right_knee', 'right_ankle', (200, 0, 0)),  # 오른쪽 정강이 - 진한 빨강
            ('right_ankle', 'right_foot_index', (150, 0, 0)) # 오른쪽 발 - 더 진한 빨강
        ]
        
        for start_joint, end_joint, color in connections:
            if start_joint in joint_coords and end_joint in joint_coords:
                start = joint_coords[start_joint]
                end = joint_coords[end_joint]
                
                # 가시성 확인
                if start['visibility'] > 0.5 and end['visibility'] > 0.5:
                    # 두꺼운 연결선 그리기
                    cv2.line(frame_rgb, (start['x'], start['y']), (end['x'], end['y']), color, 4)
                    # 외곽선 효과
                    cv2.line(frame_rgb, (start['x'], start['y']), (end['x'], end['y']), (255, 255, 255), 6)
                    cv2.line(frame_rgb, (start['x'], start['y']), (end['x'], end['y']), color, 4)
    
    def draw_key_joints(self, frame_rgb, joint_coords):
        """중요 관절 강조 표시"""
        # 관절별 스타일 정의
        joint_styles = {
            'left_knee': {'color': (0, 255, 0), 'radius': 8, 'label': 'L.Knee'},
            'right_knee': {'color': (255, 0, 0), 'radius': 8, 'label': 'R.Knee'},
            'left_ankle': {'color': (0, 255, 100), 'radius': 10, 'label': 'L.Ankle'},
            'right_ankle': {'color': (255, 100, 0), 'radius': 10, 'label': 'R.Ankle'},
            'left_hip': {'color': (0, 150, 0), 'radius': 6, 'label': 'L.Hip'},
            'right_hip': {'color': (150, 0, 0), 'radius': 6, 'label': 'R.Hip'}
        }
        
        for joint_name, style in joint_styles.items():
            if joint_name in joint_coords:
                coord = joint_coords[joint_name]
                if coord['visibility'] > 0.5:
                    x, y = coord['x'], coord['y']
                    
                    # 외곽 원 (강조 효과)
                    cv2.circle(frame_rgb, (x, y), style['radius'] + 2, (255, 255, 255), -1)
                    # 메인 원
                    cv2.circle(frame_rgb, (x, y), style['radius'], style['color'], -1)
                    # 중심점
                    cv2.circle(frame_rgb, (x, y), 2, (255, 255, 255), -1)
                    
                    # 라벨 표시 (선택적)
                    if hasattr(self, 'show_joint_labels') and self.show_joint_labels:
                        cv2.putText(frame_rgb, style['label'], (x + 15, y - 10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, style['color'], 1)
    
    def draw_joint_angles(self, frame_rgb, joint_coords):
        """발목-무릎 각도 표시"""
        # 왼쪽 다리 각도
        if all(joint in joint_coords for joint in ['left_hip', 'left_knee', 'left_ankle']):
            angle = self.calculate_joint_angle(
                joint_coords['left_hip'], joint_coords['left_knee'], joint_coords['left_ankle']
            )
            if angle is not None:
                knee_pos = joint_coords['left_knee']
                cv2.putText(frame_rgb, f"L: {angle:.0f}°", 
                           (knee_pos['x'] - 30, knee_pos['y'] - 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # 오른쪽 다리 각도
        if all(joint in joint_coords for joint in ['right_hip', 'right_knee', 'right_ankle']):
            angle = self.calculate_joint_angle(
                joint_coords['right_hip'], joint_coords['right_knee'], joint_coords['right_ankle']
            )
            if angle is not None:
                knee_pos = joint_coords['right_knee']
                cv2.putText(frame_rgb, f"R: {angle:.0f}°", 
                           (knee_pos['x'] + 10, knee_pos['y'] - 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
    
    def calculate_joint_angle(self, point1, point2, point3):
        """세 점으로 이루어진 각도 계산 (point2가 꼭짓점)"""
        try:
            import math
            
            # 벡터 계산
            v1 = (point1['x'] - point2['x'], point1['y'] - point2['y'])
            v2 = (point3['x'] - point2['x'], point3['y'] - point2['y'])
            
            # 각도 계산
            dot_product = v1[0] * v2[0] + v1[1] * v2[1]
            mag_v1 = math.sqrt(v1[0]**2 + v1[1]**2)
            mag_v2 = math.sqrt(v2[0]**2 + v2[1]**2)
            
            if mag_v1 == 0 or mag_v2 == 0:
                return None
                
            cos_angle = dot_product / (mag_v1 * mag_v2)
            cos_angle = max(-1, min(1, cos_angle))  # 범위 제한
            
            angle_rad = math.acos(cos_angle)
            angle_deg = math.degrees(angle_rad)
            
            return angle_deg
        except:
            return None
    
    def update_ankle_trajectory(self, joint_coords):
        """발목 궤적 히스토리 업데이트"""
        if not hasattr(self, 'ankle_trajectory'):
            self.ankle_trajectory = {'left': [], 'right': []}
        
        # 최대 궤적 길이 (프레임 수)
        max_trajectory_length = 30
        
        # 왼쪽 발목 궤적
        if 'left_ankle' in joint_coords and joint_coords['left_ankle']['visibility'] > 0.5:
            left_pos = (joint_coords['left_ankle']['x'], joint_coords['left_ankle']['y'])
            self.ankle_trajectory['left'].append(left_pos)
            if len(self.ankle_trajectory['left']) > max_trajectory_length:
                self.ankle_trajectory['left'].pop(0)
        
        # 오른쪽 발목 궤적
        if 'right_ankle' in joint_coords and joint_coords['right_ankle']['visibility'] > 0.5:
            right_pos = (joint_coords['right_ankle']['x'], joint_coords['right_ankle']['y'])
            self.ankle_trajectory['right'].append(right_pos)
            if len(self.ankle_trajectory['right']) > max_trajectory_length:
                self.ankle_trajectory['right'].pop(0)
    
    def draw_ankle_trajectory(self, frame_rgb):
        """발목 이동 궤적 그리기"""
        if not hasattr(self, 'ankle_trajectory'):
            return
        
        # 왼쪽 발목 궤적 (초록색)
        trajectory = self.ankle_trajectory['left']
        for i in range(1, len(trajectory)):
            # 점점 흐려지는 효과
            alpha = i / len(trajectory)
            thickness = max(1, int(3 * alpha))
            color = (0, int(255 * alpha), 0)
            
            cv2.line(frame_rgb, trajectory[i-1], trajectory[i], color, thickness)
        
        # 오른쪽 발목 궤적 (빨간색)
        trajectory = self.ankle_trajectory['right']
        for i in range(1, len(trajectory)):
            # 점점 흐려지는 효과
            alpha = i / len(trajectory)
            thickness = max(1, int(3 * alpha))
            color = (int(255 * alpha), 0, 0)
            
            cv2.line(frame_rgb, trajectory[i-1], trajectory[i], color, thickness)
    
    def draw_joint_coordinates(self, frame_rgb, pose_results):
        """관절 좌표 정보 오버레이"""
        if not pose_results or not pose_results.pose_landmarks:
            return
            
        landmarks = pose_results.pose_landmarks.landmark
        height, width = frame_rgb.shape[:2]
        
        # 우측 상단에 좌표 정보 패널
        panel_x = width - 300
        panel_y = 150
        panel_width = 280
        panel_height = 200
        
        # 반투명 배경
        overlay = frame_rgb.copy()
        cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame_rgb, 0.3, 0, frame_rgb)
        
        # 테두리
        cv2.rectangle(frame_rgb, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), (255, 255, 255), 2)
        
        # 제목
        cv2.putText(frame_rgb, "Joint Coordinates", (panel_x + 10, panel_y + 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        # 주요 관절 좌표 표시
        key_joints = [
            (self.mp_pose.PoseLandmark.LEFT_ANKLE.value, "L.Ankle", (0, 255, 0)),
            (self.mp_pose.PoseLandmark.RIGHT_ANKLE.value, "R.Ankle", (255, 0, 0)),
            (self.mp_pose.PoseLandmark.LEFT_KNEE.value, "L.Knee", (0, 200, 0)),
            (self.mp_pose.PoseLandmark.RIGHT_KNEE.value, "R.Knee", (200, 0, 0))
        ]
        
        for i, (joint_idx, joint_name, color) in enumerate(key_joints):
            if joint_idx < len(landmarks):
                landmark = landmarks[joint_idx]
                x_norm, y_norm = landmark.x, landmark.y
                x_pixel = int(x_norm * width)
                y_pixel = int(y_norm * height)
                
                coord_text = f"{joint_name}: ({x_pixel:3d}, {y_pixel:3d})"
                cv2.putText(frame_rgb, coord_text, (panel_x + 15, panel_y + 55 + i * 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    def draw_gait_timeline(self, frame_rgb, support_labels, current_time, width, height):
        """향상된 보행 주기 타임라인 표시"""
        timeline_height = 100  # 높이 증가
        timeline_y = height - timeline_height - 10
        margin = 20
        
        # 타임라인 배경 (그라데이션 효과)
        self.draw_timeline_background(frame_rgb, margin, timeline_y, width, timeline_height)
        
        # 1. 상세 보행 주기 분석
        gait_cycles = self.analyze_gait_cycles(support_labels)
        
        # 2. 향상된 타임라인 바 그리기
        self.draw_enhanced_timeline_bar(frame_rgb, support_labels, current_time, width, timeline_y, margin)
        
        # 3. 보행 주기 통계 표시
        self.draw_gait_cycle_stats(frame_rgb, gait_cycles, current_time, timeline_y, margin, width)
        
        # 4. 현재 위치 마커 (향상된 버전)
        self.draw_enhanced_current_marker(frame_rgb, current_time, width, timeline_y, margin)
        
        # 5. 주기 구분선 및 라벨
        self.draw_cycle_divisions(frame_rgb, gait_cycles, width, timeline_y, margin)
    
    def draw_timeline_background(self, frame_rgb, margin, timeline_y, width, timeline_height):
        """타임라인 배경 그리기 (그라데이션 효과)"""
        # 메인 배경
        cv2.rectangle(frame_rgb, (margin, timeline_y), (width - margin, timeline_y + timeline_height), (20, 25, 30), -1)
        
        # 그라데이션 효과 (상단에서 하단으로)
        for i in range(timeline_height):
            alpha = 1.0 - (i / timeline_height) * 0.3
            color = tuple(int(c * alpha) for c in [30, 35, 40])
            cv2.rectangle(frame_rgb, (margin, timeline_y + i), (width - margin, timeline_y + i + 1), color, -1)
        
        # 테두리 및 제목 영역
        cv2.rectangle(frame_rgb, (margin, timeline_y), (width - margin, timeline_y + timeline_height), (255, 255, 255), 2)
        
        # 제목 배경
        cv2.rectangle(frame_rgb, (margin + 5, timeline_y + 5), (margin + 200, timeline_y + 25), (50, 50, 50), -1)
        cv2.putText(frame_rgb, "🔄 Gait Cycle Analysis", (margin + 10, timeline_y + 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    
    def analyze_gait_cycles(self, support_labels):
        """보행 주기 분석 및 세분화"""
        if not support_labels:
            return []
        
        gait_cycles = []
        current_cycle = None
        
        for i, label in enumerate(support_labels):
            phase = label.get('phase', 'unknown')
            start_time = label.get('start_frame', 0) / self.fps
            end_time = label.get('end_frame', 0) / self.fps
            
            # 새로운 주기 시작 감지 (heel strike 또는 첫 번째 라벨)
            is_cycle_start = (i == 0 or 
                            phase in ['left_stance', 'right_stance'] and 
                            i > 0 and support_labels[i-1].get('phase', '') != phase)
            
            if is_cycle_start:
                # 이전 주기 완료
                if current_cycle:
                    current_cycle['end_time'] = support_labels[i-1].get('end_frame', 0) / self.fps
                    current_cycle['duration'] = current_cycle['end_time'] - current_cycle['start_time']
                    gait_cycles.append(current_cycle)
                
                # 새 주기 시작
                current_cycle = {
                    'start_time': start_time,
                    'phases': [],
                    'dominant_foot': 'left' if 'left' in phase else 'right'
                }
            
            # 현재 주기에 phase 추가
            if current_cycle:
                current_cycle['phases'].append({
                    'phase': phase,
                    'start_time': start_time,
                    'end_time': end_time,
                    'duration': end_time - start_time
                })
        
        # 마지막 주기 완료
        if current_cycle and support_labels:
            current_cycle['end_time'] = support_labels[-1].get('end_frame', 0) / self.fps
            current_cycle['duration'] = current_cycle['end_time'] - current_cycle['start_time']
            gait_cycles.append(current_cycle)
        
        return gait_cycles
    
    def draw_enhanced_timeline_bar(self, frame_rgb, support_labels, current_time, width, timeline_y, margin):
        """향상된 타임라인 바 그리기"""
        total_time = self.total_frames / self.fps if self.total_frames > 0 else 1
        timeline_width = width - 2 * margin - 20
        timeline_start_x = margin + 10
        timeline_bar_y = timeline_y + 35
        timeline_bar_height = 25  # 높이 증가
        
        # 타임라인 바 배경
        cv2.rectangle(frame_rgb, (timeline_start_x, timeline_bar_y), 
                     (timeline_start_x + timeline_width, timeline_bar_y + timeline_bar_height), 
                     (40, 40, 40), -1)
        
        # 각 라벨 구간을 향상된 방식으로 표시
        for i, label in enumerate(support_labels):
            start_time = label.get('start_frame', 0) / self.fps
            end_time = label.get('end_frame', 0) / self.fps
            phase = label.get('phase', 'unknown')
            
            # 시간을 픽셀 위치로 변환
            start_x = timeline_start_x + int((start_time / total_time) * timeline_width)
            end_x = timeline_start_x + int((end_time / total_time) * timeline_width)
            
            # 향상된 색상 맵핑 (투명도와 패턴 포함)
            colors = {
                'double_support': (220, 50, 50), 'double_stance': (220, 50, 50),
                'left_stance': (50, 200, 50), 'single_support_left': (50, 200, 50), 'left_support': (50, 200, 50),
                'right_stance': (50, 50, 200), 'single_support_right': (50, 50, 200), 'right_support': (50, 50, 200),
                'swing_left': (150, 255, 150), 'swing_right': (150, 150, 255),
                'non_gait': (100, 100, 100)
            }
            color = colors.get(phase, (100, 100, 100))
            
            # 구간 표시 (그라데이션 효과)
            for j in range(timeline_bar_height):
                alpha = 1.0 - (j / timeline_bar_height) * 0.4
                segment_color = tuple(int(c * alpha) for c in color)
                cv2.rectangle(frame_rgb, (start_x, timeline_bar_y + j), 
                             (end_x, timeline_bar_y + j + 1), segment_color, -1)
            
            # 구간 테두리
            cv2.rectangle(frame_rgb, (start_x, timeline_bar_y), 
                         (end_x, timeline_bar_y + timeline_bar_height), (255, 255, 255), 1)
            
            # 구간 라벨 (충분히 긴 구간에만 표시)
            if end_x - start_x > 40:
                label_text = phase.replace('_', ' ').upper()[:8]
                text_x = start_x + (end_x - start_x - len(label_text) * 4) // 2
                cv2.putText(frame_rgb, label_text, (text_x, timeline_bar_y + 18),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
    
    def draw_gait_cycle_stats(self, frame_rgb, gait_cycles, current_time, timeline_y, margin, width):
        """보행 주기 통계 정보 표시"""
        if not gait_cycles:
            return
        
        # 통계 패널 위치
        stats_y = timeline_y + 70
        
        # 현재 주기 찾기
        current_cycle = None
        current_cycle_index = -1
        for i, cycle in enumerate(gait_cycles):
            if cycle['start_time'] <= current_time <= cycle.get('end_time', float('inf')):
                current_cycle = cycle
                current_cycle_index = i
                break
        
        # 전체 통계
        total_cycles = len(gait_cycles)
        if total_cycles > 0:
            avg_duration = sum(cycle.get('duration', 0) for cycle in gait_cycles) / total_cycles
            left_cycles = sum(1 for cycle in gait_cycles if cycle.get('dominant_foot') == 'left')
            right_cycles = total_cycles - left_cycles
            
            # 통계 텍스트
            stats_text = [
                f"Cycles: {total_cycles} | Avg: {avg_duration:.2f}s",
                f"L/R: {left_cycles}/{right_cycles}",
                f"Current: #{current_cycle_index + 1 if current_cycle else 0}"
            ]
            
            for i, text in enumerate(stats_text):
                cv2.putText(frame_rgb, text, (margin + 10 + i * 150, stats_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # 현재 주기 상세 정보
        if current_cycle:
            cycle_progress = (current_time - current_cycle['start_time']) / current_cycle.get('duration', 1)
            remaining_time = current_cycle.get('end_time', current_time) - current_time
            
            cycle_info = f"Progress: {cycle_progress*100:.1f}% | Remaining: {remaining_time:.2f}s"
            cv2.putText(frame_rgb, cycle_info, (width - 300, stats_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 255, 100), 1)
    
    def draw_enhanced_current_marker(self, frame_rgb, current_time, width, timeline_y, margin):
        """향상된 현재 위치 마커"""
        total_time = self.total_frames / self.fps if self.total_frames > 0 else 1
        timeline_width = width - 2 * margin - 20
        timeline_start_x = margin + 10
        timeline_bar_y = timeline_y + 35
        timeline_bar_height = 25
        
        # 현재 위치 계산
        current_x = timeline_start_x + int((current_time / total_time) * timeline_width)
        
        # 마커 라인 (더 두껍고 눈에 띄게)
        cv2.line(frame_rgb, (current_x, timeline_bar_y - 10), 
                (current_x, timeline_bar_y + timeline_bar_height + 10), (255, 255, 0), 4)
        
        # 마커 헤드 (삼각형)
        triangle_points = np.array([
            [current_x, timeline_bar_y - 10],
            [current_x - 6, timeline_bar_y - 20],
            [current_x + 6, timeline_bar_y - 20]
        ], np.int32)
        cv2.fillPoly(frame_rgb, [triangle_points], (255, 255, 0))
        
        # 마커 베이스 (원)
        cv2.circle(frame_rgb, (current_x, timeline_bar_y + timeline_bar_height + 10), 6, (255, 255, 0), -1)
        cv2.circle(frame_rgb, (current_x, timeline_bar_y + timeline_bar_height + 10), 6, (255, 255, 255), 2)
        
        # 시간 표시 (마커 위)
        time_text = f"{current_time:.2f}s"
        text_width = cv2.getTextSize(time_text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0][0]
        cv2.putText(frame_rgb, time_text, (current_x - text_width//2, timeline_bar_y - 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
    
    def draw_cycle_divisions(self, frame_rgb, gait_cycles, width, timeline_y, margin):
        """보행 주기 구분선 및 라벨 표시"""
        if not gait_cycles:
            return
            
        total_time = self.total_frames / self.fps if self.total_frames > 0 else 1
        timeline_width = width - 2 * margin - 20
        timeline_start_x = margin + 10
        timeline_bar_y = timeline_y + 35
        timeline_bar_height = 25
        
        for i, cycle in enumerate(gait_cycles):
            start_time = cycle.get('start_time', 0)
            end_time = cycle.get('end_time', 0)
            
            # 주기 시작 구분선
            start_x = timeline_start_x + int((start_time / total_time) * timeline_width)
            cv2.line(frame_rgb, (start_x, timeline_bar_y), 
                    (start_x, timeline_bar_y + timeline_bar_height), (255, 255, 255), 2)
            
            # 주기 번호 라벨
            cv2.putText(frame_rgb, f"C{i+1}", (start_x + 2, timeline_bar_y + 12),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
            
            # 발 구분 표시 (L/R)
            foot_label = cycle.get('dominant_foot', 'U')[0].upper()
            foot_color = (0, 255, 0) if foot_label == 'L' else (255, 0, 0)
            cv2.putText(frame_rgb, foot_label, (start_x + 2, timeline_bar_y + timeline_bar_height - 3),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, foot_color, 1)

    def draw_gait_cycle_diagram(self, frame_rgb, support_labels, current_time):
        """보행 주기 원형 다이어그램 (우상단)"""
        if not support_labels:
            return
            
        height, width = frame_rgb.shape[:2]
        
        # 다이어그램 위치 및 크기
        diagram_center = (width - 120, 200)
        diagram_radius = 80
        
        # 배경 원
        cv2.circle(frame_rgb, diagram_center, diagram_radius + 5, (50, 50, 50), -1)
        cv2.circle(frame_rgb, diagram_center, diagram_radius, (30, 30, 30), -1)
        cv2.circle(frame_rgb, diagram_center, diagram_radius, (255, 255, 255), 2)
        
        # 현재 phase 찾기
        current_phase = None
        phase_progress = 0
        total_time = self.total_frames / self.fps if self.total_frames > 0 else 1
        
        for label in support_labels:
            start_time = label.get('start_frame', 0) / self.fps
            end_time = label.get('end_frame', 0) / self.fps
            
            if start_time <= current_time <= end_time:
                current_phase = label.get('phase', 'unknown')
                duration = end_time - start_time
                if duration > 0:
                    phase_progress = (current_time - start_time) / duration
                break
        
        # Phase 색상 맵핑
        phase_colors = {
            'left_stance': (0, 200, 0),
            'right_stance': (200, 0, 0),
            'double_stance': (200, 50, 50),
            'double_support': (200, 50, 50),
            'swing_left': (100, 255, 100),
            'swing_right': (100, 100, 255)
        }
        
        # 원형 진행률 표시
        if current_phase:
            color = phase_colors.get(current_phase, (100, 100, 100))
            
            # 진행률 호 그리기
            start_angle = -90  # 12시 방향부터 시작
            end_angle = start_angle + int(360 * phase_progress)
            
            # 전체 phase 호 (연한색)
            cv2.ellipse(frame_rgb, diagram_center, (diagram_radius - 10, diagram_radius - 10),
                       0, start_angle, start_angle + 360, tuple(c//3 for c in color), 8)
            
            # 현재 진행률 호 (진한색)
            cv2.ellipse(frame_rgb, diagram_center, (diagram_radius - 10, diagram_radius - 10),
                       0, start_angle, end_angle, color, 12)
        
        # 중앙 텍스트
        if current_phase:
            phase_text = current_phase.replace('_', '\n').upper()
            lines = phase_text.split('\n')
            
            for i, line in enumerate(lines):
                text_size = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
                text_x = diagram_center[0] - text_size[0] // 2
                text_y = diagram_center[1] - 10 + i * 15
                cv2.putText(frame_rgb, line, (text_x, text_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        # 진행률 표시
        progress_text = f"{phase_progress*100:.0f}%"
        text_size = cv2.getTextSize(progress_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
        cv2.putText(frame_rgb, progress_text, 
                   (diagram_center[0] - text_size[0]//2, diagram_center[1] + 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
        
        # 다이어그램 제목
        cv2.putText(frame_rgb, "Gait Phase", (diagram_center[0] - 40, diagram_center[1] - diagram_radius - 15),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    def draw_phase_analysis_panel(self, frame_rgb, support_labels, current_time):
        """보행 phase 분석 패널 (중앙 우측)"""
        if not support_labels:
            return
            
        height, width = frame_rgb.shape[:2]
        
        # 패널 위치 및 크기
        panel_x = width - 320
        panel_y = 320
        panel_width = 300
        panel_height = 150
        
        # 반투명 배경
        overlay = frame_rgb.copy()
        cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.85, frame_rgb, 0.15, 0, frame_rgb)
        
        # 테두리
        cv2.rectangle(frame_rgb, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), (255, 255, 255), 2)
        
        # 제목
        cv2.putText(frame_rgb, "📊 Phase Analysis", (panel_x + 10, panel_y + 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        # Phase 통계 계산
        phase_stats = self.calculate_phase_statistics(support_labels)
        
        # 통계 표시
        y_offset = 50
        for phase, stats in phase_stats.items():
            if stats['count'] > 0:
                phase_display = phase.replace('_', ' ').title()
                duration_avg = stats['total_duration'] / stats['count']
                percentage = (stats['total_duration'] / self.total_frames * self.fps) * 100
                
                # Phase 정보
                info_text = f"{phase_display[:12]}: {duration_avg:.2f}s ({percentage:.1f}%)"
                cv2.putText(frame_rgb, info_text, (panel_x + 15, panel_y + y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                
                # 미니 프로그레스 바
                bar_x = panel_x + 15
                bar_y = panel_y + y_offset + 10
                bar_width = 200
                bar_height = 6
                
                cv2.rectangle(frame_rgb, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (50, 50, 50), -1)
                filled_width = int(bar_width * (percentage / 100))
                
                # Phase별 색상
                phase_color = {
                    'left_stance': (0, 200, 0), 'right_stance': (200, 0, 0),
                    'double_stance': (200, 50, 50), 'double_support': (200, 50, 50)
                }.get(phase, (100, 100, 100))
                
                cv2.rectangle(frame_rgb, (bar_x, bar_y), (bar_x + filled_width, bar_y + bar_height), phase_color, -1)
                
                y_offset += 30
    
    def calculate_phase_statistics(self, support_labels):
        """보행 phase 통계 계산"""
        stats = {}
        
        for label in support_labels:
            phase = label.get('phase', 'unknown')
            start_frame = label.get('start_frame', 0)
            end_frame = label.get('end_frame', 0)
            duration = (end_frame - start_frame) / self.fps
            
            if phase not in stats:
                stats[phase] = {'count': 0, 'total_duration': 0, 'frames': []}
            
            stats[phase]['count'] += 1
            stats[phase]['total_duration'] += duration
            stats[phase]['frames'].append((start_frame, end_frame))
        
        return stats
    
    # ============== 보폭 추론 시각화 기능 (Task 5) ==============
    
    def __init_stride_tracking(self):
        """보폭 추적 데이터 초기화"""
        if not hasattr(self, 'stride_data'):
            self.stride_data = {
                'left_foot_positions': [],    # 왼발 위치 히스토리
                'right_foot_positions': [],   # 오른발 위치 히스토리
                'detected_strides': [],       # 감지된 보폭들
                'current_stride': None,       # 현재 진행 중인 보폭
                'stride_stats': {            # 보폭 통계
                    'total_count': 0,
                    'avg_length': 0,
                    'max_length': 0,
                    'min_length': float('inf'),
                    'left_strides': [],
                    'right_strides': []
                }
            }
    
    def update_stride_tracking(self, joint_coords):
        """보폭 추적 데이터 업데이트"""
        self.__init_stride_tracking()
        
        # 현재 프레임의 발목 위치
        left_ankle = joint_coords.get('left_ankle')
        right_ankle = joint_coords.get('right_ankle')
        
        current_frame_time = self.current_frame / self.fps
        
        # 발목 위치 기록 (가시성 확인)
        if left_ankle and left_ankle['visibility'] > 0.6:
            self.stride_data['left_foot_positions'].append({
                'x': left_ankle['x'], 'y': left_ankle['y'], 
                'frame': self.current_frame, 'time': current_frame_time
            })
            
        if right_ankle and right_ankle['visibility'] > 0.6:
            self.stride_data['right_foot_positions'].append({
                'x': right_ankle['x'], 'y': right_ankle['y'], 
                'frame': self.current_frame, 'time': current_frame_time
            })
        
        # 히스토리 길이 제한 (성능 최적화)
        max_history = 100
        if len(self.stride_data['left_foot_positions']) > max_history:
            self.stride_data['left_foot_positions'] = self.stride_data['left_foot_positions'][-max_history:]
        if len(self.stride_data['right_foot_positions']) > max_history:
            self.stride_data['right_foot_positions'] = self.stride_data['right_foot_positions'][-max_history:]
        
        # 보폭 감지 및 계산
        self.detect_stride_events()
    
    def detect_stride_events(self):
        """보폭 이벤트 감지 (heel strike 기반)"""
        # 최소 위치 데이터가 있어야 분석 가능
        if len(self.stride_data['left_foot_positions']) < 10 or len(self.stride_data['right_foot_positions']) < 10:
            return
        
        left_positions = self.stride_data['left_foot_positions']
        right_positions = self.stride_data['right_foot_positions']
        
        # 최근 움직임 분석 (마지막 20프레임)
        recent_left = left_positions[-20:] if len(left_positions) >= 20 else left_positions
        recent_right = right_positions[-20:] if len(right_positions) >= 20 else right_positions
        
        # Heel strike 감지 (Y좌표 최저점과 속도 변화)
        left_heel_strike = self.detect_heel_strike(recent_left, 'left')
        right_heel_strike = self.detect_heel_strike(recent_right, 'right')
        
        # 새로운 보폭 시작 감지
        if left_heel_strike:
            self.start_new_stride('left', left_heel_strike)
        if right_heel_strike:
            self.start_new_stride('right', right_heel_strike)
        
        # 현재 보폭 업데이트
        self.update_current_stride()
    
    def detect_heel_strike(self, positions, foot_side):
        """Heel strike 감지 (발뒤꿈치 착지)"""
        if len(positions) < 5:
            return None
        
        # Y좌표 변화 분석 (아래쪽이 큰 값)
        y_coords = [pos['y'] for pos in positions]
        
        # 최근 5프레임에서 최대 Y값 (가장 아래쪽) 찾기
        if len(y_coords) >= 5:
            recent_max_y = max(y_coords[-5:])
            max_y_index = None
            
            for i, y in enumerate(y_coords[-5:]):
                if y == recent_max_y:
                    max_y_index = len(y_coords) - 5 + i
                    break
            
            # Heel strike 조건:
            # 1. 최근 최저점(최대 Y값)이어야 함
            # 2. 이전 프레임들보다 아래쪽에 있어야 함
            if max_y_index is not None and max_y_index == len(y_coords) - 1:
                # 추가 검증: 이전 몇 프레임이 위쪽에 있었는지 확인
                if len(y_coords) >= 3:
                    prev_y_avg = sum(y_coords[-4:-1]) / 3  # 직전 3프레임 평균
                    if recent_max_y > prev_y_avg + 5:  # 5픽셀 이상 차이
                        return positions[-1]  # 현재 위치 반환
        
        return None
    
    def start_new_stride(self, foot_side, heel_strike_pos):
        """새로운 보폭 시작"""
        # 이전 보폭이 있다면 완료 처리
        if self.stride_data['current_stride']:
            self.complete_current_stride()
        
        # 새 보폭 시작
        self.stride_data['current_stride'] = {
            'start_foot': foot_side,
            'start_position': heel_strike_pos,
            'start_time': heel_strike_pos['time'],
            'end_position': None,
            'end_time': None,
            'length': 0,
            'duration': 0
        }
    
    def update_current_stride(self):
        """현재 진행 중인 보폭 업데이트"""
        if not self.stride_data['current_stride']:
            return
        
        # 반대편 발의 최신 위치를 end_position으로 업데이트
        current_stride = self.stride_data['current_stride']
        start_foot = current_stride['start_foot']
        
        if start_foot == 'left' and self.stride_data['right_foot_positions']:
            # 왼발 시작 → 오른발 위치가 끝점
            latest_right = self.stride_data['right_foot_positions'][-1]
            current_stride['end_position'] = latest_right
            current_stride['end_time'] = latest_right['time']
        elif start_foot == 'right' and self.stride_data['left_foot_positions']:
            # 오른발 시작 → 왼발 위치가 끝점
            latest_left = self.stride_data['left_foot_positions'][-1]
            current_stride['end_position'] = latest_left
            current_stride['end_time'] = latest_left['time']
        
        # 보폭 길이 계산
        if current_stride['end_position']:
            start_pos = current_stride['start_position']
            end_pos = current_stride['end_position']
            
            # 픽셀 거리 계산
            pixel_distance = ((end_pos['x'] - start_pos['x'])**2 + (end_pos['y'] - start_pos['y'])**2)**0.5
            
            # 실제 거리로 변환 (대략적인 스케일링 - 보정 필요)
            # 여기서는 픽셀을 cm로 변환하는 간단한 스케일링 사용
            cm_per_pixel = 0.5  # 대략적인 값 (실제로는 카메라 거리와 해상도에 따라 조정)
            current_stride['length'] = pixel_distance * cm_per_pixel
            current_stride['duration'] = current_stride['end_time'] - current_stride['start_time']
    
    def complete_current_stride(self):
        """현재 보폭 완료 및 저장"""
        if not self.stride_data['current_stride']:
            return
        
        stride = self.stride_data['current_stride']
        
        # 완성된 보폭만 저장 (최소 길이 조건)
        if stride['length'] > 10:  # 10cm 이상
            self.stride_data['detected_strides'].append(stride.copy())
            
            # 통계 업데이트
            stats = self.stride_data['stride_stats']
            stats['total_count'] += 1
            
            # 평균 계산
            all_lengths = [s['length'] for s in self.stride_data['detected_strides']]
            stats['avg_length'] = sum(all_lengths) / len(all_lengths)
            stats['max_length'] = max(all_lengths)
            stats['min_length'] = min(all_lengths)
            
            # 좌우 분류
            if stride['start_foot'] == 'left':
                stats['left_strides'].append(stride['length'])
            else:
                stats['right_strides'].append(stride['length'])
        
        # 현재 보폭 초기화
        self.stride_data['current_stride'] = None
    
    def draw_stride_visualization(self, frame_rgb, joint_coords):
        """보폭 시각화 메인 함수"""
        if not hasattr(self, 'show_stride_info') or not self.show_stride_info:
            return
        
        # 보폭 추적 초기화
        if not hasattr(self, 'stride_data'):
            self.stride_data = {
                'left_foot_positions': [],
                'right_foot_positions': [],
                'detected_strides': [],
                'current_stride': None
            }
        
        # 현재 발목 위치 기록
        if joint_coords:
            self.update_stride_positions(joint_coords)
        
        # 시각화 요소들
        self.draw_foot_trajectories(frame_rgb)
        self.draw_stride_measurements(frame_rgb)
        self.draw_stride_info_panel(frame_rgb)
        
        # 고급 분석 (선택적)
        if hasattr(self, 'show_advanced_stride') and self.show_advanced_stride:
            self.draw_advanced_stride_analysis(frame_rgb)
    
    def update_stride_positions(self, joint_coords):
        """발목 위치 업데이트"""
        left_ankle = joint_coords.get('left_ankle')
        right_ankle = joint_coords.get('right_ankle')
        
        current_time = self.current_frame / self.fps
        
        # 왼발 위치 기록
        if left_ankle and left_ankle['visibility'] > 0.6:
            self.stride_data['left_foot_positions'].append({
                'x': left_ankle['x'], 'y': left_ankle['y'], 'time': current_time
            })
            
        # 오른발 위치 기록
        if right_ankle and right_ankle['visibility'] > 0.6:
            self.stride_data['right_foot_positions'].append({
                'x': right_ankle['x'], 'y': right_ankle['y'], 'time': current_time
            })
        
        # 히스토리 길이 제한 (성능 최적화)
        max_history = 50
        if len(self.stride_data['left_foot_positions']) > max_history:
            self.stride_data['left_foot_positions'] = self.stride_data['left_foot_positions'][-max_history:]
        if len(self.stride_data['right_foot_positions']) > max_history:
            self.stride_data['right_foot_positions'] = self.stride_data['right_foot_positions'][-max_history:]
    
    def draw_foot_trajectories(self, frame_rgb):
        """발 궤적 그리기 (향상된 버전)"""
        # 왼발 궤적 (초록색)
        left_positions = self.stride_data.get('left_foot_positions', [])
        if len(left_positions) > 1:
            for i in range(1, len(left_positions)):
                alpha = i / len(left_positions)
                thickness = max(1, int(3 * alpha))
                intensity = int(100 + 155 * alpha)
                
                prev_pos = left_positions[i-1]
                curr_pos = left_positions[i]
                
                cv2.line(frame_rgb, (prev_pos['x'], prev_pos['y']), 
                        (curr_pos['x'], curr_pos['y']), (0, intensity, 0), thickness)
        
        # 오른발 궤적 (빨간색)
        right_positions = self.stride_data.get('right_foot_positions', [])
        if len(right_positions) > 1:
            for i in range(1, len(right_positions)):
                alpha = i / len(right_positions)
                thickness = max(1, int(3 * alpha))
                intensity = int(100 + 155 * alpha)
                
                prev_pos = right_positions[i-1]
                curr_pos = right_positions[i]
                
                cv2.line(frame_rgb, (prev_pos['x'], prev_pos['y']), 
                        (curr_pos['x'], curr_pos['y']), (intensity, 0, 0), thickness)
    
    def draw_stride_measurements(self, frame_rgb):
        """보폭 측정값 시각화"""
        left_positions = self.stride_data.get('left_foot_positions', [])
        right_positions = self.stride_data.get('right_foot_positions', [])
        
        # 최신 위치들 간의 거리 계산
        if left_positions and right_positions:
            latest_left = left_positions[-1]
            latest_right = right_positions[-1]
            
            # 현재 두 발 사이 거리
            distance = ((latest_right['x'] - latest_left['x'])**2 + 
                       (latest_right['y'] - latest_left['y'])**2)**0.5
            
            # cm로 변환 (대략적)
            distance_cm = distance * 0.5  # 픽셀당 0.5cm 가정
            
            # 연결선 그리기
            cv2.line(frame_rgb, (latest_left['x'], latest_left['y']), 
                    (latest_right['x'], latest_right['y']), (0, 255, 255), 3)
            
            # 거리 표시
            mid_x = (latest_left['x'] + latest_right['x']) // 2
            mid_y = (latest_left['y'] + latest_right['y']) // 2
            
            distance_text = f"{distance_cm:.1f}cm"
            cv2.putText(frame_rgb, distance_text, (mid_x - 30, mid_y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    
    def draw_stride_info_panel(self, frame_rgb):
        """보폭 정보 패널"""
        height, width = frame_rgb.shape[:2]
        
        # 패널 위치
        panel_x = width - 250
        panel_y = height - 200
        panel_width = 230
        panel_height = 120
        
        # 반투명 배경
        overlay = frame_rgb.copy()
        cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.8, frame_rgb, 0.2, 0, frame_rgb)
        
        # 테두리
        cv2.rectangle(frame_rgb, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), (0, 255, 255), 2)
        
        # 제목
        cv2.putText(frame_rgb, "📏 Stride Analysis", (panel_x + 10, panel_y + 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # 통계 정보
        left_count = len(self.stride_data.get('left_foot_positions', []))
        right_count = len(self.stride_data.get('right_foot_positions', []))
        
        info_lines = [
            f"Left steps: {left_count}",
            f"Right steps: {right_count}",
            f"Total tracking: {left_count + right_count}"
        ]
        
        for i, line in enumerate(info_lines):
            cv2.putText(frame_rgb, line, (panel_x + 15, panel_y + 50 + i * 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    def draw_advanced_stride_analysis(self, frame_rgb):
        """고급 보폭 분석 패널 (좌측 상단)"""
        if not hasattr(self, 'stride_data') or not self.stride_data.get('left_foot_positions'):
            return
            
        height, width = frame_rgb.shape[:2]
        
        # 패널 위치 (좌측 상단)
        panel_x = 20
        panel_y = 20
        panel_width = 280
        panel_height = 200
        
        # 반투명 배경
        overlay = frame_rgb.copy()
        cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.85, frame_rgb, 0.15, 0, frame_rgb)
        
        # 테두리 및 제목
        cv2.rectangle(frame_rgb, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), (0, 255, 255), 2)
        cv2.putText(frame_rgb, "🚶 Advanced Stride Analysis", (panel_x + 10, panel_y + 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # 실시간 속도 계산
        left_positions = self.stride_data['left_foot_positions']
        right_positions = self.stride_data['right_foot_positions']
        
        # 최근 움직임 분석
        if len(left_positions) >= 5:
            recent_left = left_positions[-5:]
            left_speed = self.calculate_movement_speed(recent_left)
            
            # 왼발 속도 정보
            cv2.putText(frame_rgb, f"Left foot speed: {left_speed:.1f} px/s", 
                       (panel_x + 15, panel_y + 55),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
            
            # 속도 바 표시
            speed_bar_width = int(min(200, left_speed * 2))
            cv2.rectangle(frame_rgb, (panel_x + 15, panel_y + 65), 
                         (panel_x + 15 + speed_bar_width, panel_y + 75), (0, 255, 0), -1)
        
        if len(right_positions) >= 5:
            recent_right = right_positions[-5:]
            right_speed = self.calculate_movement_speed(recent_right)
            
            # 오른발 속도 정보
            cv2.putText(frame_rgb, f"Right foot speed: {right_speed:.1f} px/s", 
                       (panel_x + 15, panel_y + 95),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 0), 1)
            
            # 속도 바 표시
            speed_bar_width = int(min(200, right_speed * 2))
            cv2.rectangle(frame_rgb, (panel_x + 15, panel_y + 105), 
                         (panel_x + 15 + speed_bar_width, panel_y + 115), (255, 0, 0), -1)
        
        # 보폭 대칭성 분석
        if left_positions and right_positions:
            symmetry_score = self.calculate_stride_symmetry()
            
            cv2.putText(frame_rgb, f"Symmetry: {symmetry_score:.1f}%", 
                       (panel_x + 15, panel_y + 135),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
            
            # 대칭성 평가 텍스트
            if symmetry_score > 80:
                symmetry_text = "Excellent"
                color = (0, 255, 0)
            elif symmetry_score > 60:
                symmetry_text = "Good"
                color = (0, 200, 200)
            else:
                symmetry_text = "Needs improvement"
                color = (0, 100, 255)
                
            cv2.putText(frame_rgb, symmetry_text, (panel_x + 140, panel_y + 135),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # 보행 리듬 분석
        rhythm_score = self.analyze_gait_rhythm()
        cv2.putText(frame_rgb, f"Rhythm consistency: {rhythm_score:.1f}%", 
                   (panel_x + 15, panel_y + 165),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 255), 1)
    
    def calculate_movement_speed(self, positions):
        """움직임 속도 계산 (픽셀/초)"""
        if len(positions) < 2:
            return 0
        
        total_distance = 0
        total_time = 0
        
        for i in range(1, len(positions)):
            # 거리 계산
            dx = positions[i]['x'] - positions[i-1]['x']
            dy = positions[i]['y'] - positions[i-1]['y']
            distance = (dx**2 + dy**2)**0.5
            
            # 시간 차이
            time_diff = positions[i]['time'] - positions[i-1]['time']
            
            total_distance += distance
            total_time += time_diff
        
        return total_distance / total_time if total_time > 0 else 0
    
    def calculate_stride_symmetry(self):
        """보폭 대칭성 계산"""
        left_positions = self.stride_data.get('left_foot_positions', [])
        right_positions = self.stride_data.get('right_foot_positions', [])
        
        if len(left_positions) < 10 or len(right_positions) < 10:
            return 50.0  # 기본값
        
        # 최근 10개 위치의 이동 패턴 분석
        recent_left = left_positions[-10:]
        recent_right = right_positions[-10:]
        
        left_variance = self.calculate_position_variance(recent_left)
        right_variance = self.calculate_position_variance(recent_right)
        
        # 대칭성 점수 (0-100%)
        if left_variance + right_variance == 0:
            return 100.0
        
        symmetry = 100 - min(100, abs(left_variance - right_variance) / (left_variance + right_variance) * 100)
        return max(0, symmetry)
    
    def calculate_position_variance(self, positions):
        """위치 분산 계산"""
        if len(positions) < 2:
            return 0
        
        x_coords = [pos['x'] for pos in positions]
        y_coords = [pos['y'] for pos in positions]
        
        x_mean = sum(x_coords) / len(x_coords)
        y_mean = sum(y_coords) / len(y_coords)
        
        variance = sum((x - x_mean)**2 + (y - y_mean)**2 for x, y in zip(x_coords, y_coords)) / len(positions)
        return variance**0.5
    
    def analyze_gait_rhythm(self):
        """보행 리듬 분석"""
        left_positions = self.stride_data.get('left_foot_positions', [])
        right_positions = self.stride_data.get('right_foot_positions', [])
        
        if len(left_positions) < 15 or len(right_positions) < 15:
            return 50.0
        
        # 최근 움직임의 일관성 평가
        recent_left = left_positions[-15:]
        recent_right = right_positions[-15:]
        
        left_intervals = []
        right_intervals = []
        
        # 시간 간격 계산
        for i in range(1, len(recent_left)):
            interval = recent_left[i]['time'] - recent_left[i-1]['time']
            left_intervals.append(interval)
        
        for i in range(1, len(recent_right)):
            interval = recent_right[i]['time'] - recent_right[i-1]['time']
            right_intervals.append(interval)
        
        # 일관성 계산 (간격의 표준편차가 작을수록 높은 점수)
        if left_intervals and right_intervals:
            left_std = self.calculate_std(left_intervals)
            right_std = self.calculate_std(right_intervals)
            avg_std = (left_std + right_std) / 2
            
            # 점수 변환 (0-100%)
            consistency = max(0, 100 - avg_std * 1000)  # 표준편차에 따른 점수
            return min(100, consistency)
        
        return 50.0
    
    def calculate_std(self, values):
        """표준편차 계산"""
        if len(values) < 2:
            return 0
        
        mean = sum(values) / len(values)
        variance = sum((x - mean)**2 for x in values) / len(values)
        return variance**0.5

    # ============== UI 통합 및 최적화 (Task 6) ==============
    
    def init_integrated_ui_system(self):
        """통합 UI 시스템 초기화"""
        # 시각화 상태 관리
        self.visualization_state = {
            'rendering_enabled': True,
            'performance_mode': False,  # 성능 우선 모드
            'last_render_time': 0,
            'render_frequency': 30,     # FPS 제한
            'error_count': 0,
            'max_errors': 5
        }
        
        # 통합 옵션 그룹
        self.visualization_groups = {
            'skeleton': {
                'enabled': True,
                'options': ['show_joints', 'show_joint_labels', 'show_joint_coords', 
                           'show_ankle_trajectory', 'show_joint_angles'],
                'performance_impact': 'medium'
            },
            'gait_analysis': {
                'enabled': True,
                'options': ['show_support_labels', 'show_gait_cycle', 'show_phase_analysis'],
                'performance_impact': 'high'
            },
            'stride_analysis': {
                'enabled': True,
                'options': ['show_stride_info', 'show_advanced_stride'],
                'performance_impact': 'medium'
            }
        }
        
        # 렌더링 최적화 설정
        self.optimization_settings = {
            'skip_frames': 1,           # 프레임 스킵 (성능 모드)
            'reduce_quality': False,    # 품질 저하 모드
            'cache_calculations': True, # 계산 결과 캐싱
            'batch_rendering': True     # 배치 렌더링
        }
    
    def update_visualization_performance(self):
        """시각화 성능 모니터링 및 자동 조정"""
        current_time = time.time()
        
        # 렌더링 빈도 체크
        if hasattr(self, 'last_render_time'):
            render_interval = current_time - self.last_render_time
            expected_interval = 1.0 / self.visualization_state['render_frequency']
            
            # 성능이 떨어지면 자동 최적화
            if render_interval > expected_interval * 1.5:
                self.enable_performance_mode()
            elif render_interval < expected_interval * 0.8:
                self.disable_performance_mode()
        
        self.visualization_state['last_render_time'] = current_time
    
    def enable_performance_mode(self):
        """성능 우선 모드 활성화"""
        if not self.visualization_state['performance_mode']:
            self.visualization_state['performance_mode'] = True
            self.optimization_settings['skip_frames'] = 2
            self.optimization_settings['reduce_quality'] = True
            
            # 일부 고비용 기능 비활성화
            if hasattr(self, 'show_ankle_trajectory'):
                self.show_ankle_trajectory = False
            if hasattr(self, 'show_phase_analysis'):
                self.show_phase_analysis = False
            
            print("🚀 성능 모드 활성화: 일부 기능이 최적화되었습니다")
    
    def disable_performance_mode(self):
        """성능 우선 모드 비활성화"""
        if self.visualization_state['performance_mode']:
            self.visualization_state['performance_mode'] = False
            self.optimization_settings['skip_frames'] = 1
            self.optimization_settings['reduce_quality'] = False
            
            # 기능 재활성화
            if hasattr(self, 'show_ankle_trajectory'):
                self.show_ankle_trajectory = True
            if hasattr(self, 'show_phase_analysis'):
                self.show_phase_analysis = True
            
            print("✨ 일반 모드 복원: 모든 기능이 활성화되었습니다")
    
    def safe_render_with_error_handling(self, render_func, *args, **kwargs):
        """안전한 렌더링 (에러 처리 포함)"""
        try:
            render_func(*args, **kwargs)
            # 성공 시 에러 카운터 리셋
            self.visualization_state['error_count'] = max(0, self.visualization_state['error_count'] - 1)
        except Exception as e:
            self.visualization_state['error_count'] += 1
            print(f"⚠️ 렌더링 오류: {render_func.__name__} - {str(e)}")
            
            # 너무 많은 에러 발생 시 해당 기능 비활성화
            if self.visualization_state['error_count'] >= self.visualization_state['max_errors']:
                print(f"❌ {render_func.__name__} 기능을 임시 비활성화합니다")
                return False
        
        return True
    
    def render_integrated_overlays(self, frame_rgb, pose_results=None):
        """통합 오버레이 렌더링 (최적화된)"""
        if not self.visualization_state['rendering_enabled']:
            return frame_rgb
        
        # 성능 모니터링
        self.update_visualization_performance()
        
        # 프레임 스킵 (성능 모드)
        if (self.visualization_state['performance_mode'] and 
            self.current_frame % self.optimization_settings['skip_frames'] != 0):
            return frame_rgb
        
        height, width = frame_rgb.shape[:2]
        current_time = self.current_frame / self.fps
        
        # 1. 골격 시각화 그룹
        if self.visualization_groups['skeleton']['enabled']:
            if pose_results and self.show_joints:
                self.safe_render_with_error_handling(
                    self.draw_enhanced_skeleton, frame_rgb, pose_results
                )
        
        # 2. 보행 분석 그룹
        if self.visualization_groups['gait_analysis']['enabled']:
            support_labels = self.session_manager.external_support_labels
            
            # 지지 라벨 표시
            if support_labels and self.show_support_labels:
                frame_rgb = self.safe_render_support_labels(frame_rgb, support_labels, current_time, height)
            
            # 보행 주기 다이어그램
            if support_labels and self.show_gait_cycle:
                self.safe_render_with_error_handling(
                    self.draw_gait_cycle_diagram, frame_rgb, support_labels, current_time
                )
            
            # Phase 분석 패널
            if support_labels and self.show_phase_analysis:
                self.safe_render_with_error_handling(
                    self.draw_phase_analysis_panel, frame_rgb, support_labels, current_time
                )
        
        # 3. 보폭 분석 그룹
        if self.visualization_groups['stride_analysis']['enabled'] and self.show_stride_info:
            joint_coords = self.extract_joint_coordinates(pose_results, height, width)
            self.safe_render_with_error_handling(
                self.draw_stride_visualization, frame_rgb, joint_coords
            )
        
        # 4. 통합 상태 표시
        self.draw_integrated_status_panel(frame_rgb)
        
        return frame_rgb
    
    def safe_render_support_labels(self, frame_rgb, support_labels, current_time, height):
        """안전한 지지 라벨 렌더링"""
        try:
            # 기존 draw_support_labels 기능을 안전하게 호출
            if support_labels:
                width = frame_rgb.shape[1]
                
                # 현재 라벨 찾기
                current_label = None
                for label in support_labels:
                    start_time = label.get('start_frame', 0) / self.fps
                    end_time = label.get('end_frame', 0) / self.fps
                    if start_time <= current_time <= end_time:
                        current_label = label
                        break
                
                if current_label:
                    # 메인 stance 표시 (상단)
                    self.draw_main_stance_display(frame_rgb, current_label, support_labels, current_time, height)
                    
                    # 타임라인 (하단)
                    self.draw_gait_timeline(frame_rgb, support_labels, current_time, width, height)
                    
                    # 상세 정보 패널 (좌측)
                    self.draw_stance_details_panel(frame_rgb, current_label, support_labels, current_time, height)
                else:
                    # 라벨이 없을 때 안내 메시지
                    self.draw_no_labels_message(frame_rgb, width, height)
        
        except Exception as e:
            print(f"⚠️ 지지 라벨 렌더링 오류: {str(e)}")
        
        return frame_rgb
    
    def extract_joint_coordinates(self, pose_results, height, width):
        """관절 좌표 추출 (최적화된)"""
        joint_coords = {}
        
        if not pose_results or not pose_results.pose_landmarks:
            return joint_coords
        
        landmarks = pose_results.pose_landmarks.landmark
        
        # 필요한 관절만 추출 (성능 최적화)
        joint_mappings = {
            'left_ankle': self.mp_pose.PoseLandmark.LEFT_ANKLE.value,
            'right_ankle': self.mp_pose.PoseLandmark.RIGHT_ANKLE.value,
            'left_knee': self.mp_pose.PoseLandmark.LEFT_KNEE.value,
            'right_knee': self.mp_pose.PoseLandmark.RIGHT_KNEE.value,
            'left_hip': self.mp_pose.PoseLandmark.LEFT_HIP.value,
            'right_hip': self.mp_pose.PoseLandmark.RIGHT_HIP.value,
            'left_foot_index': self.mp_pose.PoseLandmark.LEFT_FOOT_INDEX.value,
            'right_foot_index': self.mp_pose.PoseLandmark.RIGHT_FOOT_INDEX.value,
        }
        
        for joint_name, landmark_idx in joint_mappings.items():
            if landmark_idx < len(landmarks):
                landmark = landmarks[landmark_idx]
                joint_coords[joint_name] = {
                    'x': int(landmark.x * width),
                    'y': int(landmark.y * height),
                    'visibility': getattr(landmark, 'visibility', 1.0)
                }
        
        return joint_coords
    
    def draw_integrated_status_panel(self, frame_rgb):
        """통합 상태 패널 (우상단 모서리)"""
        height, width = frame_rgb.shape[:2]
        
        # 미니 상태 패널
        panel_x = width - 120
        panel_y = 10
        panel_width = 110
        panel_height = 80
        
        # 반투명 배경
        overlay = frame_rgb.copy()
        cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), (40, 40, 40), -1)
        cv2.addWeighted(overlay, 0.7, frame_rgb, 0.3, 0, frame_rgb)
        
        # 테두리
        cv2.rectangle(frame_rgb, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), (100, 100, 100), 1)
        
        # 성능 모드 표시
        if self.visualization_state['performance_mode']:
            status_text = "⚡ Performance"
            status_color = (0, 255, 255)
        else:
            status_text = "✨ Full Quality"
            status_color = (0, 255, 0)
        
        cv2.putText(frame_rgb, status_text, (panel_x + 5, panel_y + 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.3, status_color, 1)
        
        # 활성 기능 수 표시
        active_features = sum(1 for group in self.visualization_groups.values() if group['enabled'])
        cv2.putText(frame_rgb, f"Features: {active_features}/3", (panel_x + 5, panel_y + 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        
        # 에러 상태 표시
        if self.visualization_state['error_count'] > 0:
            cv2.putText(frame_rgb, f"Errors: {self.visualization_state['error_count']}", 
                       (panel_x + 5, panel_y + 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 100, 255), 1)
    
    def process_frame_optimized(self, frame):
        """최적화된 프레임 처리 (통합 UI 시스템)"""
        if not hasattr(self, 'visualization_state'):
            self.init_integrated_ui_system()
        
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # 패딩 추가하여 정보 표시 공간 확보
        padded_frame = self.create_padded_frame(frame_rgb)
        if padded_frame is None:
            padded_frame = frame_rgb
        
        # MediaPipe 관절 추정 (필요시에만)
        pose_results = None
        if (self.show_joints or self.show_stride_info) and MEDIAPIPE_AVAILABLE:
            try:
                # 패딩된 프레임에서 원본 비디오 영역만 분석
                original_width = frame_rgb.shape[1]
                padding_width = 300
                video_region = padded_frame[:, padding_width:padding_width + original_width]
                pose_results = self.pose.process(video_region)
            except Exception as e:
                print(f"⚠️ MediaPipe 처리 오류: {str(e)}")
                pose_results = None
        
        # 통합 오버레이 렌더링 (원본 비디오 영역에만)
        original_width = frame_rgb.shape[1]
        padding_width = 300
        video_region = padded_frame[:, padding_width:padding_width + original_width]
        video_region = self.render_integrated_overlays(video_region, pose_results)
        padded_frame[:, padding_width:padding_width + original_width] = video_region
        
        return cv2.cvtColor(padded_frame, cv2.COLOR_RGB2BGR)
    
    def draw_support_labels(self, frame_rgb):
        """지지 라벨 표시 (기본 버전)"""
        if not self.session_manager.external_support_labels:
            return frame_rgb
        
        height, width = frame_rgb.shape[:2]
        current_time = self.current_frame / self.fps
        
        # 현재 시간에 해당하는 라벨 찾기
        current_label = None
        for label in self.session_manager.external_support_labels:
            start_time = label.get('start_frame', 0) / self.fps
            end_time = label.get('end_frame', 0) / self.fps
            if start_time <= current_time <= end_time:
                current_label = label
                break
        
        if current_label:
            phase = current_label.get('phase', 'unknown')
            
            # 상단 중앙에 현재 phase 표시
            phase_text = phase.replace('_', ' ').upper()
            text_size = cv2.getTextSize(phase_text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)[0]
            text_x = (width - text_size[0]) // 2
            text_y = 50
            
            # 배경
            bg_x = text_x - 20
            bg_y = text_y - 35
            bg_width = text_size[0] + 40
            bg_height = 50
            
            # Phase별 색상
            phase_colors = {
                'left_stance': (0, 255, 0),
                'right_stance': (255, 0, 0),
                'double_stance': (255, 255, 0),
                'double_support': (255, 255, 0),
                'swing_left': (100, 255, 100),
                'swing_right': (100, 100, 255)
            }
            
            color = phase_colors.get(phase, (255, 255, 255))
            
            # 반투명 배경
            overlay = frame_rgb.copy()
            cv2.rectangle(overlay, (bg_x, bg_y), (bg_x + bg_width, bg_y + bg_height), (30, 30, 30), -1)
            cv2.addWeighted(overlay, 0.7, frame_rgb, 0.3, 0, frame_rgb)
            
            # 테두리 및 텍스트
            cv2.rectangle(frame_rgb, (bg_x, bg_y), (bg_x + bg_width, bg_y + bg_height), color, 2)
            cv2.putText(frame_rgb, phase_text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
        
        return frame_rgb
    
    def draw_main_stance_display(self, frame_rgb, current_label, support_labels, current_time, height):
        """메인 stance 표시 (상단 중앙)"""
        width = frame_rgb.shape[1]
        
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
        time_text = f"Time: {current_time:.2f}s"
        cv2.putText(frame_rgb, time_text, (display_x + 10, display_y + 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    def draw_stance_details_panel(self, frame_rgb, current_label, support_labels, current_time, height):
        """상세 정보 패널 (좌측)"""
        # 패널 위치
        panel_x = 20
        panel_y = height // 3
        panel_width = 250
        panel_height = 120
        
        # 배경
        overlay = frame_rgb.copy()
        cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.85, frame_rgb, 0.15, 0, frame_rgb)
        
        # 테두리
        cv2.rectangle(frame_rgb, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), (255, 255, 255), 1)
        
        # 제목
        cv2.putText(frame_rgb, "📋 Stance Details", (panel_x + 10, panel_y + 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        # 상세 정보
        phase = current_label.get('phase', 'unknown')
        start_frame = current_label.get('start_frame', 0)
        end_frame = current_label.get('end_frame', 0)
        duration = (end_frame - start_frame) / self.fps
        
        details = [
            f"Phase: {phase}",
            f"Duration: {duration:.2f}s",
            f"Frames: {start_frame}-{end_frame}",
            f"Progress: {((current_time - start_frame/self.fps) / duration * 100):.1f}%"
        ]
        
        for i, detail in enumerate(details):
            cv2.putText(frame_rgb, detail, (panel_x + 15, panel_y + 50 + i * 18),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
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
    
    def create_padded_frame(self, frame):
        """영상에 좌우 패딩을 추가하여 정보 표시 공간 확보"""
        if frame is None:
            return None
        
        original_height, original_width = frame.shape[:2]
        
        # 패딩 크기 설정 (좌우 각각 300픽셀)
        padding_width = 300
        new_width = original_width + 2 * padding_width
        
        # 새로운 프레임 생성 (검은색 배경)
        padded_frame = np.zeros((original_height, new_width, 3), dtype=np.uint8)
        
        # 원본 영상을 중앙에 배치
        padded_frame[:, padding_width:padding_width + original_width] = frame
        
        # 좌측 패딩에 정보 표시
        self.draw_left_panel_info(padded_frame, original_height, padding_width)
        
        # 우측 패딩에 정보 표시
        self.draw_right_panel_info(padded_frame, original_height, padding_width, original_width)
        
        return padded_frame
    
    def draw_left_panel_info(self, frame, height, panel_width):
        """좌측 패널에 골격 및 보행 정보 표시"""
        panel_x = 10
        y_offset = 20
        
        # 제목
        cv2.putText(frame, "🦴 Skeleton & Gait Info", (panel_x, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        y_offset += 40
        
        # 현재 상태 정보
        if hasattr(self, 'visualization_state'):
            state = self.visualization_state
            
            # 성능 모드
            mode_text = "⚡ Performance" if state['performance_mode'] else "✨ Full Quality"
            mode_color = (0, 255, 255) if state['performance_mode'] else (0, 255, 0)
            cv2.putText(frame, f"Mode: {mode_text}", (panel_x, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, mode_color, 1)
            y_offset += 25
            
            # 에러 카운트
            error_color = (0, 0, 255) if state['error_count'] > 0 else (0, 255, 0)
            cv2.putText(frame, f"Errors: {state['error_count']}", (panel_x, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, error_color, 1)
            y_offset += 35
        
        # 활성 기능 목록
        cv2.putText(frame, "Active Features:", (panel_x, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
        y_offset += 25
        
        # 기능별 상태
        features = [
            ("🦴 Skeleton", self.show_joints),
            ("🏷️ Labels", self.show_support_labels),
            ("🔄 Gait Cycle", self.show_gait_cycle),
            ("🚶 Stride", self.show_stride_info),
            ("📊 Analytics", self.show_advanced_stride)
        ]
        
        for feature_name, is_active in features:
            color = (0, 255, 0) if is_active else (100, 100, 100)
            status = "ON" if is_active else "OFF"
            cv2.putText(frame, f"{feature_name}: {status}", (panel_x, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            y_offset += 20
        
        # 현재 프레임 정보
        y_offset += 20
        cv2.putText(frame, "Frame Info:", (panel_x, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
        y_offset += 25
        
        frame_info = [
            f"Current: {self.current_frame}",
            f"Total: {self.total_frames}",
            f"FPS: {self.fps:.1f}",
            f"Time: {self.current_frame/self.fps:.2f}s"
        ]
        
        for info in frame_info:
            cv2.putText(frame, info, (panel_x, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            y_offset += 18
    
    def draw_right_panel_info(self, frame, height, panel_width, video_width):
        """우측 패널에 보폭 및 통계 정보 표시"""
        panel_x = video_width + panel_width + 10
        y_offset = 20
        
        # 제목
        cv2.putText(frame, "📊 Stride & Statistics", (panel_x, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 100, 255), 2)
        y_offset += 40
        
        # 보폭 정보
        if hasattr(self, 'stride_data') and self.stride_data:
            left_steps = len(self.stride_data.get('left_foot_positions', []))
            right_steps = len(self.stride_data.get('right_foot_positions', []))
            
            cv2.putText(frame, "Step Count:", (panel_x, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
            y_offset += 25
            
            cv2.putText(frame, f"Left: {left_steps}", (panel_x, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            y_offset += 20
            
            cv2.putText(frame, f"Right: {right_steps}", (panel_x, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
            y_offset += 20
            
            cv2.putText(frame, f"Total: {left_steps + right_steps}", (panel_x, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y_offset += 35
        
        # 세션 정보
        if self.session_manager:
            cv2.putText(frame, "Session Status:", (panel_x, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
            y_offset += 25
            
            progress, message = self.session_manager.get_session_status()
            status_color = (0, 255, 0) if progress == 3 else (255, 165, 0) if progress > 0 else (255, 0, 0)
            
            # 메시지를 여러 줄로 나누어 표시
            words = message.split()
            current_line = ""
            max_width = 25  # 대략적인 문자 수 제한
            
            for word in words:
                if len(current_line + word) < max_width:
                    current_line += word + " "
                else:
                    if current_line:
                        cv2.putText(frame, current_line.strip(), (panel_x, y_offset),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, status_color, 1)
                        y_offset += 18
                    current_line = word + " "
            
            if current_line:
                cv2.putText(frame, current_line.strip(), (panel_x, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, status_color, 1)
                y_offset += 25
        
        # 라벨 정보
        if self.session_manager and self.session_manager.external_support_labels:
            cv2.putText(frame, "Label Info:", (panel_x, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
            y_offset += 25
            
            labels = self.session_manager.external_support_labels
            cv2.putText(frame, f"Total Labels: {len(labels)}", (panel_x, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            y_offset += 18
            
            # 현재 라벨
            current_time = self.current_frame / self.fps
            current_label = None
            for label in labels:
                start_time = label.get('start_frame', 0) / self.fps
                end_time = label.get('end_frame', 0) / self.fps
                if start_time <= current_time <= end_time:
                    current_label = label
                    break
            
            if current_label:
                phase = current_label.get('phase', 'unknown')
                cv2.putText(frame, f"Current: {phase}", (panel_x, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
            else:
                cv2.putText(frame, "Current: No label", (panel_x, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)


class VideoValidationWidget(QWidget):
    """비디오 검증 위젯 - 통합 제어 시스템"""
    
    def __init__(self):
        super().__init__()
        self.session_manager = SessionManager()
        self.init_ui()
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_video)
        self.playing = False
        
    def init_ui(self):
        """UI 초기화"""
        layout = QVBoxLayout(self)
        
        # 세션 상태 패널
        self.add_session_status_panel(layout)
        
        # 비디오 플레이어
        self.video_player = VideoPlayer(self.session_manager)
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
        
        # 상세 옵션
        detail_layout = QVBoxLayout()
        
        # 골격 옵션
        skeleton_options = QHBoxLayout()
        self.joints_check = QCheckBox("관절 표시")
        self.joints_check.setChecked(True)
        self.joints_check.toggled.connect(lambda x: setattr(self.video_player, 'show_joints', x))
        
        self.joint_labels_check = QCheckBox("관절 라벨")
        self.joint_labels_check.setChecked(True)
        self.joint_labels_check.toggled.connect(lambda x: setattr(self.video_player, 'show_joint_labels', x))
        
        self.ankle_trajectory_check = QCheckBox("발목 궤적")
        self.ankle_trajectory_check.setChecked(True)
        self.ankle_trajectory_check.toggled.connect(lambda x: setattr(self.video_player, 'show_ankle_trajectory', x))
        
        skeleton_options.addWidget(self.joints_check)
        skeleton_options.addWidget(self.joint_labels_check)
        skeleton_options.addWidget(self.ankle_trajectory_check)
        skeleton_options.addStretch()
        
        # 보행 옵션
        gait_options = QHBoxLayout()
        self.labels_check = QCheckBox("지지 라벨")
        self.labels_check.setChecked(True)
        self.labels_check.toggled.connect(lambda x: setattr(self.video_player, 'show_support_labels', x))
        
        self.gait_cycle_check = QCheckBox("보행 주기")
        self.gait_cycle_check.setChecked(True)
        self.gait_cycle_check.toggled.connect(lambda x: setattr(self.video_player, 'show_gait_cycle', x))
        
        self.phase_analysis_check = QCheckBox("Phase 분석")
        self.phase_analysis_check.setChecked(True)
        self.phase_analysis_check.toggled.connect(lambda x: setattr(self.video_player, 'show_phase_analysis', x))
        
        gait_options.addWidget(self.labels_check)
        gait_options.addWidget(self.gait_cycle_check)
        gait_options.addWidget(self.phase_analysis_check)
        gait_options.addStretch()
        
        # 보폭 옵션
        stride_options = QHBoxLayout()
        self.stride_check = QCheckBox("보폭 정보")
        self.stride_check.setChecked(True)
        self.stride_check.toggled.connect(lambda x: setattr(self.video_player, 'show_stride_info', x))
        
        self.advanced_stride_check = QCheckBox("고급 보폭 분석")
        self.advanced_stride_check.setChecked(True)
        self.advanced_stride_check.toggled.connect(lambda x: setattr(self.video_player, 'show_advanced_stride', x))
        
        stride_options.addWidget(self.stride_check)
        stride_options.addWidget(self.advanced_stride_check)
        stride_options.addStretch()
        
        detail_layout.addLayout(skeleton_options)
        detail_layout.addLayout(gait_options)
        detail_layout.addLayout(stride_options)
        
        # 상태 표시
        status_layout = QHBoxLayout()
        
        self.fps_label = QLabel("FPS: --")
        self.fps_label.setStyleSheet("color: green; font-weight: bold;")
        
        self.error_label = QLabel("Errors: 0")
        self.error_label.setStyleSheet("color: blue;")
        
        self.mode_label = QLabel("Mode: Full Quality")
        self.mode_label.setStyleSheet("color: green; font-weight: bold;")
        
        status_layout.addWidget(self.fps_label)
        status_layout.addWidget(self.error_label)
        status_layout.addWidget(self.mode_label)
        status_layout.addStretch()
        
        # 레이아웃에 추가
        advanced_layout.addLayout(performance_layout)
        advanced_layout.addLayout(group_layout)
        advanced_layout.addLayout(detail_layout)
        advanced_layout.addLayout(status_layout)
        
        layout.addWidget(advanced_group)
        
        # 상태 업데이트 타이머
        self.status_timer = QTimer()
        self.status_timer.timeout.connect(self.update_status_display)
        self.status_timer.start(1000)  # 1초마다 업데이트
    
    def add_video_controls(self, layout):
        """비디오 제어 패널"""
        control_group = QGroupBox("📹 비디오 제어")
        control_layout = QVBoxLayout(control_group)
        
        # 재생 컨트롤
        play_layout = QHBoxLayout()
        
        self.play_button = QPushButton("▶️ 재생")
        self.play_button.clicked.connect(self.toggle_playback)
        
        self.stop_button = QPushButton("⏹️ 정지")
        self.stop_button.clicked.connect(self.stop_playback)
        
        play_layout.addWidget(self.play_button)
        play_layout.addWidget(self.stop_button)
        play_layout.addStretch()
        
        # 프레임 슬라이더
        self.frame_slider = QSlider(Qt.Horizontal)
        self.frame_slider.setMinimum(0)
        self.frame_slider.setMaximum(100)
        self.frame_slider.setValue(0)
        self.frame_slider.valueChanged.connect(self.seek_frame)
        
        self.frame_label = QLabel("Frame: 0/0")
        
        control_layout.addLayout(play_layout)
        control_layout.addWidget(self.frame_slider)
        control_layout.addWidget(self.frame_label)
        
        layout.addWidget(control_group)
    
    def toggle_performance_mode(self):
        """성능 모드 토글"""
        if hasattr(self.video_player, 'visualization_state'):
            if self.performance_mode_check.isChecked():
                self.video_player.enable_performance_mode()
            else:
                self.video_player.disable_performance_mode()
    
    def toggle_skeleton_group(self):
        """골격 그룹 토글"""
        enabled = self.skeleton_group_check.isChecked()
        if hasattr(self.video_player, 'visualization_groups'):
            self.video_player.visualization_groups['skeleton']['enabled'] = enabled
        
        # 관련 체크박스들도 업데이트
        self.joints_check.setEnabled(enabled)
        self.joint_labels_check.setEnabled(enabled)
        self.ankle_trajectory_check.setEnabled(enabled)
    
    def toggle_gait_group(self):
        """보행 그룹 토글"""
        enabled = self.gait_group_check.isChecked()
        if hasattr(self.video_player, 'visualization_groups'):
            self.video_player.visualization_groups['gait_analysis']['enabled'] = enabled
        
        # 관련 체크박스들도 업데이트
        self.labels_check.setEnabled(enabled)
        self.gait_cycle_check.setEnabled(enabled)
        self.phase_analysis_check.setEnabled(enabled)
    
    def toggle_stride_group(self):
        """보폭 그룹 토글"""
        enabled = self.stride_group_check.isChecked()
        if hasattr(self.video_player, 'visualization_groups'):
            self.video_player.visualization_groups['stride_analysis']['enabled'] = enabled
        
        # 관련 체크박스들도 업데이트
        self.stride_check.setEnabled(enabled)
        self.advanced_stride_check.setEnabled(enabled)
    
    def update_status_display(self):
        """상태 표시 업데이트"""
        if not hasattr(self.video_player, 'visualization_state'):
            return
        
        state = self.video_player.visualization_state
        
        # FPS 표시 (실제 렌더링 FPS)
        if state['last_render_time'] > 0:
            current_time = time.time()
            fps = 1.0 / max(0.001, current_time - state['last_render_time'])
            self.fps_label.setText(f"FPS: {fps:.1f}")
        
        # 에러 상태
        error_count = state['error_count']
        self.error_label.setText(f"Errors: {error_count}")
        if error_count > 0:
            self.error_label.setStyleSheet("color: red; font-weight: bold;")
        else:
            self.error_label.setStyleSheet("color: blue;")
        
        # 모드 표시
        if state['performance_mode']:
            self.mode_label.setText("Mode: ⚡ Performance")
            self.mode_label.setStyleSheet("color: orange; font-weight: bold;")
        else:
            self.mode_label.setText("Mode: ✨ Full Quality")
            self.mode_label.setStyleSheet("color: green; font-weight: bold;")
    
    def refresh_session_status(self):
        """세션 상태 새로고침"""
        progress, message = self.session_manager.get_session_status()
        
        if progress == 0:
            self.session_status_label.setText(message)
            self.session_status_label.setStyleSheet("color: orange; font-weight: bold;")
        elif progress == 3:
            self.session_status_label.setText(message)
            self.session_status_label.setStyleSheet("color: green; font-weight: bold;")
            
            # 비디오가 로드되어 있지 않으면 자동 로드
            if self.session_manager.video_path and not self.video_player.cap:
                print("🔄 비디오가 로드되지 않음. 자동 로드 시도...")
                self.load_video_from_session()
        else:
            self.session_status_label.setText(message)
            self.session_status_label.setStyleSheet("color: blue; font-weight: bold;")
    
    def load_video_from_session(self):
        """세션에서 비디오 로드"""
        video_path = self.session_manager.video_path
        if video_path and self.video_player.load_video(video_path):
            # 슬라이더 범위 설정
            self.frame_slider.setMaximum(self.video_player.total_frames - 1)
            self.frame_label.setText(f"Frame: 0/{self.video_player.total_frames}")
            
            # 첫 번째 프레임 표시
            self.video_player.set_frame(0)
            self.frame_slider.setValue(0)
            
            print(f"✅ 비디오 로드 완료: {video_path}")
            print(f"📺 첫 번째 프레임 표시 완료")
            return True
        else:
            print(f"❌ 비디오 로드 실패: {video_path}")
            return False
    
    def toggle_playback(self):
        """재생/일시정지 토글"""
        if not self.video_player.cap:
            QMessageBox.warning(self, "경고", "먼저 비디오를 로드하세요.")
            return
        
        if self.playing:
            self.timer.stop()
            self.play_button.setText("▶️ 재생")
            self.playing = False
        else:
            self.timer.start(33)  # ~30 FPS
            self.play_button.setText("⏸️ 일시정지")
            self.playing = True
    
    def stop_playback(self):
        """재생 정지"""
        self.timer.stop()
        self.play_button.setText("▶️ 재생")
        self.playing = False
        
        if self.video_player.cap:
            self.video_player.set_frame(0)
            self.frame_slider.setValue(0)
    
    def seek_frame(self, frame_number):
        """프레임 탐색"""
        if self.video_player.cap:
            self.video_player.set_frame(frame_number)
            self.frame_label.setText(f"Frame: {frame_number}/{self.video_player.total_frames}")
    
    def update_video(self):
        """비디오 업데이트 (재생 중)"""
        if not self.video_player.cap:
            return
        
        current_frame = self.video_player.current_frame + 1
        if current_frame < self.video_player.total_frames:
            self.video_player.set_frame(current_frame)
            self.frame_slider.setValue(current_frame)
        else:
            self.stop_playback()
    
    def set_external_data(self, video_path, support_labels=None, gait_data=None, session_data=None):
        """외부 데이터 설정 (main_window에서 호출)"""
        success = self.session_manager.set_external_data(video_path, support_labels, gait_data, session_data)
        if success:
            self.refresh_session_status()
        return success
    
    def set_support_labels(self, support_labels, video_path=None):
        """지지 라벨 설정 (data_sync_widget에서 호출)"""
        if self.session_manager:
            self.session_manager.external_support_labels = support_labels
            print(f"✅ 지지 라벨 설정 완료: {len(support_labels) if support_labels else 0}개")
            
            # 비디오 경로도 함께 설정되었다면 설정
            if video_path:
                self.session_manager.video_path = video_path
                print(f"📹 비디오 경로도 함께 설정: {video_path}")
            
            # 세션 상태 업데이트 및 자동 비디오 로드
            if support_labels:
                self.session_manager.data_loaded = True
                self.session_manager.visualization_ready = True
                
                # 비디오 경로가 있으면 자동 로드
                if self.session_manager.video_path and os.path.exists(self.session_manager.video_path):
                    print(f"🚀 자동 비디오 로드 시작: {self.session_manager.video_path}")
                    self.load_video_from_session()
                
                self.refresh_session_status()
        return True
    
    def set_gait_data(self, gait_data):
        """보행 데이터 설정 (gait_metrics_widget에서 호출)"""
        if self.session_manager:
            self.session_manager.external_gait_data = gait_data
            print(f"✅ 보행 데이터 설정 완료")
            
            # 세션 상태 업데이트
            if gait_data:
                self.session_manager.data_loaded = True
                self.session_manager.visualization_ready = True
                self.refresh_session_status()
        return True
    
    def set_video_path(self, video_path):
        """비디오 경로 설정"""
        if self.session_manager:
            self.session_manager.video_path = video_path
            
            # 비디오 정보 추출
            if video_path and os.path.exists(video_path):
                cap = cv2.VideoCapture(video_path)
                if cap.isOpened():
                    self.session_manager.video_fps = cap.get(cv2.CAP_PROP_FPS)
                    self.session_manager.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    cap.release()
                    print(f"📹 비디오 경로 설정: {video_path}")
                    
                    # 비디오 로드
                    self.load_video_from_session()
        return True


# 스탠드얼론 실행을 위한 코드
if __name__ == "__main__":
    import sys
    from PyQt5.QtWidgets import QApplication
    
    app = QApplication(sys.argv)
    widget = VideoValidationWidget()
    widget.show()
    sys.exit(app.exec_())
