"""
skeleton_analyzer.py - MediaPipe 골격 감지 및 시각화

이 모듈은 MediaPipe를 사용한 골격 감지와 향상된 골격 시각화를 제공합니다.

Author: Assistant
Date: 2025-06-14
"""

import cv2
import numpy as np
import math

# MediaPipe 임포트
try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False


class SkeletonAnalyzer:
    """골격 감지 및 시각화 클래스"""
    
    def __init__(self):
        # MediaPipe 초기화
        if MEDIAPIPE_AVAILABLE:
            self.mp_pose = mp.solutions.pose
            self.mp_drawing = mp.solutions.drawing_utils
        
        # 발목 궤적 데이터
        self.ankle_trajectory = {'left': [], 'right': []}
        
        # HS/TO 마커 시스템
        self.gait_markers = []  # {'frame': int, 'type': 'HS'/'TO', 'foot': 'left'/'right', 'position': (x, y), 'created_frame': int}
        self.marker_lifetime = 90  # 3초간 표시 (30fps 기준)
        
        # Gait event 감지를 위한 라벨 데이터
        self.support_labels = []
        self.fps = 30.0
        self.last_processed_frame = -1
    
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
        
        # 3. 발목 좌표 히스토리 (궤적 표시)
        self.update_ankle_trajectory(joint_coords)
        
        return joint_coords    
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
    def draw_joint_labels(self, frame_rgb, joint_coords):
        """관절 라벨 표시"""
        joint_styles = {
            'left_knee': {'color': (0, 255, 0), 'label': 'L.Knee'},
            'right_knee': {'color': (255, 0, 0), 'label': 'R.Knee'},
            'left_ankle': {'color': (0, 255, 100), 'label': 'L.Ankle'},
            'right_ankle': {'color': (255, 100, 0), 'label': 'R.Ankle'},
            'left_hip': {'color': (0, 150, 0), 'label': 'L.Hip'},
            'right_hip': {'color': (150, 0, 0), 'label': 'R.Hip'}
        }
        
        for joint_name, style in joint_styles.items():
            if joint_name in joint_coords:
                coord = joint_coords[joint_name]
                if coord['visibility'] > 0.5:
                    x, y = coord['x'], coord['y']
                    cv2.putText(frame_rgb, style['label'], (x + 15, y - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, style['color'], 1)
    
    def update_ankle_trajectory(self, joint_coords):
        """발목 궤적 히스토리 업데이트"""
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
    
    def set_gait_data(self, support_labels, fps):
        """보행 라벨 데이터 설정"""
        self.support_labels = support_labels or []
        self.fps = fps
    
    def update_gait_markers(self, current_frame, joint_coords):
        """현재 프레임에서 gait event 감지 및 마커 업데이트"""
        # 새로운 프레임에서만 처리
        if current_frame <= self.last_processed_frame:
            return
            
        self.last_processed_frame = current_frame
        
        # 현재 프레임에서 HS/TO 이벤트 감지
        self._detect_gait_events(current_frame, joint_coords)
        
        # 오래된 마커 제거
        current_time = current_frame
        self.gait_markers = [marker for marker in self.gait_markers 
                            if current_time - marker['created_frame'] < self.marker_lifetime]
    
    def _detect_gait_events(self, current_frame, joint_coords):
        """현재 프레임에서 HS/TO 이벤트 감지"""
        if not self.support_labels:
            return
        
        current_time = current_frame / self.fps
        
        # 라벨 변화 지점에서 HS 감지
        for i, label in enumerate(self.support_labels):
            start_frame = label.get('start_frame', 0)
            end_frame = label.get('end_frame', 0)
            phase = label.get('phase', '')
            
            # HS 감지: 이중지지에서 단일지지로 변할 때
            if start_frame == current_frame:
                prev_phase = None
                if i > 0:
                    prev_phase = self.support_labels[i-1].get('phase', '')
                
                if prev_phase in ['double_support', 'double_stance']:
                    if phase in ['single_support_left', 'left_support', 'left_stance']:
                        self._add_gait_marker(current_frame, 'HS', 'left', joint_coords)
                    elif phase in ['single_support_right', 'right_support', 'right_stance']:
                        self._add_gait_marker(current_frame, 'HS', 'right', joint_coords)
            
            # TO 감지: 단일지지에서 이중지지로 변할 때
            if end_frame == current_frame:
                next_phase = None
                if i < len(self.support_labels) - 1:
                    next_phase = self.support_labels[i+1].get('phase', '')
                
                if next_phase in ['double_support', 'double_stance']:
                    if phase in ['single_support_left', 'left_support', 'left_stance']:
                        self._add_gait_marker(current_frame, 'TO', 'right', joint_coords)  # 반대발 TO
                    elif phase in ['single_support_right', 'right_support', 'right_stance']:
                        self._add_gait_marker(current_frame, 'TO', 'left', joint_coords)   # 반대발 TO
    
    def _add_gait_marker(self, frame, event_type, foot, joint_coords):
        """gait 마커 추가"""
        ankle_key = f'{foot}_ankle'
        if ankle_key in joint_coords and joint_coords[ankle_key]['visibility'] > 0.5:
            position = (joint_coords[ankle_key]['x'], joint_coords[ankle_key]['y'])
            
            marker = {
                'frame': frame,
                'type': event_type,
                'foot': foot,
                'position': position,
                'created_frame': frame
            }
            
            self.gait_markers.append(marker)
            print(f"🎯 {event_type} 마커 추가: {foot} foot at frame {frame}, position {position}")
    
    def draw_gait_markers(self, frame_rgb, current_frame):
        """HS/TO 마커 그리기"""
        # 오래된 마커 정리
        self.gait_markers = [marker for marker in self.gait_markers 
                           if (current_frame - marker['created_frame']) < self.marker_lifetime]
        
        for marker in self.gait_markers:
            # 마커 나이 계산
            age = current_frame - marker['created_frame']
            if age < 0 or age >= self.marker_lifetime:
                continue
            
            # 페이드 아웃 효과 (알파 값) - 더 부드러운 사라짐
            alpha = max(0.0, 1.0 - (age / self.marker_lifetime))
            if alpha <= 0.05:  # 거의 투명하면 스킵
                continue
            
            # 마커 위치
            x, y = marker['position']
            
            # 마커 타입별 색상과 모양
            if marker['type'] == 'HS':
                # Heel Strike - 다이아몬드 모양, 밝은 색
                color = (0, 255, 255) if marker['foot'] == 'left' else (255, 100, 0)
                self._draw_diamond_marker(frame_rgb, x, y, 15, color, alpha)
                
                # 텍스트
                text = f"HS-{marker['foot'][0].upper()}"
                text_color = tuple(int(c * alpha) for c in color)
                if alpha > 0.3:  # 텍스트는 더 일찍 사라지게
                    cv2.putText(frame_rgb, text, (x - 20, y - 25),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 2)
                
            elif marker['type'] == 'TO':
                # Toe Off - 원형 모양, 부드러운 색
                color = (100, 255, 100) if marker['foot'] == 'left' else (255, 150, 150)
                self._draw_circle_marker(frame_rgb, x, y, 12, color, alpha)
                
                # 텍스트
                text = f"TO-{marker['foot'][0].upper()}"
                text_color = tuple(int(c * alpha) for c in color)
                if alpha > 0.3:  # 텍스트는 더 일찍 사라지게
                    cv2.putText(frame_rgb, text, (x - 20, y + 35),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 2)
            
            # 펄스 효과 (젊은 마커일수록 크게) - 알파 적용
            if age < 30 and alpha > 0.2:  # 1초 이내이고 충분히 보일 때만
                pulse_factor = 1.0 + 0.5 * math.sin(age * 0.5) * alpha
                pulse_radius = int(20 * pulse_factor * alpha)
                pulse_color = tuple(int(c * alpha * 0.3) for c in color)
                cv2.circle(frame_rgb, (x, y), pulse_radius, pulse_color, 2)
    
    def _draw_diamond_marker(self, frame, x, y, size, color, alpha):
        """다이아몬드 마커 그리기 (알파 블렌딩 개선)"""
        if alpha <= 0:
            return
            
        # 오버레이를 사용한 투명도 처리
        overlay = frame.copy()
        
        # 다이아몬드 점들
        points = np.array([
            [x, y - size],      # 위
            [x + size, y],      # 오른쪽
            [x, y + size],      # 아래
            [x - size, y]       # 왼쪽
        ], np.int32)
        
        # 채워진 다이아몬드
        cv2.fillPoly(overlay, [points], color)
        
        # 테두리
        border_color = tuple(min(255, int(c * 1.2)) for c in color)
        cv2.polylines(overlay, [points], True, border_color, 2)
        
        # 알파 블렌딩
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    
    def _draw_circle_marker(self, frame, x, y, radius, color, alpha):
        """원형 마커 그리기 (알파 블렌딩 개선)"""
        if alpha <= 0:
            return
            
        # 오버레이를 사용한 투명도 처리  
        overlay = frame.copy()
        
        # 채워진 원
        cv2.circle(overlay, (x, y), radius, color, -1)
        
        # 테두리
        border_color = tuple(min(255, int(c * 1.2)) for c in color)
        cv2.circle(overlay, (x, y), radius + 2, border_color, 2)
        
        # 알파 블렌딩
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)