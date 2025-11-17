"""
stride_analyzer.py - 보폭 추적 및 분석

이 모듈은 발목 위치 추적, 보폭 계산, 보행 리듬 분석을 제공합니다.

Author: Assistant
Date: 2025-06-14
"""

import cv2
import numpy as np


class StrideAnalyzer:
    """보폭 추적 및 분석 클래스"""
    
    def __init__(self):
        # 보폭 추적 데이터 초기화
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
    
    def update_stride_positions(self, joint_coords, current_frame, fps):
        """발목 위치 업데이트"""
        left_ankle = joint_coords.get('left_ankle')
        right_ankle = joint_coords.get('right_ankle')
        
        current_time = current_frame / fps
        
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
        if not self.stride_data.get('left_foot_positions'):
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