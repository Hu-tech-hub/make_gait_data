"""
ui_renderer.py - UI 통합, 최적화, 패딩 시스템

이 모듈은 통합 UI 시스템, 성능 최적화, 패딩 시스템을 제공합니다.

Author: Assistant
Date: 2025-06-14
"""

import cv2
import numpy as np
import time
import math


class UIRenderer:
    """UI 렌더링 및 최적화 클래스"""
    
    def __init__(self):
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
                'options': ['show_joints', 'show_joint_labels', 'show_ankle_trajectory'],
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
            render_interval = current_time - self.visualization_state['last_render_time']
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
            print("성능 모드 활성화: 일부 기능이 최적화되었습니다")
    
    def disable_performance_mode(self):
        """성능 우선 모드 비활성화"""
        if self.visualization_state['performance_mode']:
            self.visualization_state['performance_mode'] = False
            self.optimization_settings['skip_frames'] = 1
            self.optimization_settings['reduce_quality'] = False
            print("일반 모드 복원: 모든 기능이 활성화되었습니다")
    
    def safe_render_with_error_handling(self, render_func, *args, **kwargs):
        """안전한 렌더링 (에러 처리 포함)"""
        try:
            render_func(*args, **kwargs)
            # 성공 시 에러 카운터 리셋
            self.visualization_state['error_count'] = max(0, self.visualization_state['error_count'] - 1)
            return True
        except Exception as e:
            self.visualization_state['error_count'] += 1
            print(f"WARNING: 렌더링 오류: {render_func.__name__} - {str(e)}")
            
            # 너무 많은 에러 발생 시 해당 기능 비활성화
            if self.visualization_state['error_count'] >= self.visualization_state['max_errors']:
                print(f"ERROR: {render_func.__name__} 기능을 임시 비활성화합니다")
                return False
        
        return True
    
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
        
        return padded_frame    
    
    def draw_left_stance_info(self, frame, current_label, current_time):
        """좌측 상단에 현재 stance 정보 표시"""
        if not current_label:
            return
        
        # 좌측 패딩 영역 설정
        panel_x = 20
        panel_y = 30
        panel_width = 260
        panel_height = 120
        
        # 반투명 배경
        overlay = frame.copy()
        cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
        
        # 테두리
        cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), (100, 100, 100), 2)
        
        # Phase별 정보 매핑 (통일된 색상 스키마)
        phase = current_label.get('phase', 'unknown')
        phase_info = {
            'left_stance': {
                'display': 'LEFT STANCE',
                'color': (0, 255, 0),       # 초록색
                'symbol': '[L]',
                'description': 'Left foot on ground'
            },
            'right_stance': {
                'display': 'RIGHT STANCE', 
                'color': (255, 0, 0),       # 푸른색
                'symbol': '[R]',
                'description': 'Right foot on ground'
            },
            'double_stance': {
                'display': 'DOUBLE STANCE',
                'color': (0, 0, 255),       # 붉은색
                'symbol': '[LR]',
                'description': 'Both feet on ground'
            },
            'double_support': {
                'display': 'DOUBLE SUPPORT',
                'color': (0, 0, 255),       # 붉은색
                'symbol': '[LR]', 
                'description': 'Both feet supporting'
            },
            'single_support_left': {
                'display': 'LEFT SUPPORT',
                'color': (0, 255, 0),       # 초록색
                'symbol': '[L]',
                'description': 'Left foot supporting'
            },
            'single_support_right': {
                'display': 'RIGHT SUPPORT',
                'color': (255, 0, 0),       # 푸른색
                'symbol': '[R]',
                'description': 'Right foot supporting'
            }
        }
        
        info = phase_info.get(phase, {
            'display': phase.upper().replace('_', ' '),
            'color': (255, 255, 255),
            'symbol': '[?]',
            'description': 'Unknown phase'
        })
        
        # 제목
        cv2.putText(frame, "Current Stance", (panel_x + 10, panel_y + 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        # 메인 표시
        main_text = f"{info['symbol']} {info['display']}"
        cv2.putText(frame, main_text, (panel_x + 10, panel_y + 55),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, info['color'], 2)
        
        # 설명
        cv2.putText(frame, info['description'], (panel_x + 10, panel_y + 80),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
        
        # 시간 정보
        time_text = f"Time: {current_time:.2f}s"
        cv2.putText(frame, time_text, (panel_x + 10, panel_y + 105),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
    
    def draw_center_gait_progress(self, frame, support_labels, current_time, fps):
        """중앙 상단에 보행 주기 진행 그래프 표시"""
        if not support_labels:
            return
        
        height, width = frame.shape[:2]
        
        # 그래프 영역 설정 (중앙 상단)
        graph_width = 500
        graph_height = 80
        graph_x = (width - graph_width) // 2
        graph_y = 20
        
        # 반투명 배경
        overlay = frame.copy()
        cv2.rectangle(overlay, (graph_x, graph_y), (graph_x + graph_width, graph_y + graph_height), (20, 20, 40), -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
        
        # 테두리
        cv2.rectangle(frame, (graph_x, graph_y), (graph_x + graph_width, graph_y + graph_height), (100, 150, 200), 2)
        
        # 제목
        cv2.putText(frame, "Gait Progress Timeline", (graph_x + 10, graph_y + 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        # 타임라인 영역
        timeline_x = graph_x + 20
        timeline_y = graph_y + 35
        timeline_width = graph_width - 40
        timeline_height = 25
        
        # 전체 시간 범위 계산
        if support_labels:
            total_duration = max(label.get('end_frame', 0) for label in support_labels) / fps
            
            # 현재 시간의 상대적 위치
            progress_ratio = min(current_time / total_duration, 1.0) if total_duration > 0 else 0
            
            # 타임라인 배경
            cv2.rectangle(frame, (timeline_x, timeline_y), (timeline_x + timeline_width, timeline_y + timeline_height), (40, 40, 40), -1)
            cv2.rectangle(frame, (timeline_x, timeline_y), (timeline_x + timeline_width, timeline_y + timeline_height), (80, 80, 80), 1)
            
            # Phase별 색상 매핑
            phase_colors = {
                'left_stance': (0, 200, 100),
                'right_stance': (100, 100, 200),
                'double_stance': (200, 200, 100),
                'double_support': (200, 200, 100),
                'single_support_left': (0, 200, 100),
                'single_support_right': (100, 100, 200)
            }
            
            # 각 phase 구간을 타임라인에 표시
            for label in support_labels:
                start_time = label.get('start_frame', 0) / fps
                end_time = label.get('end_frame', 0) / fps
                phase = label.get('phase', '')
                
                # 타임라인에서의 위치 계산
                start_x = int(timeline_x + (start_time / total_duration) * timeline_width)
                end_x = int(timeline_x + (end_time / total_duration) * timeline_width)
                
                # Phase 구간 그리기
                color = phase_colors.get(phase, (100, 100, 100))
                cv2.rectangle(frame, (start_x, timeline_y), (end_x, timeline_y + timeline_height), color, -1)
                
                # Phase 이름 표시 (구간이 충분히 클 때만)
                if end_x - start_x > 50:
                    phase_text = phase.replace('_', ' ').upper()
                    text_x = start_x + 5
                    cv2.putText(frame, phase_text, (text_x, timeline_y + 17),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
            
            # 현재 시간 포인터
            current_x = int(timeline_x + progress_ratio * timeline_width)
            cv2.line(frame, (current_x, timeline_y - 5), (current_x, timeline_y + timeline_height + 5), (255, 255, 255), 3)
            cv2.circle(frame, (current_x, timeline_y + timeline_height // 2), 4, (255, 255, 255), -1)
            
            # 시간 정보 표시
            time_info = f"{current_time:.1f}s / {total_duration:.1f}s ({progress_ratio*100:.1f}%)"
            cv2.putText(frame, time_info, (graph_x + graph_width - 180, graph_y + 75),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
    
    def draw_left_gait_cycle_circle(self, frame, support_labels, current_time, fps):
        """좌측 중앙에 보행 주기를 원형으로 표시"""
        if not support_labels:
            return
        
        # 좌측 중앙 영역 설정
        circle_x = 150
        circle_y = 300
        circle_radius = 80
        panel_size = 200
        
        # 패널 배경
        panel_x = circle_x - panel_size // 2
        panel_y = circle_y - panel_size // 2
        
        overlay = frame.copy()
        cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + panel_size, panel_y + panel_size), (25, 25, 35), -1)
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
        
        # 테두리
        cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_size, panel_y + panel_size), (80, 80, 120), 2)
        
        # 제목
        cv2.putText(frame, "Gait Cycle", (panel_x + 10, panel_y + 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        # 현재 stride cycle 찾기
        current_stride_info = self._find_current_stride_cycle(support_labels, current_time, fps)
        
        if current_stride_info:
            # 원형 배경 (회색)
            cv2.circle(frame, (circle_x, circle_y), circle_radius, (50, 50, 50), 3)
            
            # Stride cycle의 4단계: double -> left/right -> double -> right/left
            stride_phases = current_stride_info['phases']
            current_phase_idx = current_stride_info['current_phase_idx']
            progress_in_phase = current_stride_info['progress_in_phase']
            
            # 4단계 각도 분할 (시계방향, 12시부터 시작)
            phase_angles = []
            start_angle = -90  # 12시 방향부터 시작
            
            for i, phase_data in enumerate(stride_phases):
                phase_duration = phase_data['duration']
                total_duration = current_stride_info['total_duration']
                phase_arc = 360 * (phase_duration / total_duration)
                
                end_angle = start_angle + phase_arc
                phase_angles.append({
                    'start': start_angle,
                    'end': end_angle,
                    'phase': phase_data['phase'],
                    'color': self._get_phase_color(phase_data['phase'])
                })
                start_angle = end_angle
            
            # 각 phase 구간을 원호로 표시
            for i, angle_info in enumerate(phase_angles):
                color = angle_info['color']
                
                # 현재 phase면 밝게, 아니면 어둡게
                if i == current_phase_idx:
                    color = tuple(min(255, int(c * 1.5)) for c in color)
                else:
                    color = tuple(int(c * 0.6) for c in color)
                
                # 원호 그리기
                self._draw_arc_segment(frame, circle_x, circle_y, circle_radius - 10, 
                                     angle_info['start'], angle_info['end'], color, 8)
                
                # Phase 라벨
                mid_angle = (angle_info['start'] + angle_info['end']) / 2
                label_x = circle_x + int((circle_radius + 20) * np.cos(np.radians(mid_angle)))
                label_y = circle_y + int((circle_radius + 20) * np.sin(np.radians(mid_angle)))
                
                phase_short = self._get_phase_short_name(angle_info['phase'])
                cv2.putText(frame, phase_short, (label_x - 15, label_y + 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            
            # 현재 진행 상황 포인터
            if current_phase_idx < len(phase_angles):
                current_angle_info = phase_angles[current_phase_idx]
                current_angle = (current_angle_info['start'] + 
                               progress_in_phase * (current_angle_info['end'] - current_angle_info['start']))
                
                pointer_x = circle_x + int((circle_radius - 5) * np.cos(np.radians(current_angle)))
                pointer_y = circle_y + int((circle_radius - 5) * np.sin(np.radians(current_angle)))
                
                cv2.circle(frame, (pointer_x, pointer_y), 6, (255, 255, 255), -1)
                cv2.circle(frame, (pointer_x, pointer_y), 8, (0, 0, 0), 2)
            
            # 중앙에 stride 정보
            stride_type = current_stride_info['stride_type']
            cv2.putText(frame, stride_type.upper(), (circle_x - 25, circle_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            cv2.putText(frame, "STRIDE", (circle_x - 25, circle_y + 15),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            
            # 진행률 표시
            total_progress = current_stride_info['total_progress']
            cv2.putText(frame, f"{total_progress:.1f}%", (panel_x + 10, panel_y + panel_size - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 200, 255), 1)
        else:
            # stride cycle을 찾을 수 없을 때
            cv2.circle(frame, (circle_x, circle_y), circle_radius, (100, 100, 100), 3)
            cv2.putText(frame, "No Cycle", (circle_x - 30, circle_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
    
    def _find_current_stride_cycle(self, support_labels, current_time, fps):
        """현재 시간에서의 stride cycle 정보 찾기"""
        # Phase 시퀀스 정규화
        phase_mapping = {
            'double_support': 'double_stance',
            'single_support_left': 'left_stance', 
            'left_support': 'left_stance',
            'single_support_right': 'right_stance',
            'right_support': 'right_stance'
        }
        
        normalized_labels = []
        for label in support_labels:
            phase = label.get('phase', '')
            normalized_phase = phase_mapping.get(phase, phase)
            if normalized_phase in ['double_stance', 'left_stance', 'right_stance']:
                normalized_labels.append({
                    'phase': normalized_phase,
                    'start_frame': label.get('start_frame', 0),
                    'end_frame': label.get('end_frame', 0),
                    'start_time': label.get('start_frame', 0) / fps,
                    'end_time': label.get('end_frame', 0) / fps
                })
        
        # Right stride 패턴 찾기: double -> right -> double -> left
        right_pattern = ['double_stance', 'right_stance', 'double_stance', 'left_stance']
        # Left stride 패턴 찾기: double -> left -> double -> right  
        left_pattern = ['double_stance', 'left_stance', 'double_stance', 'right_stance']
        
        # 현재 시간이 포함된 stride cycle 찾기
        for pattern, stride_type in [(right_pattern, 'right'), (left_pattern, 'left')]:
            cycle_info = self._find_stride_cycle_at_time(normalized_labels, pattern, stride_type, current_time)
            if cycle_info:
                return cycle_info
        
        return None
    
    def _find_stride_cycle_at_time(self, labels, pattern, stride_type, current_time):
        """특정 시간에서 패턴에 맞는 stride cycle 찾기"""
        for i in range(len(labels) - len(pattern) + 1):
            # 패턴 매치 확인
            cycle_phases = []
            match = True
            
            for j, expected_phase in enumerate(pattern):
                if i + j >= len(labels):
                    match = False
                    break
                    
                current_label = labels[i + j]
                if current_label['phase'] != expected_phase:
                    match = False
                    break
                    
                cycle_phases.append(current_label)
            
            if not match:
                continue
            
            # 현재 시간이 이 cycle 안에 있는지 확인
            cycle_start = cycle_phases[0]['start_time']
            cycle_end = cycle_phases[-1]['end_time']
            
            if cycle_start <= current_time <= cycle_end:
                # 현재 어느 phase에 있는지와 진행률 계산
                current_phase_idx = 0
                progress_in_phase = 0.0
                
                for idx, phase_data in enumerate(cycle_phases):
                    if phase_data['start_time'] <= current_time <= phase_data['end_time']:
                        current_phase_idx = idx
                        phase_duration = phase_data['end_time'] - phase_data['start_time']
                        if phase_duration > 0:
                            progress_in_phase = (current_time - phase_data['start_time']) / phase_duration
                        break
                
                # 전체 cycle에서의 진행률
                total_duration = cycle_end - cycle_start
                total_progress = ((current_time - cycle_start) / total_duration * 100) if total_duration > 0 else 0
                
                return {
                    'stride_type': stride_type,
                    'phases': [{'phase': p['phase'], 'duration': p['end_time'] - p['start_time']} for p in cycle_phases],
                    'current_phase_idx': current_phase_idx,
                    'progress_in_phase': progress_in_phase,
                    'total_progress': total_progress,
                    'total_duration': total_duration,
                    'cycle_start': cycle_start,
                    'cycle_end': cycle_end
                }
        
        return None
    
    def _get_phase_color(self, phase):
        """Phase별 색상 반환 (통일된 색상 스키마)"""
        # DS: 붉은색, RS: 푸른색, LS: 초록색
        color_map = {
            'double_stance': (0, 0, 255),      # 붉은색
            'double_support': (0, 0, 255),     # 붉은색  
            'right_stance': (255, 0, 0),       # 푸른색
            'single_support_right': (255, 0, 0), # 푸른색
            'right_swing': (255, 0, 0),        # 푸른색
            'left_stance': (0, 255, 0),        # 초록색
            'single_support_left': (0, 255, 0), # 초록색
            'left_swing': (0, 255, 0)          # 초록색
        }
        return color_map.get(phase, (255, 255, 255))  # 기본값: 흰색
    
    def _get_phase_short_name(self, phase):
        """Phase 짧은 이름 반환"""
        names = {
            'double_stance': 'DS',
            'left_stance': 'LS', 
            'right_stance': 'RS'
        }
        return names.get(phase, 'UK')
    
    def _draw_arc_segment(self, frame, center_x, center_y, radius, start_angle, end_angle, color, thickness):
        """원호 구간 그리기"""
        # OpenCV의 ellipse 함수 사용
        axes = (radius, radius)
        cv2.ellipse(frame, (center_x, center_y), axes, 0, start_angle, end_angle, color, thickness)
    
    def draw_right_stride_detection(self, frame, support_labels, current_time, fps, joint_coords=None):
        """우측 중앙에 보폭 검출 과정 시각화"""
        height, width = frame.shape[:2]
        
        # 우측 중앙 영역 설정
        panel_width = 260
        panel_height = 350
        panel_x = width - panel_width - 20
        panel_y = (height - panel_height) // 2
        
        # 패널 배경
        overlay = frame.copy()
        cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), (25, 35, 25), -1)
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
        
        # 테두리
        cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), (120, 80, 80), 2)
        
        # 제목
        cv2.putText(frame, "Stride Detection Analysis", (panel_x + 10, panel_y + 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        if not support_labels:
            cv2.putText(frame, "No data available", (panel_x + 10, panel_y + 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
            return
        
        # 현재 stride cycle 정보 찾기
        current_stride_info = self._find_current_stride_cycle(support_labels, current_time, fps)
        
        y_offset = panel_y + 50
        
        if current_stride_info:
            # 현재 stride 정보
            stride_type = current_stride_info['stride_type']
            progress = current_stride_info['total_progress']
            
            cv2.putText(frame, f"Current: {stride_type.upper()} STRIDE", (panel_x + 10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 255, 200), 2)
            y_offset += 25
            
            cv2.putText(frame, f"Progress: {progress:.1f}%", (panel_x + 10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            y_offset += 35
            
            # Phase 시퀀스 표시
            cv2.putText(frame, "Phase Sequence:", (panel_x + 10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 100), 1)
            y_offset += 25
            
            phases = current_stride_info['phases']
            current_idx = current_stride_info['current_phase_idx']
            
            for i, phase_data in enumerate(phases):
                phase_name = phase_data['phase'].replace('_', ' ').title()
                
                # 현재 phase 강조
                if i == current_idx:
                    color = (100, 255, 100)
                    prefix = "## "
                else:
                    color = (150, 150, 150)
                    prefix = "  "
                
                phase_text = f"{prefix}{i+1}. {phase_name}"
                cv2.putText(frame, phase_text, (panel_x + 15, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            y_offset += 20
            
            y_offset += 15
            
            # 보폭 계산 방법 설명
            cv2.putText(frame, "Stride Calculation:", (panel_x + 10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 100), 1)
            y_offset += 25
            
            # 계산 단계 표시
            cv2.putText(frame, "Analysis Steps:", (panel_x + 10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 100), 1)
            y_offset += 25
            
            steps = [
                "1. Detect ankle positions",
                "2. Calculate foot distances", 
                "3. Identify ground contact",
                "4. Determine gait phase",
                "5. Track stride cycles"
            ]
            
            for step in steps:
                cv2.putText(frame, step, (panel_x + 15, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
                y_offset += 18
            
            y_offset += 15
            
            # 시각적 도식 (간단한 다이어그램)
            self._draw_stride_diagram(frame, panel_x + 10, y_offset, panel_width - 20, stride_type, current_idx)
            
        else:
            # stride cycle을 찾을 수 없을 때
            cv2.putText(frame, "No active stride cycle", (panel_x + 10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
            y_offset += 30
            
            # 일반적인 설명
            explanation = [
                "Stride Detection Method:",
                "• Find 4-phase sequence",
                "• Double -> Single -> Double -> Single",
                "• Measure ankle distances", 
                "• at key transition points",
                "• Sum distances = Stride Length"
            ]
            
            for line in explanation:
                cv2.putText(frame, line, (panel_x + 10, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 180, 180), 1)
                y_offset += 18
    
    def _draw_stride_diagram(self, frame, x, y, width, stride_type, current_phase):
        """보폭 검출 과정 다이어그램 그리기"""
        # 다이어그램 영역
        diagram_height = 60
        
        # 배경
        cv2.rectangle(frame, (x, y), (x + width, y + diagram_height), (40, 40, 40), -1)
        cv2.rectangle(frame, (x, y), (x + width, y + diagram_height), (80, 80, 80), 1)
        
        # 4단계 표시 (통일된 색상 스키마)
        phase_width = width // 4
        phase_names = ["DS", "LS/RS", "DS", "RS/LS"]
        phase_colors = [(0, 0, 255), (0, 255, 0), (0, 0, 255), (255, 0, 0)]  # 붉은색, 초록색, 붉은색, 푸른색
        
        if stride_type == 'right':
            phase_names[1] = "RS"
            phase_names[3] = "LS"
            phase_colors[1] = (255, 0, 0)  # RS = 푸른색
            phase_colors[3] = (0, 255, 0)  # LS = 초록색
        else:
            phase_names[1] = "LS" 
            phase_names[3] = "RS"
            phase_colors[1] = (0, 255, 0)  # LS = 초록색  
            phase_colors[3] = (255, 0, 0)  # RS = 푸른색
        
        for i in range(4):
            phase_x = x + i * phase_width
            phase_y = y + 10
            
            # 현재 phase 강조
            if i == current_phase:
                color = tuple(min(255, int(c * 1.5)) for c in phase_colors[i])
                thickness = 3
            else:
                color = tuple(int(c * 0.7) for c in phase_colors[i])
                thickness = 1
            
            # phase 박스
            cv2.rectangle(frame, (phase_x + 2, phase_y), (phase_x + phase_width - 2, phase_y + 30), color, thickness)
            
            # phase 이름
            text_x = phase_x + phase_width // 2 - 10
            cv2.putText(frame, phase_names[i], (text_x, phase_y + 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        
        # 측정 포인트 표시 (화살표)
        arrow_y = y + 45
        
        # 첫 번째 측정점 (phase 1 끝)
        arrow1_x = x + phase_width
        cv2.arrowedLine(frame, (arrow1_x, arrow_y), (arrow1_x, arrow_y - 5), (255, 255, 0), 2, tipLength=0.3)
        cv2.putText(frame, "D1", (arrow1_x - 8, arrow_y + 12),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.25, (255, 255, 0), 1)
        
        # 두 번째 측정점 (phase 3 끝)
        arrow2_x = x + 3 * phase_width
        cv2.arrowedLine(frame, (arrow2_x, arrow_y), (arrow2_x, arrow_y - 5), (255, 255, 0), 2, tipLength=0.3)
        cv2.putText(frame, "D2", (arrow2_x - 8, arrow_y + 12),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.25, (255, 255, 0), 1)