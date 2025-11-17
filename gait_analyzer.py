"""
gait_analyzer.py - 보행 분석 및 타임라인

이 모듈은 보행 주기 분석, 타임라인 표시, phase 분석을 제공합니다.

Author: Assistant
Date: 2025-06-14
"""

import cv2
import numpy as np


class GaitAnalyzer:
    """보행 분석 및 타임라인 클래스"""
    
    def __init__(self):
        pass
    
    def draw_gait_timeline(self, frame_rgb, support_labels, current_time, width, height, fps):
        """향상된 보행 주기 타임라인 표시"""
        timeline_height = 100  # 높이 증가
        timeline_y = height - timeline_height - 10
        margin = 20
        
        # 타임라인 배경 (그라데이션 효과)
        self.draw_timeline_background(frame_rgb, margin, timeline_y, width, timeline_height)
        
        # 1. 상세 보행 주기 분석
        gait_cycles = self.analyze_gait_cycles(support_labels, fps)
        
        # 2. 향상된 타임라인 바 그리기
        self.draw_enhanced_timeline_bar(frame_rgb, support_labels, current_time, width, timeline_y, margin, fps)
        
        # 3. 보행 주기 통계 표시
        self.draw_gait_cycle_stats(frame_rgb, gait_cycles, current_time, timeline_y, margin, width)
        
        # 4. 현재 위치 마커 (향상된 버전)
        self.draw_enhanced_current_marker(frame_rgb, current_time, width, timeline_y, margin, fps)
        
        # 5. 주기 구분선 및 라벨
        self.draw_cycle_divisions(frame_rgb, gait_cycles, width, timeline_y, margin, fps)    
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
    
    def analyze_gait_cycles(self, support_labels, fps):
        """보행 주기 분석 및 세분화"""
        if not support_labels:
            return []
        
        gait_cycles = []
        current_cycle = None
        
        for i, label in enumerate(support_labels):
            phase = label.get('phase', 'unknown')
            start_time = label.get('start_frame', 0) / fps
            end_time = label.get('end_frame', 0) / fps
            
            # 새로운 주기 시작 감지 (heel strike 또는 첫 번째 라벨)
            is_cycle_start = (i == 0 or 
                            phase in ['left_stance', 'right_stance'] and 
                            i > 0 and support_labels[i-1].get('phase', '') != phase)
            
            if is_cycle_start:
                # 이전 주기 완료
                if current_cycle:
                    current_cycle['end_time'] = support_labels[i-1].get('end_frame', 0) / fps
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
            current_cycle['end_time'] = support_labels[-1].get('end_frame', 0) / fps
            current_cycle['duration'] = current_cycle['end_time'] - current_cycle['start_time']
            gait_cycles.append(current_cycle)
        
        return gait_cycles    
    def draw_enhanced_timeline_bar(self, frame_rgb, support_labels, current_time, width, timeline_y, margin, fps):
        """향상된 타임라인 바 그리기"""
        total_frames = len(support_labels) * 30  # 대략적 계산
        total_time = total_frames / fps if fps > 0 else 1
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
            start_time = label.get('start_frame', 0) / fps
            end_time = label.get('end_frame', 0) / fps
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
    def analyze_gait_cycles(self, support_labels, fps):
        """보행 주기 분석"""
        gait_cycles = []
        
        if not support_labels:
            return gait_cycles
        
        # 보행 주기 패턴 감지 로직
        cycle_start = None
        current_cycle = []
        
        for label in support_labels:
            phase = label.get('phase', 'unknown')
            start_time = label.get('start_frame', 0) / fps
            end_time = label.get('end_frame', 0) / fps
            
            # 새로운 주기 시작 감지 (left_stance로 시작하는 패턴)
            if phase in ['left_stance', 'left_support'] and cycle_start is None:
                cycle_start = start_time
                current_cycle = [label]
            elif cycle_start is not None:
                current_cycle.append(label)
                
                # 주기 완료 감지
                if (phase in ['left_stance', 'left_support'] and 
                    len(current_cycle) > 3):  # 최소 4개 phase 필요
                    
                    gait_cycles.append({
                        'start_time': cycle_start,
                        'end_time': end_time,
                        'duration': end_time - cycle_start,
                        'phases': current_cycle[:-1]  # 마지막 제외
                    })
                    
                    cycle_start = start_time
                    current_cycle = [label]
        
        return gait_cycles
    
    def draw_gait_cycle_stats(self, frame_rgb, gait_cycles, current_time, timeline_y, margin, width):
        """보행 주기 통계 표시"""
        stats_y = timeline_y - 35
        
        if not gait_cycles:
            cv2.putText(frame_rgb, "보행 주기 분석 중...", (margin + 10, stats_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            return
        
        # 통계 계산
        durations = [cycle['duration'] for cycle in gait_cycles]
        avg_duration = sum(durations) / len(durations) if durations else 0
        cycle_count = len(gait_cycles)
        
        # 현재 주기 찾기
        current_cycle_idx = None
        for i, cycle in enumerate(gait_cycles):
            if cycle['start_time'] <= current_time <= cycle['end_time']:
                current_cycle_idx = i
                break
        
        # 통계 텍스트
        stats_text = f"주기: {cycle_count}개 | 평균: {avg_duration:.1f}s"
        if current_cycle_idx is not None:
            stats_text += f" | 현재: {current_cycle_idx + 1}번째"
        
        cv2.putText(frame_rgb, stats_text, (margin + 10, stats_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 100), 1)
    
    def draw_enhanced_current_marker(self, frame_rgb, current_time, width, timeline_y, margin, fps):
        """향상된 현재 위치 마커"""
        # 전체 시간 추정 (개선 필요)
        total_time = 30.0  # 임시값
        timeline_width = width - 2 * margin - 20
        timeline_start_x = margin + 10
        
        # 현재 위치 계산
        current_x = timeline_start_x + int((current_time / total_time) * timeline_width)
        
        # 마커 그리기 (화살표 모양)
        marker_points = np.array([
            [current_x, timeline_y + 25],      # 상단 점
            [current_x - 8, timeline_y + 10],  # 좌측 하단
            [current_x + 8, timeline_y + 10]   # 우측 하단
        ], np.int32)
        
        # 마커 배경 (그림자 효과)
        shadow_points = marker_points + [2, 2]
        cv2.fillPoly(frame_rgb, [shadow_points], (0, 0, 0))
        
        # 메인 마커
        cv2.fillPoly(frame_rgb, [marker_points], (255, 255, 0))
        cv2.polylines(frame_rgb, [marker_points], True, (255, 255, 255), 2)
        
        # 시간 표시
        time_text = f"{current_time:.1f}s"
        text_size = cv2.getTextSize(time_text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
        text_x = current_x - text_size[0] // 2
        cv2.putText(frame_rgb, time_text, (text_x, timeline_y + 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    def draw_cycle_divisions(self, frame_rgb, gait_cycles, width, timeline_y, margin, fps):
        """주기 구분선 및 라벨"""
        total_time = 30.0  # 임시값
        timeline_width = width - 2 * margin - 20
        timeline_start_x = margin + 10
        timeline_bar_y = timeline_y + 35
        
        for i, cycle in enumerate(gait_cycles):
            start_time = cycle['start_time']
            end_time = cycle['end_time']
            
            # 시작 구분선
            start_x = timeline_start_x + int((start_time / total_time) * timeline_width)
            cv2.line(frame_rgb, (start_x, timeline_bar_y - 5), 
                    (start_x, timeline_bar_y + 30), (255, 255, 255), 2)
            
            # 주기 번호 라벨
            cv2.putText(frame_rgb, f"C{i+1}", (start_x - 10, timeline_bar_y - 8),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    def get_current_phase_info(self, support_labels, current_time, fps):
        """현재 시점의 phase 정보 반환"""
        for label in support_labels:
            start_time = label.get('start_frame', 0) / fps
            end_time = label.get('end_frame', 0) / fps
            
            if start_time <= current_time <= end_time:
                return {
                    'phase': label.get('phase', 'unknown'),
                    'start_time': start_time,
                    'end_time': end_time,
                    'progress': (current_time - start_time) / (end_time - start_time) if end_time > start_time else 0
                }
        
        return None