"""
session_manager.py - 세션 간 데이터 관리

이 모듈은 비디오 검증 시스템의 세션 데이터를 관리합니다.
외부 위젯들과의 데이터 연동을 담당합니다.

Author: Assistant
Date: 2025-06-14
"""

import os
import cv2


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
        
        print("Session Manager 초기화 완료 (외부 연동 모드)")
    
    def set_external_data(self, video_path, support_labels=None, gait_data=None, session_data=None):
        """외부에서 데이터 설정 (data_sync_widget, gait_metrics_widget에서 호출)"""
        # 비디오 정보 추출
        if video_path and os.path.exists(video_path):
            cap = cv2.VideoCapture(video_path)
            if cap.isOpened():
                self.video_path = video_path
                self.video_fps = cap.get(cv2.CAP_PROP_FPS)
                self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.release()
                print(f"비디오 정보 설정: {video_path}, {self.video_fps:.1f}fps, {self.total_frames}프레임")
            else:
                print(f"ERROR: 비디오 파일을 열 수 없습니다: {video_path}")
                return False
        
        # 외부 데이터 설정
        self.external_support_labels = support_labels
        self.external_gait_data = gait_data
        self.external_session_data = session_data
        
        # 데이터 로드 완료 플래그
        self.data_loaded = True
        self.visualization_ready = True
        
        print(f"외부 데이터 설정 완료:")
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
        print(f"비디오 정보 업데이트: {total_frames} 프레임, {fps:.1f} FPS") 