#!/usr/bin/env python3
"""
Skeleton Video Processor - 독립 실행 스크립트

기능:
1. 영상 파일 입력 (mp4, avi, mov 등)
2. MediaPipe로 관절 데이터 추출
3. 관절을 영상에 오버레이
4. 결과 영상 저장
5. 진행률 표시

사용법:
python skeleton_video_processor.py input_video.mp4 [output_video.mp4]

Author: Assistant
Date: 2025-01-14
"""

import cv2
import numpy as np
import mediapipe as mp
import argparse
import os
import sys
from pathlib import Path
import time
from typing import Optional, Tuple

# MediaPipe 초기화
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

class SkeletonVideoProcessor:
    """비디오 골격 처리기"""
    
    def __init__(self, confidence_threshold=0.5):
        """
        초기화
        
        Args:
            confidence_threshold: 감지 신뢰도 임계값
        """
        self.confidence_threshold = confidence_threshold
        self.pose_detector = None
        self.total_frames = 0
        self.processed_frames = 0
        self.start_time = None
        
    def initialize_pose_detector(self):
        """포즈 검출기 초기화"""
        self.pose_detector = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,  # 0: 가벼움, 1: 균형, 2: 정확함
            enable_segmentation=False,
            min_detection_confidence=self.confidence_threshold,
            min_tracking_confidence=self.confidence_threshold,
            smooth_landmarks=True
        )
        print("✅ MediaPipe 포즈 검출기 초기화 완료")
    
    def get_video_info(self, video_path: str) -> Tuple[int, int, float, int]:
        """
        비디오 정보 가져오기
        
        Returns:
            (width, height, fps, total_frames)
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"비디오를 열 수 없습니다: {video_path}")
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        cap.release()
        return width, height, fps, total_frames
    
    def draw_enhanced_skeleton(self, frame: np.ndarray, pose_results) -> np.ndarray:
        """
        향상된 골격 그리기
        
        Args:
            frame: 입력 프레임
            pose_results: MediaPipe 포즈 결과
            
        Returns:
            골격이 그려진 프레임
        """
        if not pose_results.pose_landmarks:
            return frame
        
        # 기본 골격 그리기 (호환성을 위해 수동 스타일 설정)
        landmark_style = mp_drawing.DrawingSpec(color=(0, 128, 255), thickness=2, circle_radius=3)
        connection_style = mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2)
        
        mp_drawing.draw_landmarks(
            frame,
            pose_results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=landmark_style,
            connection_drawing_spec=connection_style
        )
        
        # 중요 관절 강조 (발목, 무릎, 엉덩이)
        landmarks = pose_results.pose_landmarks.landmark
        height, width = frame.shape[:2]
        
        # 강조할 관절 인덱스
        important_joints = {
            'left_ankle': mp_pose.PoseLandmark.LEFT_ANKLE.value,
            'right_ankle': mp_pose.PoseLandmark.RIGHT_ANKLE.value,
            'left_knee': mp_pose.PoseLandmark.LEFT_KNEE.value,
            'right_knee': mp_pose.PoseLandmark.RIGHT_KNEE.value,
            'left_hip': mp_pose.PoseLandmark.LEFT_HIP.value,
            'right_hip': mp_pose.PoseLandmark.RIGHT_HIP.value,
        }
        
        # 중요 관절에 큰 원 그리기
        for joint_name, joint_idx in important_joints.items():
            landmark = landmarks[joint_idx]
            if landmark.visibility > 0.5:  # 충분히 보이는 경우만
                x = int(landmark.x * width)
                y = int(landmark.y * height)
                
                # 발목은 빨간색, 무릎은 파란색, 엉덩이는 초록색
                if 'ankle' in joint_name:
                    color = (0, 0, 255)  # 빨간색
                    radius = 8
                elif 'knee' in joint_name:
                    color = (255, 0, 0)  # 파란색
                    radius = 6
                else:  # hip
                    color = (0, 255, 0)  # 초록색
                    radius = 6
                
                cv2.circle(frame, (x, y), radius, color, -1)
                cv2.circle(frame, (x, y), radius + 2, (255, 255, 255), 2)
        
        return frame
    
    def add_info_overlay(self, frame: np.ndarray, frame_idx: int, 
                        pose_detected: bool, processing_time: float) -> np.ndarray:
        """
        정보 오버레이 추가
        
        Args:
            frame: 입력 프레임
            frame_idx: 현재 프레임 인덱스
            pose_detected: 포즈 감지 여부
            processing_time: 처리 시간
            
        Returns:
            정보가 추가된 프레임
        """
        height, width = frame.shape[:2]
        
        # 반투명 배경
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (400, 120), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # 정보 텍스트
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2
        
        # 프레임 정보
        progress = (frame_idx + 1) / self.total_frames * 100
        cv2.putText(frame, f"Frame: {frame_idx + 1:,} / {self.total_frames:,} ({progress:.1f}%)",
                   (20, 35), font, font_scale, (255, 255, 255), thickness)
        
        # 포즈 감지 상태
        status_text = "Pose: Detected" if pose_detected else "Pose: Not Detected"
        status_color = (0, 255, 0) if pose_detected else (0, 0, 255)
        cv2.putText(frame, status_text, (20, 60), font, font_scale, status_color, thickness)
        
        # 처리 속도
        fps = 1.0 / processing_time if processing_time > 0 else 0
        cv2.putText(frame, f"Processing: {fps:.1f} FPS", (20, 85), font, font_scale, (255, 255, 0), thickness)
        
        # 예상 남은 시간
        if self.start_time and frame_idx > 0:
            elapsed = time.time() - self.start_time
            avg_time_per_frame = elapsed / (frame_idx + 1)
            remaining_frames = self.total_frames - frame_idx - 1
            eta_seconds = remaining_frames * avg_time_per_frame
            eta_minutes = int(eta_seconds // 60)
            eta_seconds = int(eta_seconds % 60)
            cv2.putText(frame, f"ETA: {eta_minutes:02d}:{eta_seconds:02d}", 
                       (20, 110), font, font_scale, (0, 255, 255), thickness)
        
        return frame
    
    def process_video(self, input_path: str, output_path: str, 
                     show_info_overlay: bool = True) -> bool:
        """
        비디오 처리
        
        Args:
            input_path: 입력 비디오 경로
            output_path: 출력 비디오 경로
            show_info_overlay: 정보 오버레이 표시 여부
            
        Returns:
            성공 여부
        """
        print(f"🎬 비디오 처리 시작: {input_path}")
        
        # 비디오 정보 가져오기
        try:
            width, height, fps, total_frames = self.get_video_info(input_path)
            self.total_frames = total_frames
            print(f"📊 비디오 정보: {width}x{height}, {fps:.1f}fps, {total_frames:,} 프레임")
        except Exception as e:
            print(f"❌ 비디오 정보 가져오기 실패: {e}")
            return False
        
        # 포즈 검출기 초기화
        self.initialize_pose_detector()
        
        # 비디오 열기
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            print(f"❌ 비디오를 열 수 없습니다: {input_path}")
            return False
        
        # 비디오 작성기 설정
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        if not out.isOpened():
            print(f"❌ 출력 비디오를 생성할 수 없습니다: {output_path}")
            cap.release()
            return False
        
        print(f"💾 출력 경로: {output_path}")
        print(f"🚀 처리 시작...")
        
        self.start_time = time.time()
        frame_idx = 0
        pose_detected_count = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                process_start = time.time()
                
                # RGB 변환
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # 포즈 검출
                pose_results = self.pose_detector.process(frame_rgb)
                
                # 골격 그리기
                pose_detected = pose_results.pose_landmarks is not None
                if pose_detected:
                    frame = self.draw_enhanced_skeleton(frame, pose_results)
                    pose_detected_count += 1
                
                # 정보 오버레이 추가
                if show_info_overlay:
                    processing_time = time.time() - process_start
                    frame = self.add_info_overlay(frame, frame_idx, pose_detected, processing_time)
                
                # 프레임 저장
                out.write(frame)
                
                # 진행률 표시 (매 100프레임마다)
                if frame_idx % 100 == 0 or frame_idx == total_frames - 1:
                    progress = (frame_idx + 1) / total_frames * 100
                    elapsed = time.time() - self.start_time
                    fps_current = (frame_idx + 1) / elapsed
                    print(f"📈 진행률: {progress:6.1f}% ({frame_idx + 1:,}/{total_frames:,}) | "
                          f"속도: {fps_current:.1f} FPS | "
                          f"포즈 감지율: {pose_detected_count/(frame_idx+1)*100:.1f}%")
                
                frame_idx += 1
                
        except KeyboardInterrupt:
            print("\n⚠️ 사용자에 의해 중단됨")
            return False
        except Exception as e:
            print(f"❌ 처리 중 오류 발생: {e}")
            return False
        finally:
            # 리소스 정리
            cap.release()
            out.release()
            if self.pose_detector:
                self.pose_detector.close()
        
        # 처리 완료 통계
        total_time = time.time() - self.start_time
        avg_fps = total_frames / total_time
        pose_detection_rate = pose_detected_count / total_frames * 100
        
        print(f"\n✅ 처리 완료!")
        print(f"📊 처리 통계:")
        print(f"   • 총 처리 시간: {total_time:.1f}초")
        print(f"   • 평균 처리 속도: {avg_fps:.1f} FPS")
        print(f"   • 포즈 감지율: {pose_detection_rate:.1f}% ({pose_detected_count:,}/{total_frames:,})")
        print(f"💾 결과 저장: {output_path}")
        
        return True

def main():
    """메인 함수"""
    parser = argparse.ArgumentParser(
        description="영상에서 관절 데이터를 추출하고 시각화하여 저장",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
사용 예시:
  python skeleton_video_processor.py video.mp4
  python skeleton_video_processor.py video.mp4 output.mp4
  python skeleton_video_processor.py video.mp4 --confidence 0.7 --no-overlay
        """
    )
    
    parser.add_argument('input_video', help='입력 비디오 파일 경로')
    parser.add_argument('output_video', nargs='?', help='출력 비디오 파일 경로 (선택사항)')
    parser.add_argument('--confidence', type=float, default=0.5, 
                       help='포즈 감지 신뢰도 임계값 (기본값: 0.5)')
    parser.add_argument('--no-overlay', action='store_true',
                       help='정보 오버레이 표시 안함')
    
    args = parser.parse_args()
    
    # 입력 파일 검증
    input_path = Path(args.input_video)
    if not input_path.exists():
        print(f"❌ 입력 파일이 존재하지 않습니다: {input_path}")
        sys.exit(1)
    
    # 출력 파일 경로 설정
    if args.output_video:
        output_path = args.output_video
    else:
        # 자동 생성: input_skeleton.mp4
        output_path = input_path.parent / f"{input_path.stem}_skeleton{input_path.suffix}"
    
    # 출력 디렉토리 생성
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    print("🦴 Skeleton Video Processor")
    print("=" * 50)
    print(f"📁 입력: {input_path}")
    print(f"📁 출력: {output_path}")
    print(f"🎯 신뢰도 임계값: {args.confidence}")
    print(f"📊 정보 오버레이: {'비활성화' if args.no_overlay else '활성화'}")
    print("=" * 50)
    
    # 처리기 생성 및 실행
    processor = SkeletonVideoProcessor(confidence_threshold=args.confidence)
    
    try:
        success = processor.process_video(
            input_path=str(input_path),
            output_path=str(output_path),
            show_info_overlay=not args.no_overlay
        )
        
        if success:
            print(f"\n🎉 성공적으로 완료되었습니다!")
            print(f"📂 결과 파일을 확인하세요: {output_path}")
            sys.exit(0)
        else:
            print(f"\n❌ 처리 실패")
            sys.exit(1)
            
    except KeyboardInterrupt:
        print(f"\n⚠️ 사용자에 의해 중단됨")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ 예상치 못한 오류: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main() 