"""
Real-time Inference Pipeline for Crash Detection
Processes video streams and predicts crashes in real-time
"""

import sys
import cv2
import torch
import numpy as np
import yaml
import time
from collections import deque
from pathlib import Path
import argparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # so `python inference/pipeline.py` works too

from ultralytics import YOLO
import torchvision.transforms as T
from scripts.train_fusion import CrashPredictionSystem, enable_mc_dropout
from inference.motion import FORGET_AFTER, time_to_collision, update_motion

ROAD_USERS = {'person', 'bicycle', 'car', 'motorcycle', 'bus', 'truck'}


def draw_detections(frame, detections):
    """Draw bounding boxes on frame."""
    for det in detections:
        bbox = det.get('bbox', [])
        if len(bbox) == 4:
            x, y, w, h = [int(v) for v in bbox]
            conf = det.get('confidence', 0)
            cls = det.get('class', '')
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, f"{cls} {conf:.2f}", (x, y-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return frame


def draw_risk_heatmap(frame, crash_prob, risk_level):
    """Overlay a risk color bar on top of the frame."""
    color = (0, 255, 0)
    if risk_level == 'high':     color = (0, 165, 255)
    if risk_level == 'critical': color = (0, 0, 255)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], 8), color, -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
    return frame


class CrashDetectionPipeline:
    """End-to-end crash detection pipeline"""
    
    def __init__(self, config_path: str):
        """
        Args:
            config_path: Path to inference configuration file
        """
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Device
        self.device = torch.device(
            self.config['edge']['device'] if torch.cuda.is_available() else 'cpu'
        )
        print(f"Using device: {self.device}")
        
        # Initialize components
        self._init_edge_components()
        if self.config['cloud']['enabled']:
            self._init_cloud_components()
        
        # Rolling window of preprocessed frames for the temporal model. It only
        # needs to hold one sequence, so its length is the sequence length.
        seq_length = self.config.get('cloud', {}).get('temporal', {}).get('sequence_length', 30)
        self.feature_buffer = deque(maxlen=seq_length)
        
        # Performance tracking
        self.latency_tracker = {
            'detection': [],
            'tracking': [],
            'cloud': [],
            'total': []
        }
        
        # Alert history
        self.alert_history = []
        
    def _init_edge_components(self):
        """Initialize edge processing components using YOLOv8."""
        det_model_path = self.config.get('models', {}).get(
            'detection', str(ROOT / 'checkpoints/detection/run/weights/best.pt')
        )
        # A bare name such as "yolov8s.pt" is downloaded by Ultralytics on first use.
        is_bare_name = Path(det_model_path).name == det_model_path
        self.detector_model = YOLO(det_model_path) if Path(det_model_path).exists() or is_bare_name else None
        if self.detector_model is None:
            print(f"Warning: detector weights not found at {det_model_path}; detection is off")
        self.track_history = {}  # track_id -> history

    def reset(self):
        """Forget everything about the last video. Call between clips."""
        self.track_history.clear()
        self.feature_buffer.clear()
        # Keep the predictor: a new one re-registers the tracking hook, and the
        # tracker then updates several times per frame.
        predictor = getattr(self.detector_model, 'predictor', None)
        for tracker in getattr(predictor, 'trackers', []):
            tracker.reset()

    def _detect(self, frame):
        """YOLOv8 detection with ByteTrack IDs that persist across frames."""
        # shortcut: tracker state is per process, so run one process per camera
        if self.detector_model is None:
            return []
        conf = self.config['edge'].get('detection', {}).get('confidence_threshold', 0.3)
        results = self.detector_model.track(
            frame, persist=True, tracker='bytetrack.yaml', conf=conf, verbose=False)[0]
        detections = []
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            detections.append({
                'bbox': [float(x1), float(y1), float(x2-x1), float(y2-y1)],
                'confidence': float(box.conf[0]),
                'class': results.names[int(box.cls[0])],
                'track_id': None if box.id is None else int(box.id[0])
            })
        return detections

    def _track(self, detections, now):
        """Add velocity and acceleration to every detection that has a track ID."""
        alpha = self.config['edge'].get('speed_estimation', {}).get('smoothing_alpha', 0.7)
        tracks = [update_motion(self.track_history, dict(det), now, alpha)
                  for det in detections
                  if det.get('track_id') is not None and det['class'] in ROAD_USERS]
        for track_id in [i for i, h in self.track_history.items() if now - h['t'] > FORGET_AFTER]:
            del self.track_history[track_id]
        return tracks

    def _init_cloud_components(self):
        """Initialize cloud processing components."""
        fusion_path = self.config.get('models', {}).get(
            'fusion', str(ROOT / 'checkpoints/fusion/best.pt')
        )
        
        self.fusion_model = None
        if Path(fusion_path).exists():
            print(f"Loading Fusion System from {fusion_path}")
            # dropout must match training (0.15), otherwise MC Dropout has nothing to sample
            self.fusion_model = CrashPredictionSystem(
                d_model=256, n_heads=8, n_layers=4, dropout=0.15, freeze_backbone=True,
                pretrained_backbone=False,  # the checkpoint holds the backbone weights
            ).to(self.device)
            checkpoint = torch.load(fusion_path, map_location=self.device, weights_only=False)
            self.fusion_model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            self.fusion_model.eval()
            self.normalize = T.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            )
        else:
            print(f"Warning: Fusion model not found at {fusion_path}; "
                  "only detection, tracking and time-to-collision will run")

        # Simple risk scorer
        self.risk_thresholds = self.config.get('alerts', {}).get(
            'thresholds', {'critical': 0.9, 'high': 0.7, 'medium': 0.5}
        )
        self.mc_samples = self.config.get('cloud', {}).get(
            'bayesian', {}).get('mc_samples', 5)

    def _compute_risk(self, crash_prob, uncertainty=0):
        """Map crash probability to risk level."""
        score = crash_prob * (1 + uncertainty)
        if score >= self.risk_thresholds.get('critical', 0.9):
            level = 'critical'
        elif score >= self.risk_thresholds.get('high', 0.7):
            level = 'high'
        elif score >= self.risk_thresholds.get('medium', 0.5):
            level = 'medium'
        elif score > 0.1:
            level = 'low'
        else:
            level = 'none'
        return {'level': level, 'score': float(score)}

    def process_frame(self, frame: np.ndarray, timestamp: float = None) -> dict:
        start_time = time.time()
        now = start_time if timestamp is None else timestamp

        # Detection + Tracking
        det_start = time.time()
        detections = self._detect(frame)
        det_time = (time.time() - det_start) * 1000

        track_start = time.time()
        tracks = self._track(detections, now)
        track_time = (time.time() - track_start) * 1000

        features = self._extract_features(frame, tracks)
        self.feature_buffer.append(features)

        result = {
            'detections': detections,
            'tracks': tracks,
            'crash_probability': 0.0,
            'risk_level': 'none',
            'time_to_collision': time_to_collision(tracks, horizon=self._ttc_warning()),
            'alert': None
        }


        seq_length = self.config.get('cloud', {}).get('temporal', {}).get('sequence_length', 30)
        if len(self.feature_buffer) >= seq_length:
            # Cloud processing
            cloud_start = time.time()
            
            if self.config.get('cloud', {}).get('enabled', True) and self.fusion_model is not None:
                # 1. Prepare visual sequence (B, T, 3, 224, 224)
                visual_seq = torch.stack(list(self.feature_buffer)).unsqueeze(0).to(self.device)
                
                # 2. Prepare graph sequence (B, T_g, N, 16)
                # For real-time inference, we approximate T_g by using the current frame's graph
                # expanded over a short pseudo-temporal window, or just pass a single-step graph 
                # (since SimpleSTGNN handles instantaneous risks). The Fusion Model expects (B, T_g, N, 16).
                vehicle_features = self._get_vehicle_features(tracks)
                
                if vehicle_features is not None:
                    # Pad to match training shape (T=10 logic from train_fusion)
                    graph_seq = vehicle_features.unsqueeze(0).unsqueeze(0).expand(1, 10, -1, -1)
                else:
                    # Dummy graph if no vehicles
                    graph_seq = torch.zeros((1, 10, 2, 16), device=self.device)

                with torch.no_grad():
                    # MC Dropout: dropout stays on, BatchNorm stays in eval mode
                    if self.mc_samples > 1:
                        enable_mc_dropout(self.fusion_model)
                    fusion_out = self.fusion_model(visual_seq, graph_seq, mc_samples=self.mc_samples)
                    self.fusion_model.eval()

                crash_prob = fusion_out['probabilities'][0, 1].item()
                
                # Fusion uncertainties
                uncertainty = fusion_out['uncertainty'][0].item() if 'uncertainty' in fusion_out else 0.0
                
                # Graph specific Risk (Fused into alert logic)
                raw_risk = fusion_out['gnn_risk'][0, 0].item()

                risk_info = self._compute_risk(crash_prob, uncertainty)

                result.update({
                    'crash_probability': crash_prob,
                    'uncertainty': uncertainty,
                    'risk_level': risk_info['level'],
                    'risk_score': raw_risk,
                })

                if risk_info['level'] in ['high', 'critical']:
                    alert = self._generate_alert(result, tracks)
                    result['alert'] = alert
                    self.alert_history.append(alert)

            cloud_time = (time.time() - cloud_start) * 1000
            self.latency_tracker['cloud'].append(cloud_time)
        
        if result['time_to_collision'] is not None:
            if result['risk_level'] != 'critical':
                result['risk_level'] = 'high'
            if result['alert'] is None:
                result['alert'] = self._generate_alert(result, tracks)
                self.alert_history.append(result['alert'])
            result['alert']['time_to_collision'] = result['time_to_collision']

        # Track latencies
        total_time = (time.time() - start_time) * 1000
        self.latency_tracker['detection'].append(det_time)
        self.latency_tracker['tracking'].append(track_time)
        self.latency_tracker['total'].append(total_time)
        
        result['latency'] = {
            'detection': det_time,
            'tracking': track_time,
            'total': total_time
        }
        
        return result
    
    def _ttc_warning(self) -> float:
        """Warn when a collision is predicted within this many seconds."""
        return self.config.get('alerts', {}).get('ttc_warning_seconds', 5.0)

    def _extract_features(self, frame: np.ndarray, tracks: list) -> torch.Tensor:
        """
        Resize and normalize image for ResNet backbone
        
        Args:
            frame: (H, W, 3)
            tracks: List of track objects
        
        Returns:
            frames_t: (3, 224, 224) RGB PyTorch Tensor
        """
        frame_resized = cv2.resize(frame, (224, 224))
        # Swap BGR to RGB
        frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
        
        frames_t = torch.from_numpy(frame_rgb).float() / 255.0
        frames_t = frames_t.permute(2, 0, 1) # HWC to CHW
        
        if hasattr(self, 'normalize'):
            frames_t = self.normalize(frames_t)
            
        return frames_t
    
    def _get_vehicle_features(self, tracks: list) -> torch.Tensor:
        """
        Extract vehicle features for graph construction
        
        Args:
            tracks: List of track objects
        
        Returns:
            features: (num_vehicles, feature_dim)
        """
        if not tracks:
            return None
        
        features = []
        for track in tracks:
            # Extract position, velocity, etc.
            bbox = track['bbox']  # [x, y, w, h]
            x = bbox[0] + bbox[2] / 2
            y = bbox[1] + bbox[3] / 2
            
            # Velocity (from track history if available)
            vx = track.get('vx', 0.0)
            vy = track.get('vy', 0.0)
            
            # Acceleration
            ax = track.get('ax', 0.0)
            ay = track.get('ay', 0.0)
            
            # Other features
            heading = track.get('heading', 0.0)
            length = bbox[3]
            width = bbox[2]
            
            class_name = track.get('class', '')
            class_id = 1.0 if class_name == 'car' else 2.0 if class_name in ['truck', 'bus'] else 0.0
            
            feat = torch.tensor([
                x, y, vx, vy, ax, ay, heading, length, width,
                class_id, 0, 0, 0, 0, 0, 0  # Padding to 16
            ], dtype=torch.float32)
            
            features.append(feat)
        
        return torch.stack(features).to(self.device) if features else None
    
    def _generate_alert(self, result: dict, tracks: list) -> dict:
        """Generate alert information"""
        alert = {
            'timestamp': time.time(),
            'crash_probability': result['crash_probability'],
            'risk_level': result['risk_level'],
            'risk_score': result.get('risk_score', 0.0),
            'num_vehicles_involved': len(tracks),
            'uncertainty': result.get('uncertainty', 0.0),
            'recommended_action': self._get_recommended_action(result['risk_level'])
        }
        
        return alert
    
    def _get_recommended_action(self, risk_level: str) -> str:
        """Get recommended action based on risk level"""
        actions = {
            'critical': 'IMMEDIATE: Dispatch emergency services, activate traffic signals',
            'high': 'ALERT: Prepare emergency services, warn nearby vehicles',
            'medium': 'MONITOR: Increase surveillance, log event',
            'low': 'LOG: Record for analysis'
        }
        return actions.get(risk_level, 'NONE')
    
    def run_video(self, video_path: str, output_path: str = None, display: bool = True):
        """
        Run pipeline on a video file or stream.

        Args:
            video_path: Path to input video, or an RTSP URL
            output_path: File or folder to save the annotated video (optional)
            display: Show a preview window. Turn off on servers and in Docker.
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        # Get video properties (streams often report 0 FPS)
        source_fps = cap.get(cv2.CAP_PROP_FPS) or 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Video writer. A folder gets <input name>_annotated.mp4 inside it.
        out = None
        if output_path:
            output_path = Path(output_path)
            if output_path.suffix == '' or output_path.is_dir():
                output_path.mkdir(parents=True, exist_ok=True)
                output_path = output_path / f"{Path(video_path).stem or 'stream'}_annotated.mp4"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(str(output_path), fourcc, source_fps, (width, height))
            print(f"Writing annotated video to {output_path}")
        
        frame_count = 0
        is_file = Path(video_path).exists()
        print(f"Processing video at {source_fps:.0f} FPS...")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process frame
            # video files run faster or slower than real time, so use the frame's own time
            result = self.process_frame(frame, frame_count / source_fps if is_file else None)
            
            # Visualize
            if self.config['output']['draw_detections']:
                frame = draw_detections(frame, result['detections'])
            
            if self.config['output']['draw_risk_heatmap'] and result['crash_probability'] > 0:
                frame = draw_risk_heatmap(
                    frame, 
                    result['crash_probability'],
                    result.get('risk_level', 'none')
                )
            
            # Display alert
            if result['alert']:
                cv2.putText(
                    frame,
                    f"ALERT: {result['risk_level'].upper()}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 0, 255),
                    2
                )
                cv2.putText(
                    frame,
                    f"Crash Prob: {result['crash_probability']:.2%}" if result['time_to_collision'] is None
                    else f"Collision in {result['time_to_collision']:.1f}s",
                    (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )
            
            # Write frame
            if out is not None:
                out.write(frame)
            
            # Display
            if display:
                cv2.imshow('Crash Detection', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            frame_count += 1
            if frame_count % 100 == 0:
                avg_latency = np.mean(self.latency_tracker['total'][-100:])
                print(f"Processed {frame_count} frames, Avg latency: {avg_latency:.2f}ms")
        
        # Cleanup
        cap.release()
        if out is not None:
            out.release()
        if display:
            cv2.destroyAllWindows()
        
        # Print statistics
        self.print_statistics()
    
    def print_statistics(self):
        """Print pipeline statistics"""
        print("\n" + "="*50)
        print("PIPELINE STATISTICS")
        print("="*50)
        
        for key in ['detection', 'tracking', 'cloud', 'total']:
            if self.latency_tracker[key]:
                times = self.latency_tracker[key]
                print(f"\n{key.upper()} Latency:")
                print(f"  Mean: {np.mean(times):.2f}ms")
                print(f"  Median: {np.median(times):.2f}ms")
                print(f"  P95: {np.percentile(times, 95):.2f}ms")
                print(f"  P99: {np.percentile(times, 99):.2f}ms")
        
        print(f"\nTotal Alerts Generated: {len(self.alert_history)}")
        
        if self.alert_history:
            risk_levels = [a['risk_level'] for a in self.alert_history]
            print("\nAlert Distribution:")
            for level in ['critical', 'high', 'medium', 'low']:
                count = risk_levels.count(level)
                print(f"  {level}: {count}")


def main():
    parser = argparse.ArgumentParser(description='Crash Detection Inference')
    parser.add_argument('--video', type=str, help='Path to video file')
    parser.add_argument('--rtsp', type=str, help='RTSP stream URL')
    parser.add_argument('--config', type=str, default='configs/inference_config.yaml',
                       help='Path to config file')
    parser.add_argument('--output', type=str, help='Output video file, or a folder to put it in')
    parser.add_argument('--no-display', action='store_true',
                        help='Do not open a preview window (servers, Docker, SSH)')
    
    args = parser.parse_args()
    if not (args.video or args.rtsp):
        parser.error("specify --video or --rtsp")
    
    # Initialize pipeline
    pipeline = CrashDetectionPipeline(args.config)
    pipeline.run_video(args.video or args.rtsp, args.output, display=not args.no_display)


if __name__ == "__main__":
    main()
