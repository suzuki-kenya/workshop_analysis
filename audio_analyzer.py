#!/usr/bin/env python3
"""
高度な音声分析モジュール
クロストーク抑制、話者分離、最適マイク選択などの機能を提供
"""

import numpy as np
import librosa
from scipy import signal
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import logging
import torch

logger = logging.getLogger(__name__)


class AudioAnalyzer:
    """高度な音声分析クラス"""
    
    def __init__(self, sample_rate: int = 16000):
        """
        初期化
        
        Args:
            sample_rate: サンプリングレート（Hz）
        """
        self.sr = sample_rate
        self.window_size = 0.5  # エネルギー計算のウィンドウサイズ（秒）
        self.window_samples = int(self.window_size * self.sr)
    
    def find_offset_advanced(self, ref_audio: np.ndarray, target_audio: np.ndarray, 
                             sr: int = None) -> float:
        """
        高度な同期オフセット検出（複数ポイントで検証）
        
        Args:
            ref_audio: 参照音声
            target_audio: 対象音声
            sr: サンプリングレート（Noneの場合はself.srを使用）
            
        Returns:
            オフセット（秒）
        """
        if sr is None:
            sr = self.sr
        
        min_length = min(len(ref_audio), len(target_audio))
        
        # 複数のセグメントで検証（冒頭、中間、末尾）
        test_segments = []
        segment_length = min(sr * 30, min_length // 3)  # 30秒または1/3長
        
        if min_length > segment_length * 3:
            test_segments = [
                (0, segment_length),  # 冒頭
                (min_length // 3, segment_length),  # 1/3位置
                (min_length // 2, segment_length),  # 中間
                (min_length - segment_length, segment_length)  # 末尾
            ]
        else:
            test_segments = [(0, min(min_length, sr * 30))]
        
        offsets = []
        correlations = []
        
        for start_idx, seg_len in test_segments:
            ref_seg = ref_audio[start_idx:start_idx + seg_len]
            target_seg = target_audio[start_idx:min(start_idx + seg_len * 2, len(target_audio))]
            
            if len(ref_seg) < sr or len(target_seg) < sr:
                continue
            
            # 正規化クロスコリレーション
            ref_norm = (ref_seg - np.mean(ref_seg)) / (np.std(ref_seg) + 1e-8)
            target_norm = (target_seg - np.mean(target_seg)) / (np.std(target_seg) + 1e-8)
            
            correlation = signal.correlate(ref_norm, target_norm, mode='valid')
            max_idx = np.argmax(np.abs(correlation))
            offset_samples = max_idx - len(ref_seg) + 1
            offset_seconds = offset_samples / sr
            max_corr = np.abs(correlation[max_idx])
            
            offsets.append(offset_seconds)
            correlations.append(max_corr)
        
        # 最も信頼性の高い結果を返す（相関が高いもの）
        if offsets:
            best_idx = np.argmax(correlations)
            return offsets[best_idx]
        return 0.0
    
    def calculate_energy(self, audio: np.ndarray, window_samples: int = None) -> np.ndarray:
        """
        音声のエネルギー（音量）を計算
        
        Args:
            audio: 音声データ
            window_samples: ウィンドウサイズ（サンプル数）
            
        Returns:
            各ウィンドウのエネルギー配列
        """
        if window_samples is None:
            window_samples = self.window_samples
        
        # RMS（Root Mean Square）エネルギーを計算
        num_windows = len(audio) // window_samples
        energies = []
        
        for i in range(num_windows):
            window = audio[i * window_samples:(i + 1) * window_samples]
            energy = np.sqrt(np.mean(window ** 2))
            energies.append(energy)
        
        return np.array(energies)
    
    def find_dominant_mic(self, audio_files: List[str], 
                         time_window: Tuple[float, float]) -> Tuple[int, float]:
        """
        指定された時間区間で、最もエネルギーが大きいマイクを特定
        
        Args:
            audio_files: 音声ファイルパスのリスト
            time_window: (開始秒, 終了秒)のタプル
            
        Returns:
            (マイクインデックス, 最大エネルギー)のタプル
        """
        start_sec, end_sec = time_window
        start_sample = int(start_sec * self.sr)
        end_sample = int(end_sec * self.sr)
        
        max_energy = -1
        dominant_mic_idx = 0
        
        for idx, audio_file in enumerate(audio_files):
            try:
                audio, sr = librosa.load(audio_file, sr=self.sr, mono=True)
                
                # 指定区間を抽出
                if len(audio) > end_sample:
                    segment = audio[start_sample:end_sample]
                elif len(audio) > start_sample:
                    segment = audio[start_sample:]
                else:
                    continue
                
                # エネルギーを計算
                energy = np.sqrt(np.mean(segment ** 2))
                
                if energy > max_energy:
                    max_energy = energy
                    dominant_mic_idx = idx
                    
            except Exception as e:
                logger.warning(f"マイク {idx} の読み込みエラー: {e}")
                continue
        
        return dominant_mic_idx, max_energy
    
    def suppress_crosstalk(self, audio_files: List[str], 
                           sync_offsets: List[float],
                           time_segments: List[Tuple[float, float]]) -> Dict[str, np.ndarray]:
        """
        クロストークを抑制した音声を生成
        各時間区間で最も適切なマイクを選択
        
        Args:
            audio_files: 音声ファイルパスのリスト
            sync_offsets: 各ファイルの同期オフセット（秒）
            time_segments: 分析する時間区間のリスト [(start, end), ...]
            
        Returns:
            {区間ID: 最適化された音声データ}の辞書
        """
        # 全ファイルを読み込み
        loaded_audios = []
        max_length = 0
        
        for audio_file, offset in zip(audio_files, sync_offsets):
            try:
                audio, sr = librosa.load(audio_file, sr=self.sr, mono=True)
                
                # オフセットを適用
                if offset > 0:
                    padding = int(offset * sr)
                    audio = np.concatenate([np.zeros(padding), audio])
                elif offset < 0:
                    cut_samples = int(abs(offset) * sr)
                    audio = audio[cut_samples:]
                
                loaded_audios.append(audio)
                max_length = max(max_length, len(audio))
                
            except Exception as e:
                logger.error(f"音声ファイル読み込みエラー {audio_file}: {e}")
                loaded_audios.append(None)
        
        # 各区間で最適なマイクを選択
        optimized_segments = {}
        
        for seg_idx, (start_sec, end_sec) in enumerate(time_segments):
            start_sample = int(start_sec * self.sr)
            end_sample = int(end_sec * self.sr)
            
            # 各マイクのエネルギーを計算
            energies = []
            segments = []
            
            for audio in loaded_audios:
                if audio is None:
                    energies.append(-1)
                    segments.append(None)
                    continue
                
                if len(audio) > end_sample:
                    segment = audio[start_sample:end_sample]
                elif len(audio) > start_sample:
                    segment = audio[start_sample:]
                    # パディング
                    segment = np.pad(segment, (0, end_sample - len(segment)), mode='constant')
                else:
                    energies.append(-1)
                    segments.append(None)
                    continue
                
                energy = np.sqrt(np.mean(segment ** 2))
                energies.append(energy)
                segments.append(segment)
            
            # 最もエネルギーが大きいマイクを選択
            if energies and max(energies) > 0:
                best_mic_idx = np.argmax(energies)
                optimized_segments[f"segment_{seg_idx}"] = segments[best_mic_idx]
                logger.info(f"区間 {seg_idx} ({start_sec:.1f}-{end_sec:.1f}秒): "
                          f"マイク {best_mic_idx} を選択 (エネルギー: {energies[best_mic_idx]:.4f})")
        
        return optimized_segments
    
    def analyze_speaker_activity(self, audio_files: List[str],
                                sync_offsets: List[float],
                                segment_duration: float = 1.0) -> Dict:
        """
        各マイクの話者活動を分析
        
        Args:
            audio_files: 音声ファイルパスのリスト
            sync_offsets: 各ファイルの同期オフセット（秒）
            segment_duration: 分析セグメントの長さ（秒）
            
        Returns:
            分析結果の辞書
        """
        # 全ファイルを読み込み
        loaded_audios = []
        max_length = 0
        
        for audio_file, offset in zip(audio_files, sync_offsets):
            try:
                audio, sr = librosa.load(audio_file, sr=self.sr, mono=True)
                
                # オフセットを適用
                if offset > 0:
                    padding = int(offset * sr)
                    audio = np.concatenate([np.zeros(padding), audio])
                elif offset < 0:
                    cut_samples = int(abs(offset) * sr)
                    audio = audio[cut_samples:]
                
                loaded_audios.append(audio)
                max_length = max(max_length, len(audio))
                
            except Exception as e:
                logger.error(f"音声ファイル読み込みエラー {audio_file}: {e}")
                loaded_audios.append(None)
        
        # 各セグメントで最も活動的なマイクを記録
        segment_samples = int(segment_duration * self.sr)
        num_segments = max_length // segment_samples
        
        activity_map = {
            'segments': [],
            'mic_activity': {i: 0 for i in range(len(audio_files))}
        }
        
        for seg_idx in range(num_segments):
            start_sample = seg_idx * segment_samples
            end_sample = min((seg_idx + 1) * segment_samples, max_length)
            time_start = start_sample / self.sr
            time_end = end_sample / self.sr
            
            # 各マイクのエネルギーを計算
            energies = []
            for audio in loaded_audios:
                if audio is None or len(audio) <= start_sample:
                    energies.append(-1)
                    continue
                
                segment = audio[start_sample:min(end_sample, len(audio))]
                if len(segment) < segment_samples // 2:  # 短すぎる場合はスキップ
                    energies.append(-1)
                    continue
                
                energy = np.sqrt(np.mean(segment ** 2))
                energies.append(energy)
            
            # 最も活動的なマイクを記録
            if energies and max(energies) > 0:
                best_mic_idx = int(np.argmax(energies))  # int型に変換
                energy_value = float(energies[best_mic_idx])  # float型に変換
                activity_map['segments'].append({
                    'start': float(time_start),  # float型に変換
                    'end': float(time_end),  # float型に変換
                    'dominant_mic': best_mic_idx,
                    'energy': energy_value
                })
                activity_map['mic_activity'][best_mic_idx] += 1
        
        # NumPy型をPython標準型に変換
        activity_map['mic_activity'] = {int(k): int(v) for k, v in activity_map['mic_activity'].items()}
        
        return activity_map
    
    def create_optimized_audio(self, audio_files: List[str],
                              sync_offsets: List[float],
                              activity_map: Dict) -> np.ndarray:
        """
        分析結果に基づいて最適化された音声を生成
        
        Args:
            audio_files: 音声ファイルパスのリスト
            sync_offsets: 各ファイルの同期オフセット（秒）
            activity_map: analyze_speaker_activity()の結果
            
        Returns:
            最適化された音声データ
        """
        # 全ファイルを読み込み
        loaded_audios = []
        max_length = 0
        
        for audio_file, offset in zip(audio_files, sync_offsets):
            try:
                audio, sr = librosa.load(audio_file, sr=self.sr, mono=True)
                
                # オフセットを適用
                if offset > 0:
                    padding = int(offset * sr)
                    audio = np.concatenate([np.zeros(padding), audio])
                elif offset < 0:
                    cut_samples = int(abs(offset) * sr)
                    audio = audio[cut_samples:]
                
                loaded_audios.append(audio)
                max_length = max(max_length, len(audio))
                
            except Exception as e:
                logger.error(f"音声ファイル読み込みエラー {audio_file}: {e}")
                loaded_audios.append(None)
        
        # 各セグメントで最適なマイクを選択して結合
        optimized_audio = np.zeros(max_length)
        
        for segment_info in activity_map['segments']:
            start_sec = segment_info['start']
            end_sec = segment_info['end']
            mic_idx = segment_info['dominant_mic']
            
            start_sample = int(start_sec * self.sr)
            end_sample = int(end_sec * self.sr)
            
            if loaded_audios[mic_idx] is not None:
                audio = loaded_audios[mic_idx]
                if len(audio) > end_sample:
                    optimized_audio[start_sample:end_sample] = audio[start_sample:end_sample]
                elif len(audio) > start_sample:
                    segment = audio[start_sample:]
                    optimized_audio[start_sample:start_sample + len(segment)] = segment
        
        return optimized_audio


def analyze_with_pyannote(audio_file: str, hf_token: Optional[str] = None) -> Dict:
    """
    Pyannote.audioを使用した話者分離分析
    
    Args:
        audio_file: 音声ファイルパス
        hf_token: Hugging Faceトークン（オプション）
        
    Returns:
        話者分離結果の辞書
    """
    try:
        from pyannote.audio import Pipeline
        
        if hf_token is None:
            import os
            hf_token = os.getenv("HF_TOKEN")
        
        if hf_token is None:
            logger.warning("Hugging Faceトークンが設定されていません。Pyannote.audioは使用できません。")
            return {}
        
        logger.info("Pyannote.audioパイプラインをロード中...")
        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization",
            use_auth_token=hf_token
        )
        
        logger.info("話者分離を実行中...")
        diarization = pipeline(audio_file)
        
        # 結果を整理
        segments = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            segments.append({
                'start': turn.start,
                'end': turn.end,
                'speaker': speaker
            })
        
        logger.info(f"話者分離完了: {len(segments)}セグメント検出")
        return {'segments': segments}
        
    except ImportError:
        logger.error("pyannote.audioがインストールされていません。")
        logger.info("インストール: pip install pyannote.audio")
        return {}
    except Exception as e:
        logger.error(f"Pyannote.audioエラー: {e}")
        return {}


if __name__ == "__main__":
    # テスト用のコード
    logging.basicConfig(level=logging.INFO)
    
    analyzer = AudioAnalyzer()
    print("AudioAnalyzerクラスが正常に初期化されました。")

