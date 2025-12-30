#!/usr/bin/env python3
"""
ワークショップ音声処理メインスクリプト
複数のマイクロレコーダーから録音された音声ファイルを同期補正し、
音源分離、話者分離、文字起こしを実施します。
"""

import os
import sys
import argparse
import logging
import json
import time
from pathlib import Path
from typing import List, Dict, Tuple
import numpy as np
import librosa
import soundfile as sf
from scipy import signal
import torch
import torchaudio
from speechbrain.inference.separation import SepformerSeparation as separator
import whisperx
import pandas as pd
from tqdm import tqdm

from config import Config
from output_utils import save_json, save_srt, save_csv, save_excel, save_metrics

# ログ設定
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('processing.log', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


class AudioProcessor:
    """音声処理クラス"""
    
    def __init__(self, config: Config):
        self.config = config
        self.metrics = {
            'sync_offsets': {},
            'separation_scores': {},
            'speaker_count': 0,
            'processing_times': {}
        }
        # モデルのキャッシュ（メモリ効率化とsegmentation fault回避）
        self._whisper_model_cache = None
        self._device = None
    
    def find_sync_offset(self, ref_audio: np.ndarray, target_audio: np.ndarray, 
                        sr: int = 16000) -> float:
        """
        クロスコリレーションを使用して同期オフセットを計算（改善版）
        複数のセグメントで計算して最も信頼性の高い結果を返す
        
        Args:
            ref_audio: 参照音声（基準）
            target_audio: 対象音声
            sr: サンプリングレート
            
        Returns:
            オフセット（秒）
        """
        # より長いセグメントを使用（最大30秒、または最小ファイル長の1/3）
        min_length = min(len(ref_audio), len(target_audio))
        segment_length = min(min_length // 3, sr * 30)
        
        if segment_length < sr:  # 1秒未満の場合は短縮
            segment_length = min(min_length, sr * 10)
        
        # 複数のセグメント位置で計算して最も一致する結果を選ぶ
        test_segments = [0]  # 開始位置
        if segment_length * 2 < min_length:
            test_segments.append(min_length // 3)  # 1/3位置
        if segment_length * 3 < min_length:
            test_segments.append(min_length // 2)  # 1/2位置
        
        best_offset = 0.0
        best_correlation = -1.0
        
        for seg_start in test_segments:
            ref_seg = ref_audio[seg_start:seg_start + segment_length]
            target_seg_len = segment_length + int(self.config.max_sync_offset * sr * 2)
            target_seg = target_audio[seg_start:min(seg_start + target_seg_len, len(target_audio))]
            
            if len(ref_seg) < sr or len(target_seg) < sr:
                continue
            
            # 正規化クロスコリレーション
            ref_normalized = (ref_seg - np.mean(ref_seg)) / (np.std(ref_seg) + 1e-8)
            target_normalized = (target_seg - np.mean(target_seg)) / (np.std(target_seg) + 1e-8)
            
            correlation = signal.correlate(ref_normalized, target_normalized, mode='valid')
            
            # 最大相関位置を検出
            max_idx = np.argmax(np.abs(correlation))
            offset_samples = max_idx - len(ref_seg) + 1
            offset_seconds = offset_samples / sr
            max_corr_value = np.abs(correlation[max_idx])
            
            # より高い相関を持つ結果を採用
            if max_corr_value > best_correlation:
                best_correlation = max_corr_value
                best_offset = offset_seconds
        
        # 最大オフセットを超えている場合は警告を出すが、計算値を使用
        if abs(best_offset) > self.config.max_sync_offset:
            logger.warning(f"計算されたオフセット {best_offset:.3f}秒が最大設定値({self.config.max_sync_offset}秒)を超えています。")
            logger.warning(f"実際のオフセットが大きい可能性があります。設定値を増やすか、手動で確認してください。")
            # それでも最大値を超えている場合は、より大きな最大値を一時的に許可
            if abs(best_offset) > self.config.max_sync_offset * 2:
                logger.warning(f"オフセットが非常に大きい({best_offset:.3f}秒)ため、0として扱います。")
                return 0.0
        
        return best_offset
    
    def synchronize_audio_files(self, audio_files: List[str]) -> List[Tuple[str, float, np.ndarray, int]]:
        """
        複数の音声ファイルを同期補正
        
        Args:
            audio_files: 音声ファイルパスのリスト
            
        Returns:
            [(ファイルパス, オフセット, 音声データ, サンプリングレート), ...]のリスト
        """
        logger.info(f"同期補正を開始: {len(audio_files)}ファイル")
        
        # 全ファイルを読み込み
        loaded_audios = []
        for file_path in audio_files:
            logger.info(f"読み込み中: {file_path}")
            try:
                audio, sr = librosa.load(file_path, sr=self.config.target_sr, mono=True)
                loaded_audios.append((file_path, audio, sr))
            except Exception as e:
                logger.error(f"音声ファイル読み込みエラー {file_path}: {e}")
                continue
        
        if len(loaded_audios) < 2:
            logger.warning("同期補正には最低2ファイル必要です。オフセット0として処理します。")
            return [(path, 0.0, audio, sr) for path, audio, sr in loaded_audios]
        
        # 最初のファイルを基準とする
        ref_path, ref_audio, ref_sr = loaded_audios[0]
        synced_results = [(ref_path, 0.0, ref_audio, ref_sr)]
        self.metrics['sync_offsets'][ref_path] = 0.0
        
        # 他のファイルのオフセットを計算
        for target_path, target_audio, target_sr in loaded_audios[1:]:
            offset = self.find_sync_offset(ref_audio, target_audio, ref_sr)
            self.metrics['sync_offsets'][target_path] = offset
            logger.info(f"オフセット計算完了: {target_path} = {offset:.3f}秒")
            
            # オフセットを適用（正の値は遅延、負の値は早送り）
            if offset > 0:
                # 前にゼロパディング
                padding = int(offset * target_sr)
                synced_audio = np.concatenate([np.zeros(padding), target_audio])
            elif offset < 0:
                # 先頭を削除
                cut_samples = int(abs(offset) * target_sr)
                synced_audio = target_audio[cut_samples:]
            else:
                synced_audio = target_audio
            
            synced_results.append((target_path, offset, synced_audio, target_sr))
        
        return synced_results
    
    def save_synchronized_files(self, synced_results: List[Tuple[str, float, np.ndarray, int]], 
                               output_dir: Path):
        """同期済み音声ファイルを保存（長さを最長に合わせてパディング）"""
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 最長の長さを取得
        max_length = max(len(audio) for _, _, audio, _ in synced_results)
        sr = synced_results[0][3]  # サンプリングレート（全ファイル同じと仮定）
        
        for idx, (file_path, offset, audio, sr) in enumerate(synced_results, 1):
            filename = f"recorder_{idx:02d}.wav"
            output_path = output_dir / filename
            
            # 長さが異なる場合は末尾にゼロパディング
            if len(audio) < max_length:
                padding = max_length - len(audio)
                audio = np.concatenate([audio, np.zeros(padding)])
            
            sf.write(str(output_path), audio, sr)
            logger.info(f"同期済みファイル保存: {output_path} (長さ: {len(audio)/sr:.2f}秒)")
    
    def separate_sources(self, audio_files: List[str], output_dir: Path):
        """
        SpeechBrainを使用して音源分離を実施
        
        Args:
            audio_files: 同期済み音声ファイルのパスリスト
            output_dir: 出力ディレクトリ
        """
        logger.info("音源分離を開始")
        start_time = time.time()
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # SpeechBrainの分離モデルをロード
        try:
            # 事前にクリーンアップ（壊れたシンボリックリンクを削除）
            import shutil
            broken_dirs = [
                Path("pretrained_models/sepformer-wham"),
                Path("speechbrain/sepformer-wham")
            ]
            for broken_dir in broken_dirs:
                if broken_dir.exists():
                    # シンボリックリンクのみが存在する場合は削除
                    try:
                        files = list(broken_dir.iterdir())
                        all_links = all(f.is_symlink() for f in files)
                        broken_links = any(not f.exists() for f in files if f.is_symlink())
                        if all_links and broken_links:
                            logger.info(f"壊れたシンボリックリンクを削除中: {broken_dir}")
                            shutil.rmtree(broken_dir, ignore_errors=True)
                    except:
                        pass
            
            # HuggingFace Hubから直接ダウンロード
            device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(f"SpeechBrainモデルをダウンロード中... (デバイス: {device})")
            logger.info("※ 初回ダウンロードは数GBのデータが必要です。時間がかかる場合があります。")
            
            model = separator.from_hparams(
                source="speechbrain/sepformer-wham",
                savedir="pretrained_models/sepformer-wham",
                run_opts={"device": device}
            )
            logger.info("✓ SpeechBrainモデルのロードに成功しました。")
        except Exception as e:
            logger.error(f"音源分離モデルのロードエラー: {e}")
            logger.error("音源分離モデルのダウンロードまたはロードに失敗しました。")
            logger.error("\n対処方法:")
            logger.error("1. インターネット接続を確認してください")
            logger.error("2. 事前にモデルをダウンロードするには、以下のコマンドを実行してください:")
            logger.error("   python download_models.py")
            logger.info("\n音源分離をスキップして、同期済みファイルに対して文字起こしを実行します。")
            return []
        
        separated_files = []
        
        for audio_file in audio_files:
            logger.info(f"分離中: {audio_file}")
            try:
                # 音源分離実行（必ず文字列型に変換）
                # torchaudioは文字列型のパスを要求するため、確実に文字列に変換
                audio_file_path = str(audio_file)
                # さらに絶対パスに正規化して確実に文字列にする
                audio_file_path = str(Path(audio_file_path).resolve())
                est_sources = model.separate_file(path=audio_file_path)
                
                # 各分離音源を保存
                for source_idx, source in enumerate(est_sources):
                    filename = f"speaker_{Path(audio_file).stem}_{source_idx:02d}.wav"
                    output_path = output_dir / filename
                    
                    # torch.Tensorをnumpyに変換して保存
                    if isinstance(source, torch.Tensor):
                        source_np = source.squeeze().cpu().numpy()
                    else:
                        source_np = source
                    
                    sf.write(str(output_path), source_np, self.config.target_sr)
                    separated_files.append(str(output_path))
                    logger.info(f"分離済みファイル保存: {output_path}")
                
            except Exception as e:
                logger.error(f"音源分離エラー {audio_file}: {e}")
                continue
        
        elapsed_time = time.time() - start_time
        self.metrics['processing_times']['separation'] = elapsed_time
        logger.info(f"音源分離完了: {elapsed_time:.2f}秒")
        
        return separated_files
    
    def transcribe_with_diarization(self, audio_file: str, file_index: int = 1, total_files: int = 1) -> Dict:
        """
        WhisperXを使用して文字起こしと話者分離を実施
        
        Args:
            audio_file: 音声ファイルパス
            file_index: 現在のファイル番号（進捗表示用）
            total_files: 総ファイル数（進捗表示用）
            
        Returns:
            文字起こし結果の辞書
        """
        file_name = Path(audio_file).name
        logger.info(f"[{file_index}/{total_files}] 文字起こしと話者分離を開始: {file_name}")
        start_time = time.time()
        
        # 音声ファイルの長さを取得（進捗表示用）
        try:
            # librosa 0.10.0以降では'path'を使用
            audio_info = librosa.get_duration(path=audio_file)
            logger.info(f"音声ファイルの長さ: {audio_info:.1f}秒 ({audio_info/60:.1f}分)")
        except Exception as e:
            logger.debug(f"音声ファイルの長さ取得に失敗: {e}")
            audio_info = None
        
        try:
            # WhisperXモデルをロード（キャッシュを使用してメモリ効率化）
            device = "cuda" if torch.cuda.is_available() else "cpu"
            compute_type = "float16" if device == "cuda" else "int8"
            
            # モデルを再利用（最初のファイルのみロード、以降は再利用）
            if self._whisper_model_cache is None or self._device != device:
                with tqdm(total=100, desc=f"[{file_index}/{total_files}] モデルロード", 
                         bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]') as pbar:
                    logger.info(f"WhisperXモデルをロード中（デバイス: {device}）...")
                    self._whisper_model_cache = whisperx.load_model(
                        self.config.whisper_model, 
                        device=device, 
                        compute_type=compute_type
                    )
                    self._device = device
                    pbar.update(10)
            else:
                logger.info(f"WhisperXモデルを再利用します（デバイス: {device}）...")
            
            model = self._whisper_model_cache
            
            # 文字起こし実行（ffmpegが無い場合はlibrosaで読み込む）
            try:
                with tqdm(total=100, desc=f"[{file_index}/{total_files}] 音声読み込み", 
                         bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]',
                         initial=10) as pbar:
                    audio = whisperx.load_audio(audio_file)
                    pbar.update(5)
            except FileNotFoundError as e:
                if "ffmpeg" in str(e):
                    logger.warning("ffmpegが見つかりません。librosaで音声ファイルを読み込みます。")
                    audio, sr_audio = librosa.load(audio_file, sr=16000, mono=True)
                else:
                    raise
            
            # 文字起こし実行（言語を指定）
            language = getattr(self.config, 'whisper_language', None)
            
            # バッチサイズを動的に調整（メモリ不足対策）
            batch_size = self.config.whisper_batch_size
            # 長い音声ファイルの場合はバッチサイズを小さくする
            if audio_info and audio_info > 600:  # 10分以上
                batch_size = max(4, batch_size // 2)
                logger.info(f"長い音声ファイルのため、バッチサイズを {batch_size} に調整しました")
            
            with tqdm(total=100, desc=f"[{file_index}/{total_files}] 文字起こし実行中", 
                     bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]',
                     initial=15) as pbar:
                try:
                    if language:
                        logger.info(f"言語を指定して文字起こしを実行: {language} (バッチサイズ: {batch_size})")
                        result = model.transcribe(audio, batch_size=batch_size, language=language)
                    else:
                        logger.info(f"言語を自動検出して文字起こしを実行... (バッチサイズ: {batch_size})")
                        result = model.transcribe(audio, batch_size=batch_size)
                    pbar.update(50)
                except RuntimeError as e:
                    if "out of memory" in str(e) or "memory" in str(e).lower():
                        logger.error("メモリ不足エラーが発生しました。バッチサイズを小さくして再試行します...")
                        # バッチサイズをさらに小さくして再試行
                        batch_size = max(1, batch_size // 4)
                        logger.info(f"バッチサイズを {batch_size} に減らして再試行します")
                        if language:
                            result = model.transcribe(audio, batch_size=batch_size, language=language)
                        else:
                            result = model.transcribe(audio, batch_size=batch_size)
                        pbar.update(50)
                    else:
                        raise
                
                # 文字起こし結果の情報を表示
                num_segments = len(result.get("segments", []))
                detected_lang = result.get("language", "unknown")
                logger.info(f"検出された言語: {detected_lang}, セグメント数: {num_segments}")
            
            # アライメント
            with tqdm(total=100, desc=f"[{file_index}/{total_files}] アライメント実行中", 
                     bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]',
                     initial=65) as pbar:
                logger.info("アライメント実行中...")
                align_model, align_metadata = whisperx.load_align_model(
                    language_code=result["language"], device=device
                )
                result = whisperx.align(result["segments"], align_model, align_metadata, audio_file, device=device)
                pbar.update(20)
            
            # 話者分離（オプション：失敗しても文字起こしは続行）
            try:
                with tqdm(total=100, desc=f"[{file_index}/{total_files}] 話者分離実行中", 
                         bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]',
                         initial=85) as pbar:
                    logger.info("話者分離実行中...")
                    diarize_model = whisperx.DiarizationPipeline(use_auth_token=None, device=device)
                    diarize_segments = diarize_model(audio_file, min_speakers=self.config.min_speakers, 
                                                    max_speakers=self.config.max_speakers)
                    pbar.update(10)
                    
                    # 話者情報を割り当て
                    result = whisperx.assign_word_speakers(diarize_segments, result)
                    pbar.update(5)
            except Exception as diarize_error:
                logger.warning(f"話者分離に失敗しました: {diarize_error}")
                logger.info("話者情報なしで文字起こし結果を保存します。")
                # 話者情報がない場合でも処理を続行
            
            elapsed_time = time.time() - start_time
            
            # 処理速度を計算
            if audio_info:
                speed_factor = audio_info / elapsed_time if elapsed_time > 0 else 0
                logger.info(f"処理速度: {speed_factor:.2f}x（実時間 {audio_info:.1f}秒を {elapsed_time:.1f}秒で処理）")
            
            self.metrics['processing_times']['transcription'] = elapsed_time
            
            # 話者数を記録
            speakers = set()
            for segment in result.get("segments", []):
                if "speaker" in segment:
                    speakers.add(segment["speaker"])
            self.metrics['speaker_count'] = len(speakers)
            
            logger.info(f"✓ [{file_index}/{total_files}] 文字起こし完了: {elapsed_time:.2f}秒、話者数: {len(speakers)}")
            
            return result
            
        except Exception as e:
            logger.error(f"✗ [{file_index}/{total_files}] 文字起こしエラー: {e}")
            import traceback
            traceback.print_exc()
            return {"segments": []}
    
    def process(self):
        """メイン処理フロー"""
        logger.info("=" * 60)
        logger.info("ワークショップ音声処理を開始")
        logger.info("=" * 60)
        
        overall_start = time.time()
        
        # 入力ディレクトリから音声ファイルを取得
        input_dir = Path(self.config.input_dir)
        audio_files = sorted(input_dir.glob("*.wav")) + sorted(input_dir.glob("*.mp3"))
        
        if not audio_files:
            logger.error(f"入力ディレクトリに音声ファイルが見つかりません: {input_dir}")
            return
        
        logger.info(f"入力ファイル数: {len(audio_files)}")
        
        # 出力ディレクトリの準備
        output_base = Path(self.config.output_dir)
        sync_dir = output_base / "sync"
        separated_dir = output_base / "separated"
        transcript_dir = output_base / "transcripts"
        
        # 1. 同期補正
        synced_results = self.synchronize_audio_files([str(f) for f in audio_files])
        self.save_synchronized_files(synced_results, sync_dir)
        
        # 同期済みファイルのパスを取得
        synced_file_paths = [str(sync_dir / f"recorder_{i:02d}.wav") 
                           for i in range(1, len(synced_results) + 1)]
        
        # 2. 音源分離（オプション）
        if self.config.enable_separation:
            separated_files = self.separate_sources(synced_file_paths, separated_dir)
            # 分離済みファイルに対して文字起こしを行う場合
            transcription_targets = separated_files if separated_files else synced_file_paths
        else:
            transcription_targets = synced_file_paths
        
        # 3. 文字起こしと話者分離
        all_results = []
        total_files = len(transcription_targets)
        
        logger.info("=" * 60)
        logger.info(f"文字起こし処理を開始: {total_files}ファイル")
        logger.info("=" * 60)
        
        for idx, audio_file in enumerate(transcription_targets, 1):
            if not Path(audio_file).exists():
                logger.warning(f"[{idx}/{total_files}] ファイルが存在しません: {audio_file}")
                continue
            
            # 進捗表示付きで文字起こし実行
            result = self.transcribe_with_diarization(audio_file, file_index=idx, total_files=total_files)
            if result.get("segments"):
                all_results.append({
                    "file": Path(audio_file).name,
                    "result": result
                })
        
        logger.info("=" * 60)
        logger.info(f"文字起こし処理完了: {len(all_results)}/{total_files}ファイル成功")
        logger.info("=" * 60)
        
        # 全結果を統合（必要に応じて）
        if all_results:
            combined_result = self.combine_results(all_results)
            
            # 4. 出力
            transcript_dir.mkdir(parents=True, exist_ok=True)
            save_json(combined_result, transcript_dir / "transcript.json")
            save_srt(combined_result, transcript_dir / "transcript.srt")
            save_csv(combined_result, transcript_dir / "transcript.csv")
            save_excel(combined_result, transcript_dir / "transcript.xlsx")
        
        # メトリクス保存
        self.metrics['processing_times']['total'] = time.time() - overall_start
        save_metrics(self.metrics, output_base / "metrics.json")
        
        logger.info("=" * 60)
        logger.info("処理完了")
        logger.info("=" * 60)
    
    def combine_results(self, all_results: List[Dict]) -> Dict:
        """
        複数の文字起こし結果を統合
        
        Args:
            all_results: 各ファイルの結果リスト
            
        Returns:
            統合された結果
        """
        combined_segments = []
        
        for file_result in all_results:
            file_name = file_result["file"]
            segments = file_result["result"].get("segments", [])
            
            for seg in segments:
                combined_segments.append({
                    "start": seg.get("start", 0),
                    "end": seg.get("end", 0),
                    "speaker": seg.get("speaker", "UNKNOWN"),
                    "text": seg.get("text", ""),
                    "file": file_name
                })
        
        # 時間順にソート
        combined_segments.sort(key=lambda x: x["start"])
        
        return {"segments": combined_segments}


def main():
    parser = argparse.ArgumentParser(description="ワークショップ音声処理")
    parser.add_argument("--config", type=str, default="config.py",
                       help="設定ファイルパス")
    parser.add_argument("--input-dir", type=str, default=None,
                       help="入力音声ファイルディレクトリ（設定ファイルより優先）")
    parser.add_argument("--output-dir", type=str, default=None,
                       help="出力ディレクトリ（設定ファイルより優先）")
    
    args = parser.parse_args()
    
    # 設定を読み込み
    config = Config()
    if args.input_dir:
        config.input_dir = args.input_dir
    if args.output_dir:
        config.output_dir = args.output_dir
    
    # 処理実行
    processor = AudioProcessor(config)
    processor.process()


if __name__ == "__main__":
    main()

