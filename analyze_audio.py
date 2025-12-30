#!/usr/bin/env python3
"""
高度な音声分析スクリプト
Geminiの提案に基づいたクロストーク抑制と話者分離を実施
"""

import sys
import argparse
import logging
import json
import time
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import numpy as np
import librosa
import soundfile as sf
import torch
import subprocess
import tempfile
from tqdm import tqdm

from config import Config
from audio_analyzer import AudioAnalyzer, analyze_with_pyannote
from output_utils import save_json, save_csv, save_excel, save_srt

# ログ設定
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('audio_analysis.log', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


class AdvancedAudioProcessor:
    """高度な音声処理クラス"""
    
    def __init__(self, config: Config):
        self.config = config
        self.analyzer = AudioAnalyzer(sample_rate=config.target_sr)
        # WhisperXモデルのキャッシュ
        self._whisper_model_cache = None
        self._device = None
    
    def synchronize_audio_files(self, audio_files: List[str]) -> List[Tuple[str, float, np.ndarray, int]]:
        """
        音声ファイルを同期補正（既存のmain.pyのロジックを使用）
        
        Returns:
            [(ファイルパス, オフセット, 音声データ, サンプリングレート), ...]のリスト
        """
        logger.info(f"同期補正を開始: {len(audio_files)}ファイル")
        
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
        sync_offsets = [0.0]
        
        # 他のファイルのオフセットを計算
        for target_path, target_audio, target_sr in loaded_audios[1:]:
            offset = self.analyzer.find_offset_advanced(ref_audio, target_audio, ref_sr)
            sync_offsets.append(offset)
            logger.info(f"オフセット計算完了: {target_path} = {offset:.3f}秒")
            
            # オフセットを適用
            if offset > 0:
                padding = int(offset * target_sr)
                synced_audio = np.concatenate([np.zeros(padding), target_audio])
            elif offset < 0:
                cut_samples = int(abs(offset) * target_sr)
                synced_audio = target_audio[cut_samples:]
            else:
                synced_audio = target_audio
            
            synced_results.append((target_path, offset, synced_audio, target_sr))
        
        return synced_results, sync_offsets
    
    def analyze_speaker_activity(self, audio_files: List[str], sync_offsets: List[float]) -> Dict:
        """
        話者活動を分析
        
        Args:
            audio_files: 音声ファイルパスのリスト
            sync_offsets: 同期オフセットのリスト
            
        Returns:
            分析結果
        """
        logger.info("話者活動分析を開始...")
        start_time = time.time()
        
        activity_map = self.analyzer.analyze_speaker_activity(
            audio_files, 
            sync_offsets,
            segment_duration=1.0  # 1秒ごとに分析
        )
        
        elapsed_time = time.time() - start_time
        logger.info(f"話者活動分析完了: {elapsed_time:.2f}秒")
        
        # 統計情報を追加
        total_segments = len(activity_map['segments'])
        mic_activity = activity_map['mic_activity']
        
        logger.info("=" * 60)
        logger.info("話者活動分析結果:")
        logger.info(f"総セグメント数: {total_segments}")
        for mic_idx, count in mic_activity.items():
            percentage = (count / total_segments * 100) if total_segments > 0 else 0
            logger.info(f"マイク {mic_idx + 1}: {count}セグメント ({percentage:.1f}%)")
        logger.info("=" * 60)
        
        return activity_map
    
    def create_optimized_audio(self, audio_files: List[str], 
                               sync_offsets: List[float],
                               activity_map: Dict,
                               output_path: Path):
        """
        最適化された音声を生成して保存
        
        Args:
            audio_files: 音声ファイルパスのリスト
            sync_offsets: 同期オフセットのリスト
            activity_map: 話者活動分析結果
            output_path: 出力ファイルパス
        """
        logger.info("最適化された音声を生成中...")
        start_time = time.time()
        
        optimized_audio = self.analyzer.create_optimized_audio(
            audio_files,
            sync_offsets,
            activity_map
        )
        
        # 保存
        sf.write(str(output_path), optimized_audio, self.config.target_sr)
        
        elapsed_time = time.time() - start_time
        logger.info(f"最適化音声保存完了: {output_path} ({elapsed_time:.2f}秒)")
    
    def transcribe_audio(self, audio_file: str, activity_map: Dict) -> Optional[Dict]:
        """
        whisper.cppを使用して文字起こしを実行
        話者活動分析の結果と組み合わせて、どのマイクから発話があったかを記録
        
        Args:
            audio_file: 音声ファイルパス
            activity_map: 話者活動分析結果
            
        Returns:
            文字起こし結果の辞書
        """
        logger.info(f"文字起こしを開始: {audio_file}")
        start_time = time.time()
        
        # 音声ファイルの長さを取得
        try:
            audio_info = librosa.get_duration(path=audio_file)
            logger.info(f"音声ファイルの長さ: {audio_info:.1f}秒 ({audio_info/60:.1f}分)")
        except Exception as e:
            logger.debug(f"音声ファイルの長さ取得に失敗: {e}")
            audio_info = None
        
        try:
            # whisper.cppのパスを確認
            whisper_cpp_path = self._find_whisper_cpp()
            if not whisper_cpp_path:
                logger.error("whisper.cppが見つかりません。")
                logger.error("インストール方法:")
                logger.error("1. git clone https://github.com/ggml-org/whisper.cpp.git")
                logger.error("2. cd whisper.cpp && make")
                logger.error("3. config.pyでwhisper_cpp_pathを設定してください")
                return None
            
            # 音声ファイルを16kHz、モノラル、16ビットPCMに変換（whisper.cpp用）
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
                converted_audio = tmp_file.name
            
            try:
                logger.info("音声ファイルをwhisper.cpp用に変換中...")
                subprocess.run([
                    'ffmpeg', '-i', audio_file,
                    '-ar', '16000',  # サンプリングレート16kHz
                    '-ac', '1',      # モノラル
                    '-c:a', 'pcm_s16le',  # 16ビットPCM
                    '-y',  # 上書き
                    converted_audio
                ], check=True, capture_output=True)
                
                # whisper.cppで文字起こし実行
                language = getattr(self.config, 'whisper_language', None)
                model_name = self.config.whisper_model
                
                # whisper.cppのモデル名に変換（large-v2 -> large-v2）
                # モデルファイルのパスを取得
                model_path = self._get_whisper_cpp_model_path(model_name)
                if not model_path:
                    logger.error(f"whisper.cppモデルファイルが見つかりません: {model_name}")
                    logger.error("モデルをダウンロードしてください: ./models/download-ggml-model.sh {model_name}")
                    return None
                
                logger.info(f"whisper.cppで文字起こし実行中（モデル: {model_name}）...")
                
                # whisper.cppのコマンドを構築
                # JSON出力ファイルのパスを指定
                json_output_path = converted_audio + '.json'
                
                cmd = [
                    whisper_cpp_path,
                    '-f', converted_audio,
                    '-m', model_path,
                    '-oj',  # JSON形式で出力
                    '-of', json_output_path.replace('.json', ''),  # 出力ファイル名（拡張子なし）
                ]
                
                if language:
                    # 言語コードを設定（en -> en, ja -> ja）
                    lang_code = language if language in ['en', 'ja', 'zh', 'ko', 'de', 'es', 'ru', 'pt', 'tr', 'pl', 'ca', 'fa', 'uk', 'cs', 'hr', 'sk', 'sl', 'sr', 'ta', 'bg', 'mk', 'el', 'be', 'bs', 'sq', 'is', 'ga', 'cy', 'yi', 'he', 'ar', 'tt', 'te', 'ml', 'bn', 'kn', 'mr', 'hi', 'ur', 'ne', 'as', 'my', 'ka', 'az', 'af', 'eu', 'br', 'hy', 'ba', 'gl', 'gu', 'pa', 'am', 'ug', 'uz', 'mn', 'sw', 'co', 'mt', 'gd', 'lb', 'oc', 'ps', 'km', 'lo', 'bo', 'dz', 'jv', 'su', 'yo', 'mg', 'ny', 'sn', 'zu', 'xh', 'st', 'tn', 've', 'ts', 'ss', 'nr', 'nso', 'zu', 'xh', 'st', 'tn', 've', 'ts', 'ss', 'nr', 'nso'] else 'auto'
                    cmd.extend(['-l', lang_code])
                
                # 文字起こし実行
                logger.info(f"whisper.cppコマンド実行: {' '.join(cmd)}")
                with tqdm(total=100, desc="文字起こし実行中", 
                         bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]') as pbar:
                    result = subprocess.run(
                        cmd,
                        capture_output=True,
                        text=True,
                        check=True
                    )
                    pbar.update(100)
                
                # JSON出力をパース
                if not Path(json_output_path).exists():
                    logger.error(f"whisper.cppの出力ファイルが見つかりません: {json_output_path}")
                    logger.error(f"標準出力: {result.stdout}")
                    logger.error(f"標準エラー: {result.stderr}")
                    return None
                
                with open(json_output_path, 'r', encoding='utf-8') as f:
                    whisper_result = json.load(f)
                
                # whisper.cppの出力形式をWhisperX形式に変換
                # whisper.cppのJSON形式は複数の可能性があるため、柔軟に対応
                segments = []
                
                # 形式1: transcription配列がある場合
                if 'transcription' in whisper_result:
                    for item in whisper_result['transcription']:
                        timestamps = item.get('timestamps', {})
                        segments.append({
                            'start': float(timestamps.get('from', timestamps.get('start', 0))),
                            'end': float(timestamps.get('to', timestamps.get('end', 0))),
                            'text': item.get('text', '').strip()
                        })
                # 形式2: segments配列がある場合
                elif 'segments' in whisper_result:
                    for item in whisper_result['segments']:
                        segments.append({
                            'start': float(item.get('start', 0)),
                            'end': float(item.get('end', 0)),
                            'text': item.get('text', '').strip()
                        })
                # 形式3: 直接配列の場合
                elif isinstance(whisper_result, list):
                    for item in whisper_result:
                        segments.append({
                            'start': float(item.get('start', item.get('from', 0))),
                            'end': float(item.get('end', item.get('to', 0))),
                            'text': item.get('text', '').strip()
                        })
                else:
                    logger.warning(f"未知のwhisper.cpp出力形式: {type(whisper_result)}")
                    logger.warning(f"出力内容: {json.dumps(whisper_result, indent=2, ensure_ascii=False)[:500]}")
                
                # 話者活動分析の結果と組み合わせて、各セグメントの主要マイクを追加
                segments_with_mic = []
                for segment in segments:
                    seg_start = segment.get('start', 0)
                    seg_end = segment.get('end', 0)
                    
                    # 該当する時間区間の主要マイクを検索
                    dominant_mic = None
                    for activity_seg in activity_map.get('segments', []):
                        if activity_seg['start'] <= seg_start < activity_seg['end']:
                            dominant_mic = activity_seg['dominant_mic'] + 1  # 1ベースのインデックス
                            break
                    
                    segment_with_mic = {
                        'start': seg_start,
                        'end': seg_end,
                        'text': segment.get('text', ''),
                        'speaker': 'UNKNOWN',  # whisper.cppは話者分離機能なし
                        'dominant_mic': dominant_mic
                    }
                    segments_with_mic.append(segment_with_mic)
                
                result_with_mic = {
                    'language': language or 'auto',
                    'segments': segments_with_mic
                }
                
                elapsed_time = time.time() - start_time
                num_segments = len(segments_with_mic)
                logger.info(f"✓ 文字起こし完了: {elapsed_time:.2f}秒、セグメント数: {num_segments}")
                
                return result_with_mic
                
            finally:
                # 一時ファイルを削除
                try:
                    Path(converted_audio).unlink(missing_ok=True)
                    Path(converted_audio + '.json').unlink(missing_ok=True)
                except:
                    pass
            
        except subprocess.CalledProcessError as e:
            logger.error(f"✗ whisper.cpp実行エラー: {e}")
            logger.error(f"標準エラー出力: {e.stderr}")
            return None
        except Exception as e:
            logger.error(f"✗ 文字起こしエラー: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def _find_whisper_cpp(self) -> Optional[str]:
        """whisper.cppの実行ファイルを検索"""
        # config.pyで指定されている場合はそれを使用
        if hasattr(self.config, 'whisper_cpp_path') and self.config.whisper_cpp_path:
            if Path(self.config.whisper_cpp_path).exists():
                return str(self.config.whisper_cpp_path)
        
        # 一般的な場所を検索
        possible_paths = [
            Path.home() / 'whisper.cpp' / 'main',
            Path.home() / 'whisper.cpp' / 'build' / 'bin' / 'main',
            Path('/usr/local/bin/whisper'),
            Path('/opt/homebrew/bin/whisper'),
        ]
        
        for path in possible_paths:
            if path.exists() and path.is_file():
                return str(path)
        
        # whichコマンドで検索
        try:
            result = subprocess.run(['which', 'whisper'], capture_output=True, text=True)
            if result.returncode == 0:
                return result.stdout.strip()
        except:
            pass
        
        return None
    
    def _get_whisper_cpp_model_path(self, model_name: str) -> Optional[str]:
        """whisper.cppのモデルファイルパスを取得"""
        # config.pyで指定されている場合はそれを使用
        if hasattr(self.config, 'whisper_cpp_model_dir') and self.config.whisper_cpp_model_dir:
            model_dir = Path(self.config.whisper_cpp_model_dir)
            model_file = model_dir / f'ggml-{model_name}.bin'
            if model_file.exists():
                return str(model_file)
        
        # 一般的な場所を検索
        possible_dirs = [
            Path.home() / 'whisper.cpp' / 'models',
            Path('/usr/local/share/whisper/models'),
        ]
        
        for model_dir in possible_dirs:
            model_file = model_dir / f'ggml-{model_name}.bin'
            if model_file.exists():
                return str(model_file)
        
        return None
    
    def process_with_pyannote(self, audio_file: str, output_dir: Path) -> Dict:
        """
        Pyannote.audioを使用した話者分離
        
        Args:
            audio_file: 音声ファイルパス
            output_dir: 出力ディレクトリ
            
        Returns:
            話者分離結果
        """
        logger.info(f"Pyannote.audioで話者分離を実行: {audio_file}")
        
        import os
        hf_token = os.getenv("HF_TOKEN")
        
        if hf_token is None:
            logger.warning("HF_TOKEN環境変数が設定されていません。")
            logger.info("Pyannote.audioを使用するには、Hugging Faceトークンが必要です。")
            return {}
        
        result = analyze_with_pyannote(audio_file, hf_token)
        
        if result:
            # 結果を保存
            output_path = output_dir / "pyannote_diarization.json"
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            logger.info(f"話者分離結果を保存: {output_path}")
        
        return result
    
    def process(self, use_pyannote: bool = False):
        """メイン処理フロー"""
        logger.info("=" * 60)
        logger.info("高度な音声分析を開始")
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
        analysis_dir = output_base / "analysis"
        analysis_dir.mkdir(parents=True, exist_ok=True)
        
        # 1. 同期補正
        synced_results, sync_offsets = self.synchronize_audio_files([str(f) for f in audio_files])
        
        # 同期済みファイルを保存
        sync_dir = analysis_dir / "synchronized"
        sync_dir.mkdir(parents=True, exist_ok=True)
        
        for idx, (file_path, offset, audio, sr) in enumerate(synced_results, 1):
            output_path = sync_dir / f"synced_mic_{idx:02d}.wav"
            sf.write(str(output_path), audio, sr)
            logger.info(f"同期済みファイル保存: {output_path}")
        
        # 2. 話者活動分析
        audio_file_paths = [str(sync_dir / f"synced_mic_{i:02d}.wav") 
                           for i in range(1, len(synced_results) + 1)]
        
        activity_map = self.analyze_speaker_activity(audio_file_paths, sync_offsets)
        
        # 分析結果を保存
        activity_output = analysis_dir / "activity_analysis.json"
        with open(activity_output, 'w', encoding='utf-8') as f:
            json.dump(activity_map, f, ensure_ascii=False, indent=2)
        logger.info(f"話者活動分析結果を保存: {activity_output}")
        
        # CSV形式でも保存
        activity_csv = analysis_dir / "activity_analysis.csv"
        segments_data = []
        for seg in activity_map['segments']:
            segments_data.append({
                '開始時間(秒)': seg['start'],
                '終了時間(秒)': seg['end'],
                '主要マイク': seg['dominant_mic'] + 1,  # 1ベースのインデックス
                'エネルギー': seg['energy']
            })
        
        import pandas as pd
        df = pd.DataFrame(segments_data)
        df.to_csv(activity_csv, index=False, encoding='utf-8-sig')
        logger.info(f"話者活動分析結果（CSV）を保存: {activity_csv}")
        
        # 3. 最適化された音声を生成
        optimized_output = analysis_dir / "optimized_audio.wav"
        self.create_optimized_audio(audio_file_paths, sync_offsets, activity_map, optimized_output)
        
        # 4. 文字起こし実行
        logger.info("=" * 60)
        logger.info("文字起こし処理を開始")
        logger.info("=" * 60)
        
        transcription_result = self.transcribe_audio(str(optimized_output), activity_map)
        
        if transcription_result:
            # 文字起こし結果を保存
            transcript_output = analysis_dir / "transcription.json"
            with open(transcript_output, 'w', encoding='utf-8') as f:
                json.dump(transcription_result, f, ensure_ascii=False, indent=2)
            logger.info(f"文字起こし結果を保存: {transcript_output}")
            
            # SRT形式でも保存
            srt_output = analysis_dir / "transcription.srt"
            save_srt(transcription_result, srt_output)
            
            # CSV形式でも保存
            csv_output = analysis_dir / "transcription.csv"
            save_csv(transcription_result, csv_output)
            
            # Excel形式でも保存
            excel_output = analysis_dir / "transcription.xlsx"
            save_excel(transcription_result, excel_output)
        
        # 5. Pyannote.audioを使用した話者分離（オプション）
        if use_pyannote:
            pyannote_result = self.process_with_pyannote(str(optimized_output), analysis_dir)
            if pyannote_result:
                logger.info("Pyannote.audioによる話者分離が完了しました。")
        
        # 処理時間を記録
        elapsed_time = time.time() - overall_start
        logger.info("=" * 60)
        logger.info(f"分析完了: {elapsed_time:.2f}秒")
        logger.info("=" * 60)
        
        # サマリーを表示
        logger.info("\n分析結果サマリー:")
        logger.info(f"- 同期済みファイル: {len(synced_results)}個")
        logger.info(f"- 分析セグメント数: {len(activity_map['segments'])}個")
        logger.info(f"- 最適化音声: {optimized_output}")
        if transcription_result:
            num_segments = len(transcription_result.get('segments', []))
            logger.info(f"- 文字起こしセグメント数: {num_segments}個")
        logger.info(f"- 出力ディレクトリ: {analysis_dir}")


def main():
    parser = argparse.ArgumentParser(description="高度な音声分析スクリプト")
    parser.add_argument("--input-dir", type=str, default=None,
                       help="入力音声ファイルディレクトリ")
    parser.add_argument("--output-dir", type=str, default=None,
                       help="出力ディレクトリ")
    parser.add_argument("--use-pyannote", action="store_true",
                       help="Pyannote.audioを使用した話者分離を実行")
    
    args = parser.parse_args()
    
    # 設定を読み込み
    config = Config()
    if args.input_dir:
        config.input_dir = args.input_dir
    if args.output_dir:
        config.output_dir = args.output_dir
    
    # 処理実行
    processor = AdvancedAudioProcessor(config)
    processor.process(use_pyannote=args.use_pyannote)


if __name__ == "__main__":
    main()

