"""
出力ユーティリティ
JSON、SRT、CSV、Excel、メトリクスの出力を処理
"""

import json
import logging
from pathlib import Path
from typing import Dict, List
import pandas as pd

logger = logging.getLogger(__name__)


def save_json(data: Dict, output_path: Path):
    """JSON形式で保存"""
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info(f"JSONファイル保存: {output_path}")
    except Exception as e:
        logger.error(f"JSON保存エラー: {e}")


def format_timestamp(seconds: float) -> str:
    """
    秒数をSRT形式のタイムスタンプに変換
    
    Args:
        seconds: 秒数
        
    Returns:
        HH:MM:SS,mmm形式の文字列
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def save_srt(data: Dict, output_path: Path):
    """SRT形式で保存"""
    try:
        segments = data.get("segments", [])
        
        with open(output_path, 'w', encoding='utf-8') as f:
            for idx, seg in enumerate(segments, 1):
                start = format_timestamp(seg.get("start", 0))
                end = format_timestamp(seg.get("end", 0))
                speaker = seg.get("speaker", "UNKNOWN")
                text = seg.get("text", "")
                
                f.write(f"{idx}\n")
                f.write(f"{start} --> {end}\n")
                f.write(f"[{speaker}] {text}\n")
                f.write("\n")
        
        logger.info(f"SRTファイル保存: {output_path}")
    except Exception as e:
        logger.error(f"SRT保存エラー: {e}")


def save_csv(data: Dict, output_path: Path):
    """CSV形式で保存"""
    try:
        segments = data.get("segments", [])
        
        df_data = []
        for seg in segments:
            dominant_mic = seg.get("dominant_mic")
            mic_info = f"Mic {dominant_mic}" if dominant_mic is not None else "UNKNOWN"
            
            df_data.append({
                "開始時間(秒)": seg.get("start", 0),
                "終了時間(秒)": seg.get("end", 0),
                "話者": seg.get("speaker", "UNKNOWN"),
                "主要マイク": mic_info,
                "テキスト": seg.get("text", ""),
                "ファイル": seg.get("file", "")
            })
        
        df = pd.DataFrame(df_data)
        df.to_csv(output_path, index=False, encoding='utf-8-sig')
        logger.info(f"CSVファイル保存: {output_path}")
    except Exception as e:
        logger.error(f"CSV保存エラー: {e}")


def save_excel(data: Dict, output_path: Path):
    """Excel形式で保存"""
    try:
        segments = data.get("segments", [])
        
        df_data = []
        for seg in segments:
            dominant_mic = seg.get("dominant_mic")
            mic_info = f"Mic {dominant_mic}" if dominant_mic is not None else "UNKNOWN"
            
            df_data.append({
                "開始時間(秒)": seg.get("start", 0),
                "終了時間(秒)": seg.get("end", 0),
                "話者": seg.get("speaker", "UNKNOWN"),
                "主要マイク": mic_info,
                "テキスト": seg.get("text", ""),
                "ファイル": seg.get("file", "")
            })
        
        df = pd.DataFrame(df_data)
        df.to_excel(output_path, index=False, engine='openpyxl')
        logger.info(f"Excelファイル保存: {output_path}")
    except Exception as e:
        logger.error(f"Excel保存エラー: {e}")


def save_metrics(metrics: Dict, output_path: Path):
    """メトリクスをJSON形式で保存"""
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        logger.info(f"メトリクス保存: {output_path}")
    except Exception as e:
        logger.error(f"メトリクス保存エラー: {e}")

