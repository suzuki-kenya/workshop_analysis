"""
設定ファイル
ワークショップ音声処理の各種パラメータを定義
"""

import os
from pathlib import Path


class Config:
    """処理設定クラス"""
    
    # 入力・出力ディレクトリ
    input_dir = "オリジナル音声データ"
    output_dir = "output"
    
    # 音声処理パラメータ
    target_sr = 16000  # ターゲットサンプリングレート（Hz）
    max_sync_offset = 30.0  # 最大同期オフセット（秒）- 大きな値を設定可能
    
    # 音源分離設定
    enable_separation = False  # 音源分離を有効にするか
    separation_model_path = "speechbrain/sepformer-wham"  # SpeechBrainモデルパス
    # またはローカルのモデルパス: "pretrained_models/sepformer-wham"
    
    # Whisper設定（Python版Whisperライブラリを使用）
    whisper_model = "base.en"  # Whisperモデルサイズ: tiny, tiny.en, base, base.en, small, small.en, medium, medium.en, large, large-v2, large-v3
    whisper_batch_size = 16  # バッチサイズ（whisper.cppでは使用されません）
    whisper_language = "en"  # 文字起こし言語: "ja"=日本語, "en"=英語, None=自動検出
    
    # whisper.cpp設定
    whisper_cpp_path = None  # whisper.cppの実行ファイルパス（Noneの場合は自動検索）
    # 例: "/Users/username/whisper.cpp/main" または "/Users/username/whisper.cpp/build/bin/main"
    whisper_cpp_model_dir = None  # whisper.cppモデルディレクトリ（Noneの場合は自動検索）
    # 例: "/Users/username/whisper.cpp/models"
    
    # 話者分離設定
    min_speakers = 1  # 最小話者数
    max_speakers = 10  # 最大話者数
    
    def __init__(self):
        """設定の初期化"""
        # パスを絶対パスに変換
        self.input_dir = str(Path(self.input_dir).resolve())
        self.output_dir = str(Path(self.output_dir).resolve())

