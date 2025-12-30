#!/usr/bin/env python3
"""
SpeechBrainモデルダウンロードスクリプト
音源分離に必要なモデルを事前にダウンロードします。
"""

import sys
import logging
from pathlib import Path
import shutil
import torch
from speechbrain.inference.separation import SepformerSeparation as separator

# ログ設定
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)


def download_separation_model():
    """SpeechBrainの音源分離モデルをダウンロード"""
    logger.info("=" * 60)
    logger.info("SpeechBrain音源分離モデルのダウンロードを開始")
    logger.info("=" * 60)
    
    # 壊れたディレクトリをクリーンアップ
    cleanup_dirs = [
        Path("pretrained_models/sepformer-wham"),
        Path("speechbrain/sepformer-wham")
    ]
    
    for dir_path in cleanup_dirs:
        if dir_path.exists():
            logger.info(f"既存のディレクトリを削除中: {dir_path}")
            try:
                shutil.rmtree(dir_path, ignore_errors=True)
            except Exception as e:
                logger.warning(f"ディレクトリ削除エラー: {e}")
    
    try:
        logger.info("モデルをダウンロード中...")
        logger.info("※ 初回ダウンロードは数GBのデータをダウンロードするため、時間がかかります")
        logger.info("※ インターネット接続が必要です")
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"使用デバイス: {device}")
        
        # モデルをダウンロード
        model = separator.from_hparams(
            source="speechbrain/sepformer-wham",
            savedir="pretrained_models/sepformer-wham",
            run_opts={"device": device}
        )
        
        logger.info("=" * 60)
        logger.info("✓ モデルのダウンロードが完了しました！")
        logger.info("=" * 60)
        
        # ダウンロードされたファイルを確認
        model_dir = Path("pretrained_models/sepformer-wham")
        if model_dir.exists():
            files = list(model_dir.glob("*.ckpt"))
            logger.info(f"ダウンロードされたモデルファイル数: {len(files)}")
            for f in files:
                size_mb = f.stat().st_size / (1024 * 1024)
                logger.info(f"  - {f.name}: {size_mb:.1f} MB")
        
        return True
        
    except Exception as e:
        logger.error("=" * 60)
        logger.error("✗ モデルのダウンロードに失敗しました")
        logger.error("=" * 60)
        logger.error(f"エラー詳細: {e}")
        logger.error("\n考えられる原因:")
        logger.error("1. インターネット接続の問題")
        logger.error("2. HuggingFace Hubへのアクセス権限の問題")
        logger.error("3. ディスク容量の不足（数GB必要です）")
        logger.error("4. 一時的なサーバーエラー")
        logger.error("\n対処方法:")
        logger.error("- インターネット接続を確認してください")
        logger.error("- しばらく時間をおいて再度実行してください")
        logger.error("- ディスク容量を確認してください")
        return False


if __name__ == "__main__":
    success = download_separation_model()
    sys.exit(0 if success else 1)

