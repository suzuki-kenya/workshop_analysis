# ワークショップ音声処理システム

ワークショップで各参加者が装着した複数のマイクロレコーダーから録音された音声ファイルを処理し、
同期補正、クロストーク抑制、話者活動分析、文字起こしを実施するPythonスクリプトです。

## 機能

- **同期補正**: 複数のマイクロレコーダー間の録音タイミングのずれを自動補正（複数ポイント検証）
- **クロストーク抑制**: 各時間区間で最も適切なマイクを自動選択して最適化音声を生成
- **話者活動分析**: 各マイクの活動度を分析し、どのマイクがどの時間帯で最も活発だったかを可視化
- **音源分離**: SpeechBrainを使用した高精度な音源分離（オプション）
- **文字起こし**: faster-whisperまたはwhisper.cppを使用した高速・高精度な文字起こし
- **話者分離**: WhisperX/Pyannote.audioを使用した話者分離（diarization、オプション）
- **多形式出力**: JSON、SRT、CSV、Excel形式での結果出力

## 必要な環境

- Python 3.8以上
- CUDA対応GPU（推奨、CPUでも動作しますが処理が遅くなります）

## インストール

### 1. 依存パッケージのインストール

```bash
pip install -r requirements.txt
```

### 2. faster-whisperのインストール（推奨）

高速でメモリ効率の良い文字起こしのため、faster-whisperをインストールすることを推奨します：

```bash
pip install faster-whisper
```

faster-whisperがインストールされている場合、自動的に使用されます。インストールされていない場合は、whisper.cppが使用されます。

### 3. ffmpegのインストール（推奨）

音声ファイルの処理にffmpegが必要です。インストールされていない場合、librosaで代替読み込みを行いますが、ffmpegがある方が確実です。

**macOS:**
```bash
brew install ffmpeg
```

**Linux:**
```bash
sudo apt-get install ffmpeg
# または
sudo yum install ffmpeg
```

**Windows:**
[ffmpeg公式サイト](https://ffmpeg.org/download.html)からダウンロードしてPATHに追加

### 4. PyAnnote Audioのインストール（話者分離に必要、オプション）

Pyannote.audioを使用した話者分離を実行する場合：

```bash
pip install pyannote.audio
```

### 5. Hugging Faceトークンの設定（話者分離モデル使用時、オプション）

WhisperXの話者分離機能を使用するには、Hugging Faceのトークンが必要な場合があります。

1. [Hugging Face](https://huggingface.co/)でアカウントを作成
2. アクセストークンを取得
3. 環境変数に設定:

```bash
export HF_TOKEN="your_token_here"
```

または、`config.py`で直接設定することもできます。

## 使用方法

### スクリプトの種類

このシステムには2つのメインスクリプトがあります：

1. **`main.py`**: 基本的な処理（同期補正、音源分離、文字起こし）
2. **`analyze_audio.py`**: 高度な分析（クロストーク抑制、話者活動分析、最適化音声生成）

### 基本的な使用方法

#### main.py（基本処理）

```bash
python main.py
```

デフォルトでは、`オリジナル音声データ`ディレクトリ内の音声ファイル（.wav, .mp3）を処理し、
結果を`output`ディレクトリに出力します。

#### analyze_audio.py（高度な分析）

```bash
python analyze_audio.py
```

以下の処理を実行します：
- 同期補正
- 話者活動分析（各マイクの活動度を分析）
- クロストーク抑制（最適化音声の生成）
- 文字起こし（faster-whisperを使用）

**Pyannote.audioを使用した話者分離も実行する場合：**

```bash
export HF_TOKEN="your_huggingface_token"
python analyze_audio.py --use-pyannote
```

### カスタム入力・出力ディレクトリを指定

```bash
# main.pyの場合
python main.py --input-dir "path/to/audio/files" --output-dir "path/to/output"

# analyze_audio.pyの場合
python analyze_audio.py --input-dir "path/to/audio/files" --output-dir "path/to/output"
```

### 設定ファイルのカスタマイズ

`config.py`を編集して、以下のパラメータを調整できます:

- `target_sr`: ターゲットサンプリングレート（デフォルト: 16000 Hz）
- `max_sync_offset`: 最大同期オフセット（デフォルト: 30.0秒）
- `enable_separation`: 音源分離の有効/無効
- `whisper_model`: Whisperモデルサイズ（tiny, base, small, medium, large, large-v2）
- `whisper_batch_size`: バッチサイズ（デフォルト: 16、メモリ不足の場合は8以下に推奨）
- `whisper_language`: 文字起こし言語（"ja"=日本語, "en"=英語, None=自動検出）
- `min_speakers` / `max_speakers`: 話者数の範囲
- `whisper_cpp_path`: whisper.cppの実行ファイルパス（オプション）
- `whisper_cpp_model_dir`: whisper.cppモデルディレクトリ（オプション）

## 出力ファイル

### main.pyの出力

処理完了後、以下のディレクトリ・ファイルが生成されます:

```
output/
├── sync/                    # 同期済み音声ファイル
│   ├── recorder_01.wav
│   ├── recorder_02.wav
│   └── ...
├── separated/               # 音源分離済みファイル（オプション）
│   ├── speaker_01_00.wav
│   └── ...
├── transcripts/            # 文字起こし結果
│   ├── transcript.json     # JSON形式
│   ├── transcript.srt      # SRT形式（字幕）
│   ├── transcript.csv      # CSV形式
│   └── transcript.xlsx     # Excel形式
├── metrics.json            # 処理メトリクス
└── processing.log          # 処理ログ
```

### analyze_audio.pyの出力

```
output/
└── analysis/
    ├── synchronized/        # 同期済み音声ファイル
    │   ├── synced_mic_01.wav
    │   ├── synced_mic_02.wav
    │   └── ...
    ├── activity_analysis.json  # 話者活動分析結果（JSON）
    ├── activity_analysis.csv   # 話者活動分析結果（CSV）
    ├── optimized_audio.wav      # クロストーク抑制済み最適化音声
    ├── transcription.json        # 文字起こし結果（JSON）
    ├── transcription.srt        # 文字起こし結果（SRT）
    ├── transcription.csv         # 文字起こし結果（CSV）
    ├── transcription.xlsx       # 文字起こし結果（Excel）
    └── pyannote_diarization.json # Pyannote.audioによる話者分離結果（オプション）
```

### JSON形式の出力例

#### main.pyの出力

```json
{
  "segments": [
    {
      "start": 5.12,
      "end": 8.30,
      "speaker": "SPEAKER_00",
      "text": "では自己紹介を...",
      "file": "recorder_01.wav"
    },
    {
      "start": 8.31,
      "end": 10.00,
      "speaker": "SPEAKER_01",
      "text": "はい、私は...",
      "file": "recorder_01.wav"
    }
  ]
}
```

#### analyze_audio.pyの出力

```json
{
  "language": "en",
  "segments": [
    {
      "start": 5.12,
      "end": 8.30,
      "text": "Let me introduce myself...",
      "speaker": "UNKNOWN",
      "dominant_mic": 1
    },
    {
      "start": 8.31,
      "end": 10.00,
      "text": "Yes, I am...",
      "speaker": "UNKNOWN",
      "dominant_mic": 2
    }
  ]
}
```

`dominant_mic`フィールドは、そのセグメントで最も活動的だったマイク番号を示します。

## 処理フロー

### main.pyの処理フロー

1. **入力ファイルの読み込み**: 指定ディレクトリから音声ファイル（.wav, .mp3）を検出
2. **同期補正**: クロスコリレーションを使用して録音タイミングのずれを補正
3. **音源分離**（オプション）: SpeechBrainを使用して各音源を分離
4. **文字起こし・話者分離**: WhisperXを使用して文字起こしと話者分離を同時実行
5. **結果出力**: JSON、SRT、CSV、Excel形式で結果を出力

### analyze_audio.pyの処理フロー

1. **入力ファイルの読み込み**: 指定ディレクトリから音声ファイル（.wav, .mp3）を検出
2. **同期補正**: 複数ポイント検証による高精度な同期補正
3. **話者活動分析**: 各マイクのエネルギーを分析し、時間区間ごとの主要マイクを特定
4. **最適化音声生成**: 各時間区間で最も適切なマイクを選択して結合した最適化音声を生成
5. **文字起こし**: faster-whisper（推奨）またはwhisper.cppを使用して文字起こしを実行
6. **話者分離**（オプション）: Pyannote.audioを使用した話者分離
7. **結果出力**: JSON、SRT、CSV、Excel形式で結果を出力（主要マイク情報を含む）

## トラブルシューティング

### メモリ不足エラー

- Whisperモデルサイズを小さくする（`config.py`で`whisper_model`を`medium`や`small`に変更）
- バッチサイズを小さくする（`config.py`で`whisper_batch_size`を8以下に減らす）
- faster-whisperを使用する（メモリ効率が良い）

### OpenMPエラー（macOS）

以下のエラーが発生する場合：

```
OMP: Error #15: Initializing libiomp5.dylib, but found libiomp5.dylib already initialized.
```

環境変数を設定して実行してください：

```bash
export KMP_DUPLICATE_LIB_OK=TRUE
python analyze_audio.py
```

### 音源分離モデルのダウンロード

**事前ダウンロード（推奨）:**

音源分離を使用する場合は、事前にモデルをダウンロードすることをお勧めします：

```bash
python download_models.py
```

このスクリプトは数GBのモデルファイルをダウンロードします。インターネット接続が必要で、初回は数分〜数十分かかる場合があります。

**自動ダウンロード:**

`main.py`を実行すると、モデルが自動的にダウンロードされますが、事前ダウンロードの方が確実です。

**トラブルシューティング:**

- ダウンロードに失敗する場合: インターネット接続を確認し、しばらく時間をおいて再実行してください
- ディスク容量不足: モデルには数GBの空き容量が必要です
- シンボリックリンクエラー: `python download_models.py`を実行してクリーンアップと再ダウンロードを行ってください

### 話者分離が動作しない

- Hugging Faceトークンが正しく設定されているか確認
- PyAnnote Audioが正しくインストールされているか確認

### whisper.cppの使用（オプション）

whisper.cppを使用する場合：

1. whisper.cppをビルド：
   ```bash
   git clone https://github.com/ggml-org/whisper.cpp.git
   cd whisper.cpp
   make
   ```

2. モデルをダウンロード：
   ```bash
   ./models/download-ggml-model.sh large-v2
   ```

3. `config.py`でパスを設定（オプション）：
   ```python
   whisper_cpp_path = "/path/to/whisper.cpp/main"
   whisper_cpp_model_dir = "/path/to/whisper.cpp/models"
   ```

**注意**: faster-whisperがインストールされている場合、自動的にfaster-whisperが使用されます。

## ライセンス

このスクリプトはMITライセンスの下で公開されています。

## 注意事項

- 処理時間は音声ファイルの長さと数、使用するモデルのサイズによって大きく異なります
- GPUを使用すると処理速度が大幅に向上します
- 初回実行時はモデルのダウンロードに時間がかかります
- faster-whisperはCPUでも高速に動作し、メモリ効率も良いため推奨です
- `analyze_audio.py`は`main.py`よりも高度な分析機能を提供しますが、処理時間が長くなる場合があります

## ファイル構成

- `main.py`: 基本的な音声処理スクリプト
- `analyze_audio.py`: 高度な音声分析スクリプト（クロストーク抑制、話者活動分析）
- `audio_analyzer.py`: 音声分析モジュール（他のスクリプトからも使用可能）
- `config.py`: 設定ファイル
- `output_utils.py`: 出力ユーティリティ（JSON、SRT、CSV、Excel出力）
- `download_models.py`: SpeechBrainモデルダウンロードスクリプト

