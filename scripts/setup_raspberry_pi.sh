#!/bin/bash
set -e

echo "=========================================="
echo "PEFT LoRA ファインチューニング環境セットアップ"
echo "対象環境: Ubuntu (CPU + GPU対応)"
echo "メモリ: 8GB以上 推奨"
echo "=========================================="

# 1. 環境のリセット
echo "[1/5] クリーンアップ中..."
pip uninstall -y torch torchvision torchaudio xformers trl peft accelerate bitsandbytes 2>/dev/null || true
echo "✓ 完了"
echo ""

# 2. PyTorch のインストール
echo "[2/5] PyTorch インストール中..."
# CPU版の推奨インストール
# GPU (CUDA) を使用する場合は以下を変更してください:
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
echo "✓ PyTorch インストール完了"
echo ""

# 3. Transformers と依存ライブラリのインストール
echo "[3/5] 依存ライブラリ インストール中..."
# 注: transformers >= 4.57.3 が必要 (gemma3_text モデルタイプ対応)
pip install "transformers>=4.57.3" datasets peft trl accelerate safetensors
echo "✓ インストール完了"
echo ""

# 4. 追加ライブラリのインストール
echo "[4/5] 追加ツールをインストール中..."
pip install wandb huggingface-hub
echo "✓ インストール完了"
echo ""

# 5. 動作確認
echo "[5/5] 動作確認中..."
python3 << 'EOF'
import torch
import os
from pathlib import Path

print("=" * 60)
print("環境確認結果:")
print("=" * 60)

# PyTorch
print(f"PyTorch バージョン: {torch.__version__}")
print(f"GPU 利用可能: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU メモリ: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
else:
    print(f"CPU スレッド数: {torch.get_num_threads()}")

print()

# Transformers
try:
    from transformers import __version__ as tf_version
    from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
    print(f"Transformers バージョン: {tf_version}")
    print("✓ Transformers: OK")
except Exception as e:
    print(f"✗ Transformers エラー: {e}")

# PEFT
try:
    from peft import __version__ as peft_version
    from peft import LoraConfig, get_peft_model, PeftModel
    print(f"PEFT バージョン: {peft_version}")
    print("✓ PEFT: OK")
except Exception as e:
    print(f"✗ PEFT エラー: {e}")

# Safetensors
try:
    from safetensors import __version__ as st_version
    print(f"Safetensors バージョン: {st_version}")
    print("✓ Safetensors: OK")
except Exception as e:
    print(f"✗ Safetensors エラー: {e}")

# WandB
try:
    import wandb
    print(f"WandB: OK")
except Exception as e:
    print(f"⚠ WandB: {e}")

print()
print("=" * 60)
print("✓ セットアップ完了！")
print("=" * 60)
EOF

echo ""
echo "次のステップ:"
echo "  1. ファインチューニングの実行:"
echo "     python3 finetune.py --wandb_user=<ユーザー名> --wandb_project=<プロジェクト名>"
echo ""
echo "  2. LORA から GGUF への変換:"
echo "     bash run_conversion.sh"
echo ""
echo "  3. llama.cpp でのサーバー起動:"
echo "     ./build/bin/llama-server -m <ベースモデル> --lora <変換済みLoRA>"
echo ""
echo "詳細ガイド:"
echo "  - CONVERSION_GUIDE.md"
echo "  - NEXT_STEPS.md"
echo "=========================================="
