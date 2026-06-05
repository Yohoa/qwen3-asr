# coding=utf-8
# SPDX-License-Identifier: Apache-2.0
"""
CPU 冒烟测试脚本 (Qwen3-ASR-1.7B, Transformers 后端)

与官方 example_qwen3_asr_transformers.py 的区别:
  - device_map 改为 "cpu"(本环境无 GPU)
  - dtype 改为 float32(CPU 不支持 bfloat16 高效计算)
  - 使用本地音频文件,不依赖外网下载(HF/OSS 在本环境被网络白名单拦截)
  - 默认关闭 forced_aligner,先验证最小转写链路

用法:
    python examples/example_qwen3_asr_cpu_smoketest.py [音频路径]
未提供音频时,默认使用 /tmp/test_audio.wav(可用 make_test_audio.py 生成)。
"""

import sys
import os
import torch

from qwen_asr import Qwen3ASRModel

ASR_MODEL_PATH = os.environ.get("ASR_MODEL_PATH", "Qwen/Qwen3-ASR-1.7B")  # 更大更强的版本


def main() -> None:
    audio_path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/test_audio.wav"
    if not os.path.exists(audio_path):
        print(f"[!] 音频不存在: {audio_path}\n    先运行: python examples/make_test_audio.py")
        sys.exit(1)

    print(f"[*] 加载模型(CPU/float32): {ASR_MODEL_PATH}")
    asr = Qwen3ASRModel.from_pretrained(
        ASR_MODEL_PATH,
        dtype=torch.float32,
        device_map="cpu",
        max_inference_batch_size=8,
        max_new_tokens=256,
    )

    print(f"[*] 转写音频: {audio_path}")
    results = asr.transcribe(audio=audio_path, language=None, return_time_stamps=False)
    for i, r in enumerate(results):
        print(f"[sample {i}] language={r.language!r}")
        print(f"[sample {i}] text={r.text!r}")
    print("[OK] 转写链路跑通")


if __name__ == "__main__":
    main()
