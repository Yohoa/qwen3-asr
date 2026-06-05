# coding=utf-8
# SPDX-License-Identifier: Apache-2.0
"""
生成本地测试音频(16kHz 单声道 WAV),不依赖外网。
用于在网络受限环境中测试 Qwen3-ASR 的转写链路。

用法:
    python examples/make_test_audio.py [输出路径]
默认输出 /tmp/test_audio.wav
"""

import sys
import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000


def main() -> None:
    out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/test_audio.wav"
    duration = 3.0
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)

    # 合成一段类语音的调频信号 + 轻微噪声(仅用于跑通链路,非真实语音)
    f0 = 120.0  # 基频
    signal = 0.3 * np.sin(2 * np.pi * f0 * t)
    for k in range(2, 6):  # 叠加谐波
        signal += (0.3 / k) * np.sin(2 * np.pi * f0 * k * t)
    envelope = 0.5 * (1 - np.cos(2 * np.pi * np.clip(t / duration, 0, 1)))  # 渐入渐出
    signal *= envelope
    signal += 0.005 * np.random.randn(len(t))
    signal = (signal / np.max(np.abs(signal)) * 0.9).astype(np.float32)

    sf.write(out, signal, SAMPLE_RATE)
    print(f"[OK] 已生成测试音频: {out} ({duration}s, {SAMPLE_RATE}Hz)")


if __name__ == "__main__":
    main()
