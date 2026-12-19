"""VisionEngine: o motor de vídeo por IA do VisionPlay, escrito do zero.

VAE 3D causal + DiT de vídeo com rectified flow, kernels Triton, extensão
C++/CUDA, leitor/gravador SafeTensors próprio, tokenizer BPE próprio e
FFmpeg para MP4/HLS. Os módulos pesados (PyTorch) são importados só quando
usados, para que comandos como `info` e `validate` funcionem sem GPU.
"""
__version__ = "0.5.0"
CODENAME = "Início da História"
