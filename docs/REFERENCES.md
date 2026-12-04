# References

## Source being ported
- ahcore (0.4.0): https://github.com/NKI-AI/ahcore, https://pypi.org/project/ahcore/
  - `ahcore/models/layers/attention.py` — GatedAttention (U→tanh, V→sigmoid, w, temperature, eval-only top-k)
  - `ahcore/models/encoders/abmil_encoder.py` — ABMILEncoder (embed_mlp → GatedAttention)
  - `ahcore/models/layers/mlp.py` — build_mlp ([Linear→act→Dropout]×hidden, final plain Linear)
  - `ahcore/models/classifiers/ab_mil.py` — ABMIL classifier (head stays in PyTorch)
- Ilse, Tomczak, Welling (2018), Attention-based Deep MIL: https://arxiv.org/abs/1802.04712

## Kernel design
- cuDNN FE-OSS "CSA Fused Compressor" (gated-softmax pooling, varlen, numerics/test methodology):
  https://docs.nvidia.com/deeplearning/cudnn/latest/fe-oss-apis/csa.html
- Bit-ML, fused SwiGLU kernel (GEMM + gate epilogue, fwd-only fusion, benchmarks vs compile):
  https://bit-ml.github.io/blog/fused-swiglu-kernel/
- Triton tutorial 06, Fused Attention (FlashAttention-2 in Triton):
  https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html
- Triton tutorial 03 (matmul, K-loop, autotune) and 04 (low-memory dropout with tl.rand / Philox):
  https://triton-lang.org/main/getting-started/tutorials/index.html
- FlashAttention-2 (Dao, 2023): https://arxiv.org/abs/2307.08691
- Flash-Decoding (split-KV + merge for single query): https://crfm.stanford.edu/2023/10/12/flashdecoding.html
- "The Anatomy of a Triton Attention Kernel" (launch overhead, CUDA graphs vs autotuning): https://arxiv.org/abs/2511.11581
- flash-linear-attention (reference → kernel → parity → benchmark workflow): https://github.com/fla-org/flash-linear-attention

## PyTorch integration
- Custom Triton ops for torch.compile (`torch.library.triton_op`):
  https://pytorch.org/tutorials/recipes/torch_compile_user_defined_triton_kernel_tutorial.html
- Extending autograd (`torch.autograd.Function`): https://pytorch.org/docs/stable/notes/extending.html

## Hardware
- NVIDIA compute capability table: https://developer.nvidia.com/cuda-gpus
- Transformer Engine support matrix (BF16 requires cc ≥ 8.0): https://nvidia.github.io/TransformerEngine/support_matrix.html
