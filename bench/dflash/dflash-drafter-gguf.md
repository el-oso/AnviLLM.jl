# dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf (sha256 f60ab6de…, read with GGUFForge 2026-12-20)

general.architecture = "dflash"; name "Muse Glimmer 1.5 30B DFlash2 drafter (INT4, Q4_K)"; size_label 2.8B; file_type 15.
dflash.block_count 5; embedding_length 6656; feed_forward_length 19968; attention: causal = false, head_count 32,
head_count_kv 8, key/value_length 128, rms eps 1e-5, sliding_window 2048, sliding_window_pattern all true (5 layers);
rope.freq_base 500000; context_length 1048576; block_size 16; conv_kernel_size 2; conv_group_size 16;
selector_rank 256; selector_top_k 16; target_layers Int32[2, 14, 26, 38, 50].
Tokenizer: gpt2 / pre "llama4" (same as Glimmer); chat template "Muse Glimmer ATEM Chat Template".

81 tensors. Global: selector_hidden.weight [6656,256] BF16; selector_predecessor.weight [256,202048] BF16;
selector_successor.weight [256,202048] BF16; fc.weight [33280,6656] Q4_K (33280 = 5 × 6656: concatenated target
layers); enc.output_norm.weight [6656]; output_norm.weight [6656]. No token embedding or output head of its own.
Per block: attn_conv_base [6656,2,2] F32; attn_conv_proj [6656,1664] BF16 (1664 = 6656/4); attn_norm; attn_q [6656,4096],
attn_k [6656,1024], attn_v [6656,1024], attn_output [4096,6656] Q4_K; attn_q_norm/attn_k_norm [128];
ffn_conv_base [6656,2,2]; ffn_conv_proj [6656,1664] BF16; ffn_norm; ffn_gate/ffn_up [6656,19968], ffn_down [19968,6656] Q4_K.
