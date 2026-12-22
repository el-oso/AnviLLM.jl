# llama.cpp DFlash speculative decoding, notes for reimplementation

Source: /home/el_oso/Documents/claude/llama.cpp-nano @ ca6e2e460. Paths are relative to it.
Concrete numbers for the Glimmer drafter come from reading the headers of
`/home/el_oso/Documents/claude/models/glimmer15/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (drafter)
and `.../Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (target), not from llama.cpp.
Statements marked (inferred) are not stated in the source.

## 0. Variants

One GGUF architecture `dflash` (`src/llama-arch.cpp:166`), four variants (`include/llama.h:233-238`:
DFLASH=0, DFLASH2=1, DSPARK=2, LILICORR=3). The variant is chosen from the GGUF contents, not from a key
(`src/models/dflash.cpp:42-56`):
- tensor `markov_w1.weight` present: DSPARK
- else tensor `selector_hidden.weight` present: DFLASH2
- else metadata `lilicorr.hidden_size` present: LILICORR
- else plain DFLASH (shared `fc` fusion, no conv, no selector; greedy top-1 of the logits)

The Glimmer drafter is DFLASH2 (has `selector_hidden.weight`, conv and selector keys). Everything below is
DFlash2 unless said otherwise. There are also "backbones" (`BACKBONE_BASE/DSV4/DSV41/MISTRAL_LARGE4`,
`dflash.cpp:79-95`); Glimmer uses BASE (a plain Qwen3-style transformer layer stack). Ignore the others.

Spec type names (`common/speculative.cpp:78-80`, `common/common.h:186-189`): `draft-dflash`, `draft-dflash2`,
`draft-dspark`, `draft-lilicorr`. `draft-dflash` is the generic one and runs any DFlash-family draft: the
loaded head picks the driver class (`speculative.cpp:3436-3470`). The other three types must match the head or
construction throws (`:3454`). Only one DFlash-family type per run (`:3385-3389`).

## 1. The GGUF

### 1.1 Metadata keys (prefix `dflash.`; `src/llama-arch.cpp:464-470`, read at `dflash.cpp:7-100`)

Standard keys, read as for any LLM: `block_count, context_length, embedding_length, feed_forward_length,
attention.head_count, attention.head_count_kv, attention.key_length, attention.value_length,
attention.layer_norm_rms_epsilon, rope.freq_base`.

DFlash-specific keys:

| key | meaning | required | Glimmer drafter value |
|---|---|---|---|
| `dflash.block_size` | trained block (anchor + masks) | no for the loader (`:46`), read again by the driver, default 16 (`speculative.cpp:1060`) | 16 |
| `dflash.conv_kernel_size` | depthwise conv taps | DFlash2: yes (`dflash2.cpp:9`) | 2 |
| `dflash.conv_group_size` | channels per conv-coefficient group | DFlash2: yes | 16 |
| `dflash.selector_rank` | selector embedding rank | DFlash2: yes | 256 |
| `dflash.selector_top_k` | candidates kept per position | DFlash2: yes | 16 |
| `dflash.selector_softcap_after_correction` | bool: softcap the scores, not the logits (`dflash.cpp:51`) | no, default false | absent |
| `dflash.target_layers` | i32 array: target layer ids whose INPUT the draft reads (`dflash.cpp:59`) | yes, non-empty, >= 0 | [2, 14, 26, 38, 50] |
| `dflash.attention.causal` | block-internal attention causal? Read as a string compare to "true" by the driver (`speculative.cpp:1066`) | no, default false | false |
| `dflash.attention.sliding_window` | window | no | 2048 |
| `dflash.attention.sliding_window_pattern` | bool per layer | with window | [1,1,1,1,1] (all layers sliding) |
| `dflash.target_feature_tap` | "layer_input" (default) or "attn_input" (`speculative.cpp:1140`) | no | absent, so layer_input |
| `dflash.logit_scale`, `dflash.final_logit_softcapping`, `dflash.embedding_scale`, `dflash.attention.scale`, `dflash.hidden_activation` | optional; hidden_act default silu (`dflash.cpp:11-25`) | no | ALL ABSENT in this file |
| `tokenizer.ggml.mask_token_id` | the mask token (`speculative.cpp:1071`, `llama_vocab_mask`) | yes in practice | 201818 |

The rest of the Glimmer drafter header: `block_count=5, embedding_length=6656, feed_forward_length=19968,
head_count=32, head_count_kv=8, key_length=value_length=128, rope.freq_base=500000, rms_eps=1e-5,
context_length=1048576, general.size_label=2.8B`. No `rope.dimension_count`, no rope sections, so NEOX rope over
the full 128 dims (inferred: n_rot defaults to head dim). Tokenizer is a copy of the target's (gpt2/llama4 pre,
bos 200000, eos 200001), vocab 202048.

Note the drafter has 8 KV heads; the target has 2.

### 1.2 Tensors (`dflash.cpp:107-141`, `:193-232`, `dflash2.cpp:5-41`; names from `llama-arch.cpp:948-959`)

Shapes in ggml order (ne0 first), `E`=n_embd=6656, `H`=head dim 128, `nh`=32, `nkv`=8, `F`=19968, `T`=len(target_layers)=5,
`K`=conv kernel 2, `g`=group size 16, `V`=vocab 202048, `r`=rank 256. Types as in the file: BF16 for selector
and conv_proj tensors, Q4_K for big matrices, F32 for norms and conv_base.

Global:
- `fc.weight` {T*E, E} = {33280, 6656}, Q4_K. Required unless layers have `ctx_mix`.
- `enc.output_norm.weight` {E} F32 ("hidden_norm", applied after fc).
- `output_norm.weight` {E} F32 (decoder final norm).
- `fc_norm.weight` {E, T} optional per-target-layer norm before fc. ABSENT in Glimmer file.
- `token_embd_norm.weight` optional anchor-embedding norm. ABSENT.
- `token_embd.weight`, `output.weight`: optional. ABSENT in Glimmer file: the drafter uses the TARGET's
  `token_embd.weight` and `output.weight` (`dflash.cpp:320-341`, shared via `ctx_other`). A reduced-vocab draft
  would ship `d2t` (I64 {n_vocab_draft}) plus its own head; not Glimmer.
- DFlash2: `selector_predecessor.weight` {r, V} BF16, `selector_successor.weight` {r, V} BF16,
  `selector_hidden.weight` {E, r} BF16. Loader requires `E >= top_k*(top_k+1)` (`dflash2.cpp:13`), i.e. the packed
  lattice row of `k + k*k` floats must fit in an E-wide row (see 2.7).

Per layer i in 0..4 (all required except as noted):
- `attn_norm` {E}; `attn_q` {E, nh*H}={6656,4096}; `attn_k` {E, nkv*H}={6656,1024}; `attn_v` {E,1024} (optional;
  absent means V = K then rms-normed, `dflash.cpp:421`); `attn_output` {nh*H, E}={4096,6656};
  `attn_q_norm` {H}, `attn_k_norm` {H} (optional but present).
- `ffn_norm` {E}; `ffn_gate` {E,F}, `ffn_up` {E,F}, `ffn_down` {F,E}.
- DFlash2 conv: `attn_conv_base` {E, K, 2} F32, `attn_conv_proj.weight` {E, 2*K*(E/g)}={6656,1664} BF16,
  `ffn_conv_base` {E,K,2}, `ffn_conv_proj.weight` {E,1664} (`dflash2.cpp:33-38`). Names have no ".weight" for the
  `*_conv_base` tensors.
- Optional, absent in Glimmer: q/k/v/o biases, `attn_gate` (head-wise sigmoid gate), attn/ffn post-norms,
  `layer_output_scale`, `attn_sinks`, per-layer `ctx_mix/ctx_norm/attn_k_ctx/attn_v_ctx/attn_k_ctx_norm`.

Variant differences: DFLASH = global tensors and layers only. DFLASH2 adds conv_* per layer and the three
selector tensors. DSPARK adds `markov_*` tensors and a mask-embedding (`dspark.cpp`, not read here). LILICORR adds
a scorer (`lilicorr.cpp`, not read here). Layers with `ctx_mix` (Inkling2 DSpark) replace `fc`; not Glimmer.

## 2. The drafter forward graph (DFlash2, base backbone)

`build_arch_graph` (`dflash.cpp:710+`) picks `graph_dflash2` (`dflash2.cpp:212`). The same model is run in two
modes chosen by batch type (`dflash2.cpp:213-220`): an embd batch (target features) = "inject"; a token batch =
"draft".

### 2.1 What it reads from the target

Layer inputs (the residual stream entering layer id, BEFORE that layer's attn_norm) of target layers
`target_layers = [2,14,26,38,50]` (0-based layer index; `t_layer_inp[il] = inpL` at the top of each layer loop,
`src/models/muse-glimmer.cpp:81`). The converter stores HF output-layer-id + 1 (`conversion/muse_glimmer.py:185-189`),
so these are the outputs of HF layers 1,13,25,37,49; layer input 2 = output of layer 1. For Glimmer layer 0's
input is the embedding after an unweighted RMS norm (`muse-glimmer.cpp:68-70`); layer 52 (final) is not exposed
by Glimmer (only ids 0..51 are set). Capture is a per-layer opt-in on the target context
(`llama_set_embeddings_layer_inp`, `speculative.cpp:1127`). Values are f32 rows [n_embd_tgt] per token. They are
the raw residual stream: no norm applied by the target, no final norm.

Glimmer-specific: the layers sit at a 12-layer stride across a 52-layer, 4-period SWA pattern
(`load_swa_pattern(ml, 4)`, `muse-glimmer.cpp:14`): target layers 3,7,11,... are global (pattern
`1,1,1,0,...` in the target GGUF), so the tapped layer-inputs 2,14,26,38,50 are all inputs to SWA layers
(index mod 4 == 2) (inferred from the pattern; the tap itself does not depend on it).

### 2.2 Inject pass: fuse features, write the draft KV cache (`dflash.cpp:300-317`, `:412-458`)

For each target position p (rows of the target batch), with feats = concat over k of layer_inp[target_layers[k]]
(order = `target_layers` order, each block `n_embd_tgt` wide; `speculative.cpp:1292-1307`, device-buffer path
requires ascending ids and keeps ascending order, `:1148-1165`):
```
x   = feats                              # [T*E]
(if fc_norm: per-E-chunk RMSNorm with fc_norm[:,k])   # absent for Glimmer
g   = fc @ x                              # [E]
g   = rmsnorm(g, eps) * enc.output_norm   # "inp_g"
for each draft layer il:
    Kc = attn_k @ g (+bias) ; Vc = attn_v @ g (+bias)       # NO attn_norm, no conv here
    Kc = reshape [H, nkv] ; Vc = reshape [H, nkv]
    Kc = rmsnorm_per_head(Kc) * attn_k_norm                 # V is not normed (attn_v exists)
    Kc = rope(Kc, pos=p)                                    # same rope as the draft pass
    write Kc, Vc to the draft KV cache of layer il at position p, sequence seq
```
No output rows, no attention in this pass. rope type NEOX, base 500000, positions are the target's positions
(4-slot position array `{p,p,p,0}` in the driver; with NEOX only slot 0 is used).

### 2.3 Draft pass: forming the block (`speculative.cpp:1730-1763`)

For a sequence with `pos0 = slot.prompt.tokens.pos_next()` (position the last sampled, not-yet-decoded token will
take) and `id_last = slot.sampled`:
```
n_draft = params.n_max          # <= block_size-1 = 15
block   = [id_last, MASK, MASK, ... MASK]     # n_draft+1 tokens
positions = pos0, pos0+1, ..., pos0+n_draft
```
Several sequences' blocks go into one ubatch; `n_blocks = ubatch.n_seqs_unq`, `block_size = n_tokens/n_blocks`
(`dflash2.cpp:63-65`). The anchor sits at position 0 of the block, not predicted; masks are positions 1..n_draft
and predict draft tokens 1..n_draft (token at block position i is the i-th draft token: position i is trained to
output the token that FOLLOWS the context + i-1 drafts, i.e. block row i predicts the token at absolute position
pos0+i). (Inferred from the driver reading rows 1..n_draft as the draft sequence.)

### 2.4 Layer loop, op by op (`dflash.cpp:514-654`)

Input: `inpL = tok_embd_target[tokens]` (target's embedding table, shared). No embedding scale, no tok_norm
(both absent for this drafter; `:517-525`). NOTE: the Glimmer target applies an unweighted RMS norm to its
embeddings (`muse-glimmer.cpp:69`); the drafter graph does not. Whether the drafter was trained that way is not
determinable from the source (see 6).

Per layer il (eps = 1e-5 everywhere):
```
n   = rmsnorm(inpL) * attn_norm
dyn_a = attn_conv_proj @ n                                   # [1664] per token (computed from PRE-conv n)
n   = conv(n, dyn_a, attn_conv_base, side=0)                 # see 2.5
Q = attn_q@n ; K = attn_k@n ; V = attn_v@n                   # [H,nh] [H,nkv] [H,nkv]
Q = rmsnorm_head(Q)*attn_q_norm ; K = rmsnorm_head(K)*attn_k_norm      # V not normed
Q = rope(Q,pos) ; K = rope(K,pos)                            # NEOX, full 128 dims, base 5e5
a = attention(Q, K, V; scale = 1/sqrt(128); GQA 32:8)        # see 2.6
a = attn_output @ a
a = conv(a, dyn_a, attn_conv_base, side=1)                   # same coefficients dyn_a, other side
h = a + inpL                                                 # (attn_post_norm absent)
m = rmsnorm(h) * ffn_norm
dyn_f = ffn_conv_proj @ m
m = conv(m, dyn_f, ffn_conv_base, 0)
m = ffn_down @ ( silu(ffn_gate @ m) * ffn_up @ m )           # LLM_FFN_PAR, SiLU (hidden_activation absent)
m = conv(m, dyn_f, ffn_conv_base, 1)
out = m + h                                                  # (ffn_post_norm, out_scale absent)
```
After the last layer: `res = rmsnorm(out) * output_norm`; this is `t_embd` (what the selector's gate reads).
No attention gate, biases, sinks, or MoE for Glimmer.

### 2.5 The conv (`dflash2.cpp:53-116`, `build_dflash2_conv`)

A depthwise, causal, per-block conv with per-token dynamic weights. Input `hidden` [E, n_tokens] viewed as
[E, block_size, n_blocks]. `n_groups = E/g = 416`, `K=2`.
- `dynamic` [2*K*n_groups = 1664, n_tokens] is reshaped to (n_groups, K, 2 sides, n_tokens): flat index
  `gi + n_groups*(tap + K*side)`, i.e. group fastest, then tap, then side. `side` 0 = pre-op conv, 1 = post-op.
- `coeff[c, tap, t] = dynamic[c/g, tap, side, t]` (each coefficient is shared by `g` consecutive channels).
- `base_side[c, tap] = base[c, tap, side]` (base tensor {E, K, 2}, channel fastest).
- `w[c,tap,t] = coeff[c,tap,t] + base_side[c,tap]`.
- `out[c,t] = sum_{tap=0}^{min(K,block_size)-1} w[c,tap,t] * x[c, t-tap]`, where `x[., t-tap]` is the previous
  token WITHIN THE SAME BLOCK and is 0 if `t-tap < 0` (left zero pad, `ggml_pad_ext`, no leakage across blocks).
  Weights are those of the output token t, tap 0 is the current token.
So with K=2: `out[t] = w0[t]*x[t] + w1[t]*x[t-1]`. The conv exists only in the draft pass, not in injection.

### 2.6 Attention

`build_attn` with the draft's own KV cache (`dflash.cpp:575-582`): the K/V of the current block (post-rope) are
first written into the draft cache at the block positions, then each block query attends to everything in the
draft cache for its sequence: the injected context K/V at positions < pos0 AND the block's own K/V at
pos0..pos0+n_draft. Context K/V comes from 2.2 (target-feature-derived), never from the target's KV cache.
- Mask: `llama_set_causal_attn(ctx_dft, causal_attn)` with `causal_attn=false` for Glimmer
  (`speculative.cpp:1169`), so a block query sees ALL block positions including later ones (bidirectional within
  the block). Key at position p0 is masked for a query at p1 only if `p1 - p0 >= n_swa` (n_swa=2048, STANDARD
  sliding window, `llama-hparams.h:589`, `llama-kv-cache.cpp:1860-1866`); future keys are never masked by the
  window. All 5 draft layers are sliding-window layers. `non_causal_type` defaults to ALL
  (`llama-hparams.h:201`), so SWA is applied between block tokens too.
- GQA: 32 query heads over 8 KV heads, head 128, scale 1/sqrt(128) (f_attention_scale absent).
- After drafting, the block's K/V cells are removed from the draft cache (see 3.3); the block's own K/V is
  therefore never kept.

### 2.7 Logits and the DFlash2 selector (`dflash.cpp:656-697`, `dflash2.cpp:103-210`)

```
logits = target.output @ res                     # [V=202048] per block row (all rows incl. anchor)
if drafter has f_logit_scale != 0:  logits *= f_logit_scale
if f_final_logit_softcapping > 0 and not softcap_after_correction:
       logits = cap * tanh(logits / cap)
```
The scale/softcap read the DRAFTER's own hparams (`dflash.logit_scale`, `dflash.final_logit_softcapping`). This
drafter file has neither key, so llama.cpp applies neither to it (see 6).

Selector, per block (position index i = 0..block_size-1, block_size = min(tokens_per_block, dflash.block_size)):
```
cand[i]  = top_k(logits[i], K=16)             # token ids, UNORDERED (ggml_top_k)
unary[i,k] = logits[i][cand[i][k]]
gate[i]  = selector_hidden @ res[i]            # [r=256]
for i = 1 .. n_draft:
    pred embeddings:  P[j] = selector_predecessor[ pred_id_j ]       # [r]
        i == 1: one predecessor = the ANCHOR token id (tokens[block_start])
        i >= 2: K predecessors = cand[i-1][0..K-1]
    S[k]    = selector_successor[ cand[i][k] ]                       # [r]
    score[j][k] = dot( S[k], P[j] * gate[i] ) + unary[i,k]           # elementwise product P*gate first
    (if softcap_after_correction and softcap>0: score = cap*tanh(score/cap))
    row[i]  = [ float(cand[i][0..K-1]) | score[0][0..K-1], score[1][0..K-1], ... ]   # K + K*K floats
              zero-padded to n_embd
for i == 1 the single predecessor's score row is repeated K times so the row layout is uniform.
row[0] (anchor) is all zeros.
```
Score layout inside a row: `scores[j*K + k]`, j = predecessor index into cand[i-1], k = successor index into
cand[i] (`speculative.cpp:1792,1794` reads `row + K + predecessor*K`). The packed lattice [n_embd,
block_size*n_blocks] is returned through the "nextn" embedding output (`llama_get_embeddings_nextn`), so the CPU
reads K + K*K = 272 floats per position.

### 2.8 Output head

Shared with the target: `output.weight` of the target (and its token embedding). No own head, no `d2t` for
Glimmer. If the shared head has padded rows (`ne[0] > n_vocab`) the extra rows are dropped (`dflash.cpp:661`).

## 3. The speculative loop

### 3.1 Drafting (`speculative.cpp:1730-1846`, DFlash2 driver)

One draft ubatch per round for all drafting sequences. After the decode, per sequence (greedy, `probabilistic=false`):
```
pred = 0
for i in 1..n_draft:
    scores = row[i] + K + pred*K
    pred   = argmax_k scores[k]                    # a greedy chain, not a Viterbi search
    (p_min > 0: p = 1/sum_k exp(scores[k]-scores[pred]); if p < p_min: stop)
    draft.push( (token) row[i][pred] )
if len(draft) < n_min: draft = []
```
So draft token i is the best successor given the previously CHOSEN token (only the chosen path's pairwise scores
are used). For i=1 the predecessor is the anchor and `pred=0` is a dummy index (all K predecessor rows equal).
The draft is one-shot (diffusion-style): all positions come from a single forward over the block, then the
selector walk decides the dependency between neighbors. The driver then runs no further draft decodes.

Probabilistic mode (`--spec-draft-sampling probabilistic`, `:1771-1838`): `probs = softmax(scores / temp)` over
the K successors (temp = target request temp), sample with a per-sequence mt19937 seeded with `seed ^ 0x85ebca6b`
(random if default seed), candidates iterated sorted by token id for reproducibility. `q = {token id, score,
prob}` for the K candidates is returned to the verifier. p_min breaks when `1/sum < p_min`.

### 3.2 Verification and acceptance

The server (`tools/server/server-context.cpp:4195-4224`, `:5340-5420`) builds the draft params
`{drafting, n_max = slot.get_n_draft_max(), pos0 = prompt.pos_next(), id_last = slot.sampled, ...}` where
`n_draft_max = min(n_ctx - n_tokens - 2, n_remaining - 1)` (`:646-664`), then decodes the TARGET on
`[id_last, d1..dn]` with output enabled on every row, and:
- Greedy (default): `common_sampler_sample_and_accept_n` (`common/sampling.cpp:698-730`): for i=0..n-1 sample from
  target row i with the full sampler chain (temperature, top-k etc.), accept it; if it differs from `draft[i]`,
  stop (the sampled token is the replacement); also stop after an EOG that is not the last. If all n match, one
  bonus sample from row n. Result length 1..n+1. "Greedy draft" only means the draft is the argmax chain; the
  match test uses whatever the target sampler returns.
- Probabilistic (`:744-848`): accept draft[i] with prob min(1, p/q) (p target prob, q = draft prob from `result_q`);
  on rejection draw from norm(max(0, p - q)) and stop; bonus sample if all accepted. Only used when
  `--spec-draft-sampling probabilistic` (`use_spec_rejection`).
Accepted tokens: `ids[0..m-1]` plus the final one; the final sampled token becomes the next `slot.sampled` (id_last).

### 3.3 State and rollback

- Draft KV cache after drafting: the noise block's cells are removed immediately,
  `llama_memory_seq_rm(ctx_dft, seq, ckpt.pos_max+1, -1)` (`server-context.cpp:4249`); `ckpt.pos_max` is the target's
  pos_max before the draft batch, i.e. `pos0-1`. So between rounds the draft cache holds only injected context K/V
  for committed positions.
- Target cache: after acceptance, `slot.mem.seq_rm(slot.id, prompt.tokens.pos_next(), -1)` (`:5452`) trims the
  rejected draft positions; `common_memory` (`common/common.h:~1140`) covers both ctx_tgt and ctx_dft, so the
  draft cache is trimmed to the same position. For a target that cannot partially `seq_rm` (recurrent/hybrid),
  the server restores a checkpoint and replays the accepted tokens (`:5372-5416`); not relevant for Glimmer
  (inferred: Glimmer is attention-only).
- Feature capture/injection: after EVERY target decode (prompt prefill chunks and verification batches),
  `common_speculative_process(spec, batch)` is called (`server-context.cpp:5170-5178`; impl
  `speculative.cpp:1190-1330`). It takes the layer-input rows of the batch for the 5 target layers and injects
  them into the draft cache at the batch positions (2.2), in chunks of the draft `n_ubatch`. The verification
  batch is injected in full including rejected draft tokens' rows; those cells are removed again by the seq_rm
  above. Accepted positions keep their injected K/V. Id_last's feature is therefore injected in the NEXT round
  when it is part of the verification batch, which is why the draft anchor at pos0 attends only to injected
  positions < pos0 plus its own block K/V.
- Feature path: default is a target-side device buffer (`llama_set_embeddings_layer_inp_dev`) so rows go
  GPU-to-GPU via `ggml_get_rows(layer_inp_src, embd_rows)` (`dflash.cpp:283-297`); env `LLAMA_DFLASH_DEV=0` or
  non-ascending `target_layers` falls back to host copies (`speculative.cpp:1148-1165`). Math is identical.
- `llama_set_embeddings_nextn(ctx_dft, true, masked=false)` for DFlash2: the lattice is needed at all rows
  (`:1166`). Plain DFlash uses backend top-10 sampling and masked nextn.
- `begin()` only warns if the draft cache `pos_max < N-1` after prefill (draft quality degrades, not an error).

## 4. Options (`common/arg.cpp`, `common/common.h:350-360`)

- `--spec-type draft-dflash` (or `draft-dflash2`); also auto-selected when the draft model's
  `general.architecture == "dflash"` (`speculative.cpp:3040-3070`); `-hf`/download flag `--dflash` fetches a sidecar.
- `--spec-draft-model / -md / --model-draft FNAME` (`arg.cpp:4439`), env `LLAMA_ARG_SPEC_DRAFT_MODEL`.
- `--spec-draft-n-max N` default 3 (env `LLAMA_ARG_SPEC_DRAFT_N_MAX`); for DFlash it is clamped to
  `block_size-1` = 15 with a warning (`speculative.cpp:1085-1091`); the README example uses 7
  (`examples/speculative-simple/README.md:40`). Block length = n_max + 1.
- `--spec-draft-n-min N` default 0: a draft shorter than n_min is discarded (also clamped to n_max).
- `--spec-draft-p-min P` default 0.0 (confidence stop; DFlash2: `1/sum exp((s_k - s_max)/temp)`).
- `--spec-draft-p-split` 0.1 (not used by the DFlash drivers I read).
- `--spec-draft-sampling {greedy,probabilistic}` default greedy.
- `--spec-draft-backend-sampling` default on; DFlash2 ignores it (no backend sampling).
- Draft context: `-ngld`, `-devd`, `--spec-draft-n-ubatch`, `--spec-draft-type-k/-v`, etc.
- Output slots for the draft context: `n_outputs_max = n_parallel * (n_max+1)` (`:3270-3274`).

## 5. Edge cases

- Block length: n_max+1 tokens, n_max <= block_size-1 (15). The selector assumes `block_size = min(tokens_per_block,
  dflash.block_size)`; positions beyond are not scored.
- Draft context: position range must fit the draft cache; the explicit `pos0 + n_block_tokens > n_ctx_seq(ctx_dft)`
  check I found is in the DSpark driver (`:1565`), not in the DFlash/DFlash2 driver (not determined whether another
  guard exists).
- Sliding window: draft K/V older than 2048 positions from the query are masked (and can be freed by the draft
  cache). The target's own window/global layout does not affect the draft: the draft reads target hidden states,
  not target K/V.
- Vocabulary: no `common_speculative_are_compatible` call in the DFlash driver (that check, `speculative.cpp:109-170`,
  is called from the draft-simple driver only, `:286`). In practice the drafter shares the target's token embedding
  and output head via `ctx_other`, so the vocab must be the target's (Glimmer: 202048 rows, selector tables sized V).
  The mask token id comes from the drafter's GGUF (`tokenizer.ggml.mask_token_id`, 201818).
- Encoder width: `T * n_embd_target` must equal `fc` input width, else the context creation throws
  (`src/llama-context.cpp:277-285`); target layer ids must be within `[0, n_layer_target]` (`:272-275`).
- Context shifts, multimodal: an M-RoPE image that pins all rows to one position is skipped for injection when the
  cache is windowed (`speculative.cpp:1236-1245`, only matters for embeddings batches).
- The draft context's `n_seq_max` must equal the speculative `n_seq` (check at `:297`, draft-simple; DFlash assumed same).
- Two quantized caches: FP8 KV is rejected for DFLASH (`llama-context.cpp:4948`).

## 6. What I could not determine

1. Logit scale / softcap for the Glimmer drafter. The target has `logit_scale=0.19611613` and
   `final_logit_softcapping=20.0`. The DFlash2 graph applies `dflash.logit_scale` and
   `dflash.final_logit_softcapping` from the DRAFTER's GGUF, and this file has neither key, so llama.cpp runs the
   selector on UNSCALED, UNCAPPED lm-head logits. Converter writes them only when the HF config carries them
   (`conversion/qwen.py:986-995`); whether the HF Glimmer drafter was trained with them is not in the source. The
   `unary` term and the pairwise scores mix scales, so this matters for the argmax chain.
2. Embedding RMS norm: the Glimmer target applies an unweighted RMS norm to the embedding
   (`muse-glimmer.cpp:68-70`); the drafter graph feeds the raw target embedding to layer 0 (no tok_norm tensor in
   the file). Training-time behavior unknown.
3. Why the Glimmer drafter file was produced by the DFlash2 path: `conversion/muse_glimmer.py`
   `MuseGlimmerAssistantModel` writes block_size, target_layers (+1), sliding window, but not conv/selector keys;
   those come from `conversion/qwen.py` `DFlashModel` (dflash_config). The exact converter used for the file on disk
   is not shown.
4. DSpark/LiliCorr details (`dspark.cpp`, `lilicorr.cpp`), the DSV4/ML4 backbones, ctx_mix path: not read.
5. Draft context creation parameters in the server (draft n_ctx, KV types, whether the draft cache is the iSWA
   or a plain cache for an all-SWA base backbone): not traced (`create_memory` for BASE falls to
   `llama_model_base::create_memory`).
6. Acceptance statistics, expected accept length for Glimmer: nothing in the source.
7. Exact rope n_rot for the drafter (no `rope.dimension_count` key; assumed 128 = key_length).
8. ggml type codes read from the header: 12 = Q4_K, 30 = BF16, 0 = F32 (from ggml's enum, not from this repo's source).
