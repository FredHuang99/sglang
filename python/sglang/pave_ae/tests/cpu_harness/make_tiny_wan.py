"""Tiny random-weight Wan2.1-T2V model in diffusers layout (for CPU tests of the real worker code)."""
import json, os, sys, tempfile
import torch
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
torch.manual_seed(0)
from diffusers import WanTransformer3DModel, AutoencoderKLWan
from transformers import UMT5Config, UMT5EncoderModel, T5TokenizerFast, T5Tokenizer
import sentencepiece as spm

# tokenizer: tiny sentencepiece model
d = tempfile.mkdtemp()
corpus = os.path.join(d, "c.txt")
with open(corpus, "w") as f:
    for i in range(400):
        f.write(f"a small boat sails across a calm lake at sunset {i} lighthouse cliff storm bright tones overexposed static blurred details\n")
spm.SentencePieceTrainer.train(input=corpus, model_prefix=os.path.join(d, "sp"), vocab_size=64, model_type="unigram",
                               pad_id=0, eos_id=1, unk_id=2, bos_id=-1, character_coverage=1.0)
tok = T5Tokenizer(vocab_file=os.path.join(d, "sp.model"), extra_ids=0)
tok.save_pretrained(os.path.join(out, "tokenizer"))
T5TokenizerFast.from_pretrained(os.path.join(out, "tokenizer")).save_pretrained(os.path.join(out, "tokenizer"))

te_cfg = UMT5Config(vocab_size=128, d_model=32, d_kv=8, d_ff=64, num_layers=2, num_heads=4,
                    relative_attention_num_buckets=32, relative_attention_max_distance=128, feed_forward_proj="gated-gelu",
                    is_encoder_decoder=False, use_cache=False, pad_token_id=0, eos_token_id=1, decoder_start_token_id=0)
UMT5EncoderModel(te_cfg).save_pretrained(os.path.join(out, "text_encoder"))

tr = WanTransformer3DModel(patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=16, in_channels=16, out_channels=16,
                           text_dim=32, freq_dim=32, ffn_dim=64, num_layers=2, cross_attn_norm=True,
                           qk_norm="rms_norm_across_heads", eps=1e-6, image_dim=None, added_kv_proj_dim=None, rope_max_seq_len=1024)
tr.save_pretrained(os.path.join(out, "transformer"))

vae = AutoencoderKLWan(base_dim=8, z_dim=16, dim_mult=[1, 2, 4, 4], num_res_blocks=1, attn_scales=[],
                       temperal_downsample=[False, True, True], dropout=0.0,
                       latents_mean=[0.0] * 16, latents_std=[1.0] * 16)
vae.save_pretrained(os.path.join(out, "vae"))

# the scheduler config of Wan-AI/Wan2.1-T2V-1.3B-Diffusers (a newer diffusers would add keys SGLang's scheduler rejects)
os.makedirs(os.path.join(out, "scheduler"), exist_ok=True)
json.dump({"_class_name": "UniPCMultistepScheduler", "_diffusers_version": "0.33.0.dev0", "beta_end": 0.02,
           "beta_schedule": "linear", "beta_start": 0.0001, "disable_corrector": [], "dynamic_thresholding_ratio": 0.995,
           "final_sigmas_type": "zero", "flow_shift": 3.0, "lower_order_final": True, "num_train_timesteps": 1000,
           "predict_x0": True, "prediction_type": "flow_prediction", "rescale_betas_zero_snr": False,
           "sample_max_value": 1.0, "solver_order": 2, "solver_p": None, "solver_type": "bh2", "steps_offset": 0,
           "thresholding": False, "timestep_spacing": "linspace", "trained_betas": None, "use_beta_sigmas": False,
           "use_exponential_sigmas": False, "use_flow_sigmas": True, "use_karras_sigmas": False},
          open(os.path.join(out, "scheduler", "scheduler_config.json"), "w"), indent=1)

json.dump({"_class_name": "WanPipeline", "_diffusers_version": "0.37.0",
           "scheduler": ["diffusers", "UniPCMultistepScheduler"], "text_encoder": ["transformers", "UMT5EncoderModel"],
           "tokenizer": ["transformers", "T5TokenizerFast"], "transformer": ["diffusers", "WanTransformer3DModel"],
           "vae": ["diffusers", "AutoencoderKLWan"]}, open(os.path.join(out, "model_index.json"), "w"), indent=1)
print("ok", out)
