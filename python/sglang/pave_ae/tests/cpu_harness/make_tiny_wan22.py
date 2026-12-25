"""Tiny random-weight Wan2.2-TI2V-5B layout (48-channel latents, residual VAE with patch 2), from the tiny Wan2.1."""
import json, os, shutil, sys
import torch
src, out = sys.argv[1], sys.argv[2]
shutil.rmtree(out, ignore_errors=True)
shutil.copytree(src, out)
torch.manual_seed(1)
from diffusers import WanTransformer3DModel, AutoencoderKLWan
shutil.rmtree(os.path.join(out, "transformer")); shutil.rmtree(os.path.join(out, "vae"))
WanTransformer3DModel(patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=16, in_channels=48, out_channels=48,
                      text_dim=32, freq_dim=32, ffn_dim=64, num_layers=2, cross_attn_norm=True,
                      qk_norm="rms_norm_across_heads", eps=1e-6, image_dim=None, added_kv_proj_dim=None,
                      rope_max_seq_len=1024).save_pretrained(os.path.join(out, "transformer"))
AutoencoderKLWan(base_dim=8, decoder_base_dim=16, z_dim=48, dim_mult=[1, 2, 4, 4], num_res_blocks=1, attn_scales=[],
                 temperal_downsample=[False, True, True], dropout=0.0, latents_mean=[0.0] * 48, latents_std=[1.0] * 48,
                 is_residual=True, in_channels=12, out_channels=12, patch_size=2, scale_factor_temporal=4,
                 scale_factor_spatial=16).save_pretrained(os.path.join(out, "vae"))
sc = json.load(open(os.path.join(out, "scheduler", "scheduler_config.json")))
sc["flow_shift"] = 5.0
json.dump(sc, open(os.path.join(out, "scheduler", "scheduler_config.json"), "w"), indent=1)
print("ok", out)
