"""Build the encoder and the LagFormer regressor from a flat config dict."""
from __future__ import annotations

from model.encoder import Encoder
from model.lagformer import LagFormer


def build_encoder(cfg) -> Encoder:
    return Encoder(
        d_model=cfg["d_model"], n_blocks=cfg["n_blocks"], n_heads=cfg["n_heads"],
        ffn_hidden=cfg["ffn_hidden"], dropout=cfg["dropout"],
        pe_p_min=cfg["pe_p_min"], pe_p_max=cfg["pe_p_max"],
        dt_bias=cfg.get("dt_bias", False),
        dt_bias_freqs=cfg.get("dt_bias_freqs", 64),
        spread_init=cfg.get("spread_init", True),
        use_err=cfg.get("use_err", True),
        grad_ckpt=cfg.get("grad_ckpt", False),
        obs_fusion=cfg.get("obs_fusion", "add"),
        pe_proj=cfg.get("pe_proj", False),
        pe_learn_freq=cfg.get("pe_learn_freq", False),
        packed=cfg.get("enc_packed", True))


def build_regressor(cfg, encoder):
    kw = dict(lo=cfg["hl_lo"], hi=cfg["hl_hi"], n_bins=cfg["hl_bins"],
              sigma_bins=cfg["hl_sigma_bins"], dropout=cfg["dropout"],
              predict_win=cfg.get("predict_win", 8))
    return LagFormer(
        encoder, lag_channels=cfg.get("lag_channels", 16),
        n_harm=cfg.get("n_harm", 40), comb_width=cfg.get("comb_width", 128),
        lag_chunk=cfg.get("lag_chunk", 32),
        lag_refine=cfg.get("lag_refine", 2),
        lag_fused=cfg.get("lag_fused", True),
        comb_cnn_width=cfg.get("comb_cnn_width", 0),
        comb_cnn_layers=cfg.get("comb_cnn_layers", 3),
        comb_cnn_kp=cfg.get("comb_cnn_kp", 1),
        cnn_width=cfg.get("cnn_width", 128),
        cnn_layers=cfg.get("cnn_layers", 4),
        global_bias=cfg.get("global_bias", True),
        lag_kappa=cfg.get("lag_kappa", 4.0), **kw)
