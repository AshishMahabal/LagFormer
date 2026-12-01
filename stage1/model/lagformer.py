"""LagFormer first stage: encoder -> lag correlogram -> harmonic comb -> period-axis decoder.

The output is a vector of logits over n_bins log10-period bins (an HL-Gauss
classification head); `predict` turns it into a point estimate of log10 P.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from model.decoder import PeriodAxisCNN
from model.heads import GammaPool, GlobalBias, HLGauss
from model.lag import HarmonicComb, LagCorrelogram


class LagFormer(nn.Module):

    def __init__(self, encoder, lo=-2.0, hi=2.08, n_bins=512, sigma_bins=2.0,
                 lag_channels=16, n_harm=40, comb_width=128, lag_chunk=32,
                 lag_refine=2, lag_fused=True,
                 comb_cnn_width=0, comb_cnn_layers=3, comb_cnn_kp=1,
                 cnn_width=128, cnn_layers=4, dropout=0.1, predict_win=8,
                 global_bias=True, lag_kappa=4.0):
        super().__init__()
        self.encoder = encoder
        self.pool = GammaPool(encoder.n_blocks + 1)
        bw = (hi - lo) / n_bins
        lbw = bw / lag_refine
        n_lag = lag_refine * n_bins + int(round(math.log10(n_harm) / lbw)) + 2
        self.lag = LagCorrelogram(encoder.d_model, lag_channels, lo, lbw, n_lag,
                                  chunk=lag_chunk, kappa=lag_kappa, fused=lag_fused)
        self.comb = HarmonicComb(self.lag.n_out, comb_width, bw, n_bins, n_harm,
                                 refine=lag_refine, cnn_width=comb_cnn_width,
                                 cnn_layers=comb_cnn_layers, cnn_kp=comb_cnn_kp)
        self.r = lag_refine
        in_ch = comb_width + self.lag.n_out
        self.cnn = PeriodAxisCNN(in_ch, cnn_width, bw, cnn_layers, dropout)
        self.hl = HLGauss(lo, hi, n_bins, sigma_bins, win=predict_win)
        self.n_bins = n_bins
        self.global_bias = (GlobalBias(encoder.d_model, n_bins, 256, dropout)
                            if global_bias else None)

    def forward(self, t, mag, err=None, pad_mask=None, logamp=None):
        outs = self.encoder(t, mag, err, hard_mask=None, pad_mask=pad_mask)
        valid = ((~pad_mask).float() if pad_mask is not None
                 else torch.ones(t.shape, device=t.device, dtype=torch.float32))
        z_tok = self.pool.weights(outs, valid)
        lg = self.lag(z_tok, t, valid, mag)
        f = [self.comb(lg), lg[..., :self.r * self.n_bins:self.r]]
        logits = self.cnn(torch.cat(f, dim=1))
        if self.global_bias is not None:
            logits = logits + self.global_bias(self.pool(outs, valid), logamp)
        return logits

    def loss(self, logits, y):
        return self.hl.loss(logits, y)

    def harmonic_loss(self, logits, y, margin=1.0):
        return self.hl.harmonic_loss(logits, y, margin=margin)

    @torch.no_grad()
    def predict(self, logits, mode="local"):
        return self.hl.predict(logits, mode)
