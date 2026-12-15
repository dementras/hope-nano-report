"""
HOPE / hope_nano — модель публичного чекпоинта sk16er/hope_nano.

Однофайловая реализация архитектуры, на которой обучен чекпоинт
(44 158 152 параметра): TitansL2 с data-dependent alpha/beta, multi-rate CMS
с периодами [1, 4, 16] и зацикленные позиции по block_size.

Происхождение: код из тренировочного ноутбука "Nano-HOPE (fixed) — Colab
free-tier training notebook" (ссылка в карточке
https://huggingface.co/sk16er/hope_nano), производный от проекта
hope_nano (https://github.com/Sk16er/hope_nano).
MIT License, Copyright (c) 2025 shushank. См. LICENSE.

Отличия от исходного ноутбука: конфиг объединён в этот файл, добавлен
загрузчик load_model() и пояснения на русском; математика не изменена.
"""
from __future__ import annotations

import dataclasses
import math
import sys
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Mapping, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class HOPEConfig:
    """Гиперпараметры публичной модели (значения по умолчанию — из ноутбука)."""

    vocab_size: int = 50257
    n_embd: int = 384
    n_head: int = 6
    n_layer: int = 6
    block_size: int = 256
    dropout: float = 0.1
    bias: bool = False
    chunk_size: int = 64
    cms_update_periods: List[int] = field(default_factory=lambda: [1, 4, 16])

    def __post_init__(self):
        assert self.n_embd % self.n_head == 0


class TitansL2(nn.Module):
    """
    Titans Memory Module with (now data-dependent) L2/Delta Rule update:
        M_t = M_{t-1} (I - alpha_t k_t k_t^T) + beta_t v_t k_t^T
    alpha_t, beta_t are per-token, per-head, predicted from the input.
    """
    def __init__(self, config: HOPEConfig):
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.chunk_size = config.chunk_size

        self.c_q = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.c_k = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.c_v = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

        # Data-dependent forget/write gates: one scalar per head, per token.
        self.alpha_proj = nn.Linear(config.n_embd, self.n_head, bias=True)
        self.beta_proj = nn.Linear(config.n_embd, self.n_head, bias=True)
        # Start near a mild, stable default (sigmoid(-2)*0.5 ~= 0.06) so training
        # doesn't start out with a violently unstable memory.
        nn.init.zeros_(self.alpha_proj.weight)
        nn.init.constant_(self.alpha_proj.bias, -2.0)
        nn.init.zeros_(self.beta_proj.weight)
        nn.init.constant_(self.beta_proj.bias, -2.0)

    def _gates(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (B, T, C) -> alpha, beta: (B, H, T, 1), bounded to [0, 0.5]
        alpha = torch.sigmoid(self.alpha_proj(x)) * 0.5   # (B, T, H)
        beta = torch.sigmoid(self.beta_proj(x)) * 0.5      # (B, T, H)
        alpha = alpha.transpose(1, 2).unsqueeze(-1)         # (B, H, T, 1)
        beta = beta.transpose(1, 2).unsqueeze(-1)           # (B, H, T, 1)
        return alpha, beta

    def forward(self, x: torch.Tensor, state: Optional[torch.Tensor] = None):
        B, T, C = x.size()
        alpha, beta = self._gates(x)  # (B, H, T, 1)

        q = self.c_q(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.c_k(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.c_v(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = F.normalize(k, dim=-1)

        if T == 1:
            # True single-token recurrent step (used only by generate()).
            if state is None:
                state = torch.zeros(B, self.n_head, self.head_dim, self.head_dim, device=x.device, dtype=q.dtype)
            return self.forward_inference(q, k, v, alpha, beta, state)
        else:
            # Any multi-token pass (training OR prefill) uses the correct
            # sequential-scan-equivalent chunkwise algorithm, seeded with the
            # carried-in state (zeros if None).
            return self.forward_train_chunkwise(q, k, v, alpha, beta, state)

    def forward_inference(self, q, k, v, alpha, beta, state):
        # q,k,v: (B, H, 1, D); alpha,beta: (B, H, 1, 1); state: (B, H, D, D)
        y = torch.matmul(q, state.transpose(-1, -2))

        k_t = k.transpose(-1, -2)  # (B, H, D, 1)
        v_t = v.transpose(-1, -2)  # (B, H, D, 1)

        Mk = torch.matmul(state, k_t)
        forget_term = torch.matmul(Mk, k)
        write_term = torch.matmul(v_t, k)

        new_state = state - alpha * forget_term + beta * write_term

        B, H, T, D = y.shape
        y = y.transpose(1, 2).contiguous().view(B, T, self.n_embd)
        y = self.c_proj(y)
        return y, new_state

    def forward_train_chunkwise(self, q, k, v, alpha, beta, init_state: Optional[torch.Tensor] = None):
        B, H, T, D = q.shape
        chunk_size = self.chunk_size

        pad_len = (chunk_size - T % chunk_size) % chunk_size
        if pad_len:
            q = F.pad(q, (0, 0, 0, pad_len))
            k = F.pad(k, (0, 0, 0, pad_len))
            v = F.pad(v, (0, 0, 0, pad_len))
            alpha = F.pad(alpha, (0, 0, 0, pad_len))
            beta = F.pad(beta, (0, 0, 0, pad_len))
        T_padded = T + pad_len
        num_chunks = T_padded // chunk_size

        q_chunks = q.view(B, H, num_chunks, chunk_size, D)
        k_chunks = k.view(B, H, num_chunks, chunk_size, D)
        v_chunks = v.view(B, H, num_chunks, chunk_size, D)
        a_chunks = alpha.view(B, H, num_chunks, chunk_size, 1)
        b_chunks = beta.view(B, H, num_chunks, chunk_size, 1)

        A_chunks, B_chunks = self._compute_chunk_operators(k_chunks, v_chunks, a_chunks, b_chunks)

        if init_state is None:
            init_state = torch.zeros(B, H, D, D, device=q.device, dtype=q.dtype)

        M_starts = [init_state]
        curr_M = init_state
        for i in range(num_chunks):
            A = A_chunks[:, :, i]
            B_op = B_chunks[:, :, i]
            curr_M = torch.matmul(curr_M, A) + B_op
            M_starts.append(curr_M)

        M_starts_tensor = torch.stack(M_starts[:-1], dim=2)

        y_chunks = self._process_chunks(q_chunks, k_chunks, v_chunks, a_chunks, b_chunks, M_starts_tensor)

        y = y_chunks.view(B, H, T_padded, D)
        if T != T_padded:
            y = y[:, :, :T, :]

        y = y.transpose(1, 2).contiguous().view(B, T, self.n_embd)
        return self.c_proj(y), M_starts[-1]

    def _compute_chunk_operators(self, k_chunks, v_chunks, a_chunks, b_chunks):
        B, H, num_chunks, chunk_size, D = k_chunks.shape
        k_flat = k_chunks.reshape(-1, chunk_size, D)
        v_flat = v_chunks.reshape(-1, chunk_size, D)
        a_flat = a_chunks.reshape(-1, chunk_size, 1)
        b_flat = b_chunks.reshape(-1, chunk_size, 1)

        BT = k_flat.size(0)
        A = torch.eye(D, device=k_chunks.device, dtype=k_chunks.dtype).unsqueeze(0).expand(BT, D, D).clone()
        B_op = torch.zeros_like(A)

        for t in range(chunk_size):
            kt = k_flat[:, t, :].unsqueeze(2)   # (BT, D, 1)
            vt = v_flat[:, t, :].unsqueeze(2)   # (BT, D, 1)
            at = a_flat[:, t, :].unsqueeze(2)   # (BT, 1, 1)
            bt = b_flat[:, t, :].unsqueeze(2)   # (BT, 1, 1)
            kt_T = kt.transpose(1, 2)

            Ak = torch.matmul(A, kt)
            A = A - at * torch.matmul(Ak, kt_T)

            Bk = torch.matmul(B_op, kt)
            B_op = B_op - at * torch.matmul(Bk, kt_T) + bt * torch.matmul(vt, kt_T)

        A = A.view(B, H, num_chunks, D, D)
        B_op = B_op.view(B, H, num_chunks, D, D)
        return A, B_op

    def _process_chunks(self, q_chunks, k_chunks, v_chunks, a_chunks, b_chunks, M_starts):
        B, H, num_chunks, chunk_size, D = q_chunks.shape
        q_flat = q_chunks.reshape(-1, chunk_size, D)
        k_flat = k_chunks.reshape(-1, chunk_size, D)
        v_flat = v_chunks.reshape(-1, chunk_size, D)
        a_flat = a_chunks.reshape(-1, chunk_size, 1)
        b_flat = b_chunks.reshape(-1, chunk_size, 1)
        M_curr = M_starts.reshape(-1, D, D).clone()

        ys = []
        for t in range(chunk_size):
            qt = q_flat[:, t, :].unsqueeze(2)
            kt = k_flat[:, t, :].unsqueeze(2)
            vt = v_flat[:, t, :].unsqueeze(2)
            at = a_flat[:, t, :].unsqueeze(2)
            bt = b_flat[:, t, :].unsqueeze(2)

            yt = torch.matmul(qt.transpose(1, 2), M_curr.transpose(1, 2))
            ys.append(yt)

            kt_T = kt.transpose(1, 2)
            Mk = torch.matmul(M_curr, kt)
            forget = torch.matmul(Mk, kt_T)
            write = torch.matmul(vt, kt_T)
            M_curr = M_curr - at * forget + bt * write

        y = torch.cat(ys, dim=1)  # (BT, chunk_size, D)
        y = y.view(B, H, num_chunks, chunk_size, D)
        return y


class CMSBlock(nn.Module):
    """
    One rate of the Continuum Memory System: an MLP that only *refreshes*
    its output every `period` tokens (at global positions where
    pos % period == 0); between refreshes it holds the last computed value.
    This is causal (never looks at future tokens, unlike window pooling)
    and gives identical results whether a sequence is processed in one
    chunked call or one token at a time, as long as the `carry` (the last
    held value) is threaded through — same contract as the Titans state.
    period=1 always refreshes, i.e. reduces to a standard per-token MLP.
    """
    def __init__(self, config: HOPEConfig, period: int = 1):
        super().__init__()
        self.period = period
        self.net = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias),
            nn.GELU(),
            nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor, pos_offset: int, carry: Optional[torch.Tensor]):
        B, T, C = x.shape
        P = self.period
        mlp_out = self.net(x)  # (B, T, C)

        if P <= 1:
            return mlp_out, mlp_out[:, -1, :]

        device = x.device
        positions = torch.arange(pos_offset, pos_offset + T, device=device)
        refresh_mask = (positions % P == 0)  # (T,)

        idx = torch.arange(T, device=device)
        refresh_idx = torch.where(refresh_mask, idx, torch.full_like(idx, -1))
        running_idx = torch.cummax(refresh_idx, dim=0).values  # last refresh <= i, or -1

        if carry is None:
            carry = torch.zeros(B, C, device=device, dtype=x.dtype)

        has_refresh = (running_idx >= 0).view(1, T, 1)
        gathered = mlp_out[:, running_idx.clamp(min=0), :]
        out = torch.where(has_refresh, gathered, carry.unsqueeze(1).expand(B, T, C))

        new_carry = out[:, -1, :]
        return out, new_carry


class MultiRateCMS(nn.Module):
    """Sum of CMSBlocks at increasing periods (config.cms_update_periods),
    each operating causally at its own refresh rate."""
    def __init__(self, config: HOPEConfig):
        super().__init__()
        self.blocks = nn.ModuleList([CMSBlock(config, period=p) for p in config.cms_update_periods])

    def forward(self, x: torch.Tensor, pos_offset: int, carries: List[Optional[torch.Tensor]]):
        total = 0
        new_carries = []
        for block, carry in zip(self.blocks, carries):
            out, new_carry = block(x, pos_offset, carry)
            total = total + out
            new_carries.append(new_carry)
        return total, new_carries


class HOPEBlock(nn.Module):
    def __init__(self, config: HOPEConfig, layer_idx: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.titans = TitansL2(config)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.cms = MultiRateCMS(config)

    def forward(self, x, pos_offset: int = 0, state=None):
        # state = (titans_state, [cms_carry_per_period]) or None
        titans_state = state[0] if state is not None else None
        cms_carries = state[1] if state is not None else [None] * len(self.cms.blocks)

        res, new_titans_state = self.titans(self.ln1(x), titans_state)
        x = x + res

        cms_out, new_cms_carries = self.cms(self.ln2(x), pos_offset, cms_carries)
        x = x + cms_out

        return x, (new_titans_state, new_cms_carries)


class HOPE(nn.Module):
    def __init__(self, config: HOPEConfig):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            wpe=nn.Embedding(config.block_size, config.n_embd),
            drop=nn.Dropout(config.dropout),
            h=nn.ModuleList([HOPEBlock(config, i) for i in range(config.n_layer)]),
            ln_f=nn.LayerNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def get_num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None, states=None, pos_offset=0):
        device = idx.device
        b, t = idx.size()
        # Единственное отличие от исходного ноутбука: позиции зацикливаются по
        # block_size, как в текущей модели. Без этого stateful-прогон длинного
        # текста и длинная генерация падали бы с IndexError в wpe.
        pos = torch.arange(pos_offset, pos_offset + t, dtype=torch.long, device=device) % self.config.block_size

        tok_emb = self.transformer.wte(idx)
        pos_emb = self.transformer.wpe(pos)
        x = self.transformer.drop(tok_emb + pos_emb)

        new_states = []
        for i, block in enumerate(self.transformer.h):
            block_state = states[i] if states is not None else None
            x, new_block_state = block(x, pos_offset=pos_offset, state=block_state)
            new_states.append(new_block_state)

        x = self.transformer.ln_f(x)

        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1)
        else:
            logits = self.lm_head(x[:, [-1], :])
            loss = None

        return logits, loss, new_states

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        logits, _, states = self(idx, pos_offset=0)

        logits = logits[:, -1, :] / temperature
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float('Inf')
        probs = F.softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)
        out = torch.cat((idx, idx_next), dim=1)

        current_pos = idx.size(1)
        for _ in range(max_new_tokens - 1):
            logits, _, states = self(idx_next, states=states, pos_offset=current_pos)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            out = torch.cat((out, idx_next), dim=1)
            current_pos += 1

        return out


_PREFIXES = ("module.", "_orig_mod.")


def _strip_prefixes(state_dict: Mapping[str, Any]) -> dict:
    cleaned = {}
    for key, value in state_dict.items():
        while True:
            for prefix in _PREFIXES:
                if key.startswith(prefix):
                    key = key[len(prefix):]
                    break
            else:
                break
        cleaned[key] = value
    return cleaned


@contextmanager
def _config_module_alias():
    """Позволяет unpickle-ить ``config.HOPEConfig`` из старого чекпоинта."""
    previous = sys.modules.get("config")
    sys.modules["config"] = sys.modules[__name__]
    try:
        yield
    finally:
        if previous is None:
            sys.modules.pop("config", None)
        else:
            sys.modules["config"] = previous


def _checkpoint_config(raw: Any) -> HOPEConfig:
    if raw is None:
        return HOPEConfig()
    if isinstance(raw, HOPEConfig):
        return raw
    if isinstance(raw, Mapping):
        values = dict(raw)
    elif dataclasses.is_dataclass(raw):
        values = dataclasses.asdict(raw)
    else:
        values = vars(raw)
    fields = HOPEConfig.__dataclass_fields__
    return HOPEConfig(**{k: v for k, v in values.items() if k in fields})


def load_model(path: str | Path, device: str = "cpu"):
    """Загружает публичный чекпоинт ``hope_latest.pt``.

    Возвращает ``(model, config, checkpoint)``. Модель переводится в ``eval()``.
    Файл можно взять на https://huggingface.co/sk16er/hope_nano.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Чекпоинт не найден: {path}")
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except Exception:
        warnings.warn(
            f"Чекпоинт {path} загружается с weights_only=False: внутри pickle-"
            "dataclass конфига. Используйте только доверенные файлы.",
            RuntimeWarning,
            stacklevel=2,
        )
        with _config_module_alias():
            checkpoint = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(checkpoint, Mapping) or "model" not in checkpoint:
        raise ValueError(f"В чекпоинте нет ключа 'model': {path}")
    state_dict = _strip_prefixes(checkpoint["model"])
    if not any(".cms.blocks." in key for key in state_dict):
        raise ValueError(
            "Файл не похож на публичный чекпоинт hope_nano (legacy CMS)."
        )
    config = _checkpoint_config(checkpoint.get("config"))
    model = HOPE(config)
    model.load_state_dict(state_dict)
    model = model.to(device).eval()
    return model, config, checkpoint
