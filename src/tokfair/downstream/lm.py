"""Downstream evidence: does lower fertility actually produce a better model?

Why this is not optional
------------------------
Fertility is a compression statistic. A tokenizer could compress well and still
be bad for language modelling — that is precisely the concern Rényi efficiency
was introduced to capture. So "my tokenizer emits fewer tokens" is not by itself
a quality claim, and a project that stops at fertility has not finished its
argument.

The two methodological traps
----------------------------
**1. Perplexity per token is meaningless across tokenizers.** A tokenizer that
splits text into more, smaller pieces gets a lower per-token perplexity for free
— each piece is easier to predict. Comparing per-token perplexity across
tokenizers systematically rewards *worse* tokenizers. Every number here is
therefore **bits per byte**:

    BPB = (sum of negative log-likelihood in nats / ln 2) / total UTF-8 bytes

The denominator is a property of the text, not of the tokenizer, so BPB is
directly comparable across vocabularies. Lower is better.

**2. "Equal budget" is ambiguous, and the two readings say different things.**
We run both, because reporting only one is how this comparison gets rigged:

``equal_tokens``
    Same number of training tokens for every tokenizer — equal *compute*, since
    cost scales per token. A tokenizer with lower fertility therefore sees more
    text for the same money. This measures the practical benefit and is the
    setting that reflects a real training budget.

``equal_bytes``
    Same number of training *bytes* — equal information. This isolates
    representation quality from the data-volume advantage, and is the harder,
    more conservative test.

If a tokenizer wins under ``equal_bytes`` too, the gain is not merely "it saw
more data".

Scale
-----
Deliberately small (a few million parameters, minutes per run on a 4 GB GPU).
The claim being tested is *relative* — condition A versus condition B under
identical settings — not an absolute quality number, and relative tokenizer
effects are visible at small scale. Conclusions are stated as such.
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

__all__ = ["LMConfig", "LMResult", "train_and_eval", "bits_per_byte"]


@dataclass(frozen=True)
class LMConfig:
    """Everything that determines a downstream run."""

    tokenizer: str
    budget: str = "equal_tokens"  # "equal_tokens" | "equal_bytes"

    # Architecture — small on purpose; see module docstring.
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    block_size: int = 256
    dropout: float = 0.0

    # Optimisation
    batch_size: int = 24
    max_steps: int = 2000
    lr: float = 3e-4
    warmup_steps: int = 100
    grad_clip: float = 1.0
    seed: int = 20240817

    # Data budget. Exactly one is honoured, per `budget`.
    train_tokens: int = 6_000_000
    train_bytes: int = 24_000_000
    eval_bytes: int = 1_000_000

    device: str = "auto"

    def resolved_device(self) -> str:
        if self.device != "auto":
            return self.device
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class LMResult:
    config: LMConfig
    n_params: int
    n_vocab: int

    train_seconds: float
    steps: int
    tokens_seen: int
    bytes_seen: int

    eval_nll_nats: float
    eval_tokens: int
    eval_bytes: int

    tokens_per_second: float
    history: list[dict] = field(default_factory=list)

    @property
    def bits_per_byte(self) -> float:
        """The comparable quality metric. Lower is better."""
        return self.eval_nll_nats / math.log(2) / self.eval_bytes

    @property
    def perplexity_per_token(self) -> float:
        """Reported ONLY for reference. Not comparable across tokenizers.

        Included because readers expect to see it, and omitting it invites the
        assumption that it was hidden. It is always printed beside a warning.
        """
        return math.exp(self.eval_nll_nats / max(1, self.eval_tokens))

    def summary(self) -> dict:
        return {
            "tokenizer": self.config.tokenizer,
            "budget": self.config.budget,
            "n_params": self.n_params,
            "n_vocab": self.n_vocab,
            "bits_per_byte": round(self.bits_per_byte, 4),
            "ppl_per_token_NOT_COMPARABLE": round(self.perplexity_per_token, 2),
            "tokens_seen": self.tokens_seen,
            "bytes_seen": self.bytes_seen,
            "train_seconds": round(self.train_seconds, 1),
            "tokens_per_second": round(self.tokens_per_second, 1),
        }


def bits_per_byte(nll_nats: float, n_bytes: int) -> float:
    """Convert summed negative log-likelihood in nats to bits per byte."""
    if n_bytes <= 0:
        return float("nan")
    return nll_nats / math.log(2) / n_bytes


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------

def _build_model(cfg: LMConfig, n_vocab: int):
    """A small decoder-only transformer.

    Written out rather than imported so the architecture is visible and pinned:
    the comparison is only valid if every condition trains the identical model,
    and a library default silently changing would invalidate a whole run.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class CausalSelfAttention(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            assert cfg.n_embd % cfg.n_head == 0
            self.n_head = cfg.n_head
            self.attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
            self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
            self.drop = nn.Dropout(cfg.dropout)

        def forward(self, x):
            B, T, C = x.shape
            q, k, v = self.attn(x).split(C, dim=2)
            q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
            k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
            v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                               dropout_p=cfg.dropout if self.training else 0.0)
            y = y.transpose(1, 2).contiguous().view(B, T, C)
            return self.drop(self.proj(y))

    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln1 = nn.LayerNorm(cfg.n_embd)
            self.attn = CausalSelfAttention()
            self.ln2 = nn.LayerNorm(cfg.n_embd)
            self.mlp = nn.Sequential(
                nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=False),
                nn.GELU(),
                nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=False),
                nn.Dropout(cfg.dropout),
            )

        def forward(self, x):
            x = x + self.attn(self.ln1(x))
            return x + self.mlp(self.ln2(x))

    class TinyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tok_emb = nn.Embedding(n_vocab, cfg.n_embd)
            self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
            self.blocks = nn.ModuleList([Block() for _ in range(cfg.n_layer)])
            self.ln_f = nn.LayerNorm(cfg.n_embd)
            self.head = nn.Linear(cfg.n_embd, n_vocab, bias=False)
            self.head.weight = self.tok_emb.weight  # tied

        def forward(self, idx, targets=None):
            B, T = idx.shape
            pos = torch.arange(T, device=idx.device)
            x = self.tok_emb(idx) + self.pos_emb(pos)
            for b in self.blocks:
                x = b(x)
            logits = self.head(self.ln_f(x))
            if targets is None:
                return logits, None
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.reshape(-1), reduction="mean"
            )
            return logits, loss

    return TinyLM()


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def _encode_corpus(text_paths: dict[str, Path], tok, cfg: LMConfig) -> tuple[list[int], int]:
    """Encode training text under one tokenizer, honouring the budget.

    Returns ``(token_ids, bytes_consumed)``. Under ``equal_bytes`` we read a
    fixed number of bytes and let the token count fall where it may; under
    ``equal_tokens`` we read until the token target is met and record how many
    bytes that took. The recorded byte count is what makes the two settings
    interpretable side by side.
    """
    ids: list[int] = []
    n_bytes = 0
    want_tokens = cfg.budget == "equal_tokens"

    # Round-robin across languages so the budget is not exhausted by whichever
    # language happens to sort first.
    handles = {lg: p.open(encoding="utf-8") for lg, p in text_paths.items() if p.exists()}
    exhausted: set[str] = set()

    while handles and len(exhausted) < len(handles):
        for lg, fh in handles.items():
            if lg in exhausted:
                continue
            line = fh.readline()
            if not line:
                exhausted.add(lg)
                continue
            ids.extend(tok.encode(line))
            n_bytes += len(line.encode("utf-8"))
            if want_tokens and len(ids) >= cfg.train_tokens:
                break
            if not want_tokens and n_bytes >= cfg.train_bytes:
                break
        if want_tokens and len(ids) >= cfg.train_tokens:
            break
        if not want_tokens and n_bytes >= cfg.train_bytes:
            break

    for fh in handles.values():
        fh.close()

    if want_tokens:
        ids = ids[: cfg.train_tokens]
    return ids, n_bytes


def train_and_eval(
    cfg: LMConfig,
    train_paths: dict[str, Path],
    eval_texts: list[str],
    *,
    progress: bool = True,
) -> LMResult:
    """Train one small LM and evaluate it in bits per byte on held-out text."""
    import torch

    from tokfair.tokenizers import get_tokenizer

    torch.manual_seed(cfg.seed)
    device = cfg.resolved_device()
    tok = get_tokenizer(cfg.tokenizer)

    train_ids, bytes_seen = _encode_corpus(train_paths, tok, cfg)
    if len(train_ids) < cfg.block_size * 4:
        raise RuntimeError(
            f"{cfg.tokenizer}: only {len(train_ids)} training tokens; need more text"
        )

    data = torch.tensor(train_ids, dtype=torch.long)
    model = _build_model(cfg, tok.n_vocab).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.1,
                            betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg.lr, total_steps=cfg.max_steps,
        pct_start=cfg.warmup_steps / cfg.max_steps, anneal_strategy="cos",
    )

    gen = torch.Generator().manual_seed(cfg.seed)

    def batch():
        ix = torch.randint(len(data) - cfg.block_size - 1, (cfg.batch_size,), generator=gen)
        x = torch.stack([data[i:i + cfg.block_size] for i in ix])
        y = torch.stack([data[i + 1:i + 1 + cfg.block_size] for i in ix])
        return x.to(device), y.to(device)

    model.train()
    history = []
    t0 = time.time()
    for step in range(cfg.max_steps):
        x, y = batch()
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        sched.step()
        if progress and (step % max(1, cfg.max_steps // 10) == 0 or step == cfg.max_steps - 1):
            history.append({"step": step, "loss": float(loss.item())})
            log.info("%s [%s] step %d/%d loss %.4f", cfg.tokenizer, cfg.budget,
                     step, cfg.max_steps, loss.item())
    train_seconds = time.time() - t0
    tokens_seen = cfg.max_steps * cfg.batch_size * cfg.block_size

    # -- evaluation: summed NLL over held-out text, in bits per byte ---------
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    total_bytes = 0
    with torch.no_grad():
        for text in eval_texts:
            ids = tok.encode(text)
            if len(ids) < 2:
                continue
            total_bytes += len(text.encode("utf-8"))
            # Chunked to block_size; the first token of each chunk has no
            # context and is excluded from the NLL, so all tokenizers are scored
            # on genuinely predicted tokens only.
            for i in range(0, len(ids) - 1, cfg.block_size):
                chunk = ids[i:i + cfg.block_size + 1]
                if len(chunk) < 2:
                    continue
                x = torch.tensor([chunk[:-1]], dtype=torch.long, device=device)
                y = torch.tensor([chunk[1:]], dtype=torch.long, device=device)
                _, loss = model(x, y)
                n = y.numel()
                total_nll += float(loss.item()) * n
                total_tokens += n

    return LMResult(
        config=cfg, n_params=n_params, n_vocab=tok.n_vocab,
        train_seconds=train_seconds, steps=cfg.max_steps,
        tokens_seen=tokens_seen, bytes_seen=bytes_seen,
        eval_nll_nats=total_nll, eval_tokens=total_tokens, eval_bytes=total_bytes,
        tokens_per_second=tokens_seen / train_seconds if train_seconds else 0.0,
        history=history,
    )


def save_results(results: list[LMResult], out: Path) -> Path:
    """Write results, never clobbering an earlier run.

    A fixed output path silently destroyed a completed 4-run result when a
    follow-up replication was launched. Training runs cost tens of minutes and
    are not cheaply reproducible, so the filename now carries the conditions it
    covers, and an existing file is suffixed rather than overwritten.
    """
    if results:
        seeds = sorted({r.config.seed for r in results})
        budgets = sorted({r.config.budget for r in results})
        stem = f"{out.stem}-{'_'.join(budgets)}-seeds{'_'.join(str(s) for s in seeds)}"
        out = out.with_name(f"{stem}{out.suffix}")

    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        i = 2
        while out.with_name(f"{out.stem}-{i}{out.suffix}").exists():
            i += 1
        out = out.with_name(f"{out.stem}-{i}{out.suffix}")

    out.write_text(
        json.dumps(
            [{"summary": r.summary(), "config": asdict(r.config), "history": r.history}
             for r in results],
            indent=2,
        ),
        encoding="utf-8",
    )
    return out
