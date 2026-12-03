"""Vision encoder + projector + Barbet decoder."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .encoder import CTCHead, EncoderConfig, VisionEncoder, grid_valid_mask
from .tasks import PROMPTS

IGNORE = -100


def load_barbet(folder, dtype=torch.float32):
    """Load Barbet for training: FP32 master weights (run under BF16 autocast)."""
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(str(folder), trust_remote_code=True, local_files_only=True,
                                                 dtype=dtype)
    return model


def load_tokenizer(folder):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(Path(folder) / "tokenizer.json"))


class Projector(nn.Module):
    """2x2 merge of stride-16 features -> LLM embedding space, plus a row separator.

    The output is RMS-normalised and scaled by a learnable gain that starts at the
    RMS of Barbet's token embeddings, so visual tokens enter the LLM at the same
    magnitude as text tokens from step 0.
    """

    def __init__(self, enc_dim, llm_dim, target_rms):
        super().__init__()
        self.fc1 = nn.Linear(enc_dim * 4, llm_dim)
        self.fc2 = nn.Linear(llm_dim, llm_dim)
        self.gain = nn.Parameter(torch.tensor(float(target_rms)))
        self.row_sep = nn.Parameter(torch.randn(llm_dim) * target_rms)

    def forward(self, feats):
        b, gh, gw, d = feats.shape                       # gh, gw are even (image sides are multiples of 32)
        x = feats.view(b, gh // 2, 2, gw // 2, 2, d).permute(0, 1, 3, 2, 4, 5).reshape(b, gh // 2, gw // 2, 4 * d)
        x = self.fc2(F.gelu(self.fc1(x)))
        x = x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(x.dtype)
        return x * self.gain


class SikaDeerOCR(nn.Module):
    def __init__(self, llm, tokenizer, enc_cfg: EncoderConfig | None = None, ctc_vocab: int | None = None, ctc_opts=None):
        super().__init__()
        self.llm = llm
        self.tok = tokenizer
        self.encoder = VisionEncoder(enc_cfg)
        emb = llm.get_input_embeddings().weight
        rms = float(emb[:100000].detach().float().pow(2).mean(-1).sqrt().mean())
        self.projector = Projector(self.encoder.cfg.dim, emb.shape[1], rms)
        self.ctc = CTCHead(self.encoder.cfg.dim, ctc_vocab, **(ctc_opts or {})) if ctc_vocab else None
        tid = tokenizer.token_to_id
        self.ids = {k: tid(v) for k, v in dict(bos="<s>", eos="</s>", user="<|user_channel|>",
                                               asst="<|assistant_channel|>", img0="<|image_start|>",
                                               img1="<|image_end|>").items()}
        assert all(v is not None for v in self.ids.values()), self.ids
        self._prompt_ids = {t: tokenizer.encode(p + "\n", add_special_tokens=False).ids for t, p in PROMPTS.items()}

    # ---- vision -----------------------------------------------------------
    def image_tokens(self, images, sizes):
        """-> feats (B,gh,gw,D) and a list of per-sample (n_i, llm_dim) visual token sequences."""
        feats = self.encoder(images, sizes)
        proj = self.projector(feats)
        out = []
        for i in range(images.shape[0]):
            th = (int(sizes[i, 0]) + 31) // 32
            tw = (int(sizes[i, 1]) + 31) // 32
            g = proj[i, :th, :tw]
            sep = self.projector.row_sep.to(g.dtype)[None, None].expand(th, 1, -1)
            out.append(torch.cat([g, sep], 1).reshape(th * (tw + 1), -1))
        return feats, out

    def prompt_ids(self, task):
        """task: one of the fixed task names (tasks.PROMPTS) or any free-form instruction."""
        ids = self._prompt_ids.get(task)
        return ids if ids is not None else self.tok.encode(task + "\n", add_special_tokens=False).ids

    # ---- sequence assembly --------------------------------------------------
    def _embed(self, ids):
        return self.llm.get_input_embeddings()(torch.as_tensor(ids, device=self.projector.gain.device))

    def build_inputs(self, vis, tasks, targets=None, max_target_tokens=2048):
        """<s><|user_channel|><|image_start|> VIS <|image_end|> PROMPT \n <|assistant_channel|> TARGET </s>"""
        I = self.ids
        seqs, labels = [], []
        for i, v in enumerate(vis):
            head = self._embed([I["bos"], I["user"], I["img0"]])
            mid_ids = [I["img1"]] + self.prompt_ids(tasks[i]) + [I["asst"]]
            parts, lab = [head, v.to(head.dtype), self._embed(mid_ids)], [IGNORE] * (3 + v.shape[0] + len(mid_ids))
            if targets is not None:
                t = self.tok.encode(targets[i], add_special_tokens=False).ids[:max_target_tokens] + [I["eos"]]
                parts.append(self._embed(t))
                lab += t
            seqs.append(torch.cat(parts))
            labels.append(torch.tensor(lab))
        n = max(s.shape[0] for s in seqs)
        x = torch.stack([F.pad(s, (0, 0, 0, n - s.shape[0])) for s in seqs])      # right padding only
        y = torch.stack([F.pad(l, (0, n - l.shape[0]), value=IGNORE) for l in labels]).to(x.device)
        return x, y

    def forward(self, images, sizes, tasks, targets, ctc=None):
        """ctc: optional dict(index, labels, label_lens, vertical) for the auxiliary line loss."""
        feats, vis = self.image_tokens(images, sizes)
        x, y = self.build_inputs(vis, tasks, targets)
        out = {"loss_lm": self.llm(inputs_embeds=x, labels=y, use_cache=False).loss}
        if ctc is not None and self.ctc is not None and len(ctc["index"]):
            out["loss_ctc"] = self.ctc_loss(feats[ctc["index"]], sizes[ctc["index"]], ctc)
        elif self.ctc is not None:           # keep every parameter in the graph (DDP requires it)
            out["loss_ctc"] = sum(p.sum() for p in self.ctc.parameters()) * 0.0
        return out

    def ctc_loss(self, feats, sizes, ctc):
        logp, lens, sl = self.ctc(feats, sizes, ctc["vertical"], slots=True)
        n = ctc["label_lens"].clamp_min(1)
        loss = (F.ctc_loss(logp, ctc["labels"], lens, ctc["label_lens"], blank=0, reduction="none", zero_infinity=True) / n).mean()
        if sl is not None:                   # Cangjie components: one CTC per code position, same length as the text
            tgt = self.ctc.cj[ctc["labels"]]
            aux = sum((F.ctc_loss(sl[:, :, j], tgt[..., j], lens, ctc["label_lens"], blank=0, reduction="none",
                                  zero_infinity=True) / n).mean() for j in range(tgt.shape[-1]))
            loss = loss + self.ctc.cj_weight * aux / tgt.shape[-1]
        return loss

    # ---- inference ----------------------------------------------------------
    @torch.no_grad()
    def generate(self, images, sizes, tasks, max_new_tokens=1024, caps=None, guard=True, return_info=False):
        """Greedy decoding. Samples in a batch must give equal prefix lengths
        (same token grid and task), because the decoder cannot be left-padded.

        caps: per-sample token limits (see infer.token_budget), so a page cannot produce more text than
        it has room for. guard: stop a sample whose tail repeats (degenerate loop) and cut the repeats off.
        return_info: also return per-sample dict(stop='eos'|'cap'|'loop', tokens, probs).
        """
        plen = [len(self.prompt_ids(t)) for t in tasks]
        if len(set(plen)) > 1:                               # instructions of different lengths: decode per length
            texts, infos = [None] * len(tasks), [None] * len(tasks)
            for n in sorted(set(plen)):
                ks = [k for k, m in enumerate(plen) if m == n]
                t, f = self.generate(images[ks], sizes[ks], [tasks[k] for k in ks], max_new_tokens,
                                     [caps[k] for k in ks] if caps is not None else None, guard, True)
                for k, a, c in zip(ks, t, f):
                    texts[k], infos[k] = a, c
            return (texts, infos) if return_info else texts
        _, vis = self.image_tokens(images, sizes)
        x, _ = self.build_inputs(vis, tasks)
        assert len({v.shape[0] for v in vis}) == 1, "group by grid shape"
        b = x.shape[0]
        caps = [min(max_new_tokens, c) for c in caps] if caps is not None else [max_new_tokens] * b
        stop = [None] * b
        outs, probs = [[] for _ in range(b)], [[] for _ in range(b)]
        o = self.llm.model(inputs_embeds=x, use_cache=True, return_dict=True)
        for _ in range(max(caps)):
            p, nxt = self.llm.lm_head(o.last_hidden_state[:, -1]).float().softmax(-1).max(-1)
            for i in range(b):
                if stop[i] is not None:
                    continue
                t = int(nxt[i])
                if t == self.ids["eos"]:
                    stop[i] = "eos"; continue
                outs[i].append(t); probs[i].append(float(p[i]))
                cut = find_loop(outs[i]) if guard and len(outs[i]) % 8 == 0 else 0
                if cut:
                    del outs[i][-cut:], probs[i][-cut:]
                    stop[i] = "loop"
                elif len(outs[i]) >= caps[i]:
                    stop[i] = "cap"
            if all(st is not None for st in stop):
                break
            o = self.llm.model(input_ids=nxt[:, None], past_key_values=o.past_key_values, use_cache=True,
                               return_dict=True)
        texts = [self.tok.decode(seq, skip_special_tokens=True) for seq in outs]
        if return_info:
            return texts, [dict(stop=st or "cap", tokens=seq, probs=pr) for st, seq, pr in zip(stop, outs, probs)]
        return texts


def find_loop(seq, min_span=24, min_reps=4, max_period=48):
    """If the tail of seq is one block repeated (>= min_reps times, covering >= min_span tokens),
    return how many trailing tokens to drop so that a single copy of the block remains; else 0."""
    n = len(seq)
    for period in range(1, min(max_period, n // min_reps) + 1):
        reps = max(min_reps, -(-min_span // period))
        if n < reps * period:
            continue
        block = seq[n - period:]
        k = 1
        while n - (k + 1) * period >= 0 and seq[n - (k + 1) * period:n - k * period] == block:
            k += 1
        if k >= reps:
            return (k - 1) * period
    return 0


def ctc_decode(logp, lens, itos):
    """Greedy CTC with a confidence per output character (probability of its best frame).
    logp (T,B,V) -> list of (text, [conf])."""
    p, best = logp.float().exp().max(-1)
    p, best = p.transpose(0, 1).tolist(), best.transpose(0, 1).tolist()
    out = []
    for seq, pr, n in zip(best, p, lens.tolist()):
        prev, chars, conf = 0, [], []
        for t, q in zip(seq[:n], pr[:n]):
            if t != 0 and t != prev:
                chars.append(itos[t]); conf.append(q)
            elif t != 0 and conf:
                conf[-1] = max(conf[-1], q)
            prev = t
        out.append(("".join(chars), conf))
    return out


def ctc_greedy(logp, lens, itos):
    """logp (T,B,V) -> list of strings."""
    best = logp.argmax(-1).transpose(0, 1).tolist()
    out = []
    for seq, n in zip(best, lens.tolist()):
        prev, chars = 0, []
        for t in seq[:n]:
            if t != prev and t != 0:
                chars.append(itos[t])
            prev = t
        out.append("".join(chars))
    return out


TwOCR = SikaDeerOCR  # earlier name of the class; the weight names do not depend on it
