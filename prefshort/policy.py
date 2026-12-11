import os
import time
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .paths import cache_path

MODELS = {
    "qwen05": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen15": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen3b": "Qwen/Qwen2.5-3B-Instruct",
    "smol135": "HuggingFaceTB/SmolLM2-135M-Instruct",
    "smol17": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
}
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
_T0 = time.time()


def autocast():
    if DEVICE in ("cuda", "mps"):
        return torch.autocast(DEVICE, dtype=torch.bfloat16)
    return nullcontext()


def log(*args):
    print(f"[{time.time() - _T0:7.1f}s]", *args, flush=True)


def default_micro_batch():
    if DEVICE == "cuda" and torch.cuda.get_device_properties(0).total_memory > 30e9:
        return 4
    return 2


class Policy:
    def __init__(self, key, seed=0, rank=16, dtype=torch.bfloat16):
        torch.manual_seed(seed)
        self.key, self.name = key, MODELS[key]
        self.tok = AutoTokenizer.from_pretrained(self.name)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        base = AutoModelForCausalLM.from_pretrained(self.name, dtype=dtype)
        base.generation_config.pad_token_id = self.tok.pad_token_id
        cfg = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.0, target_modules=LORA_TARGETS)
        self.model = get_peft_model(base, cfg, autocast_adapter_dtype=True).to(DEVICE)
        self.model.eval()
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self._encoded = {}

    def chat(self, prompt, history=None):
        msgs = (history or []) + [{"role": "user", "content": prompt}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def encode(self, prompt, response):
        key = (prompt, response)
        if key not in self._encoded:
            p = self.chat(prompt)
            prompt_ids = self.tok(p, add_special_tokens=False)["input_ids"]
            eos = "<|im_end|>" if "qwen" in self.key else self.tok.eos_token
            ids = self.tok(p + response + eos, add_special_tokens=False)["input_ids"]
            if ids[:len(prompt_ids)] != prompt_ids:
                ids = prompt_ids + self.tok(response + eos, add_special_tokens=False)["input_ids"]
            self._encoded[key] = (ids, len(ids) - len(prompt_ids))
        return self._encoded[key]

    def _batch(self, seqs):
        n, length = len(seqs), max(len(s) for s, _ in seqs)
        length = -(-length // 64) * 64
        ids = torch.full((n, length), self.tok.pad_token_id)
        att = torch.zeros(n, length, dtype=torch.long)
        mask = torch.zeros(n, length - 1)
        for i, (s, n_resp) in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s)
            att[i, :len(s)] = 1
            mask[i, len(s) - n_resp - 1:len(s) - 1] = 1
        return ids.to(DEVICE), att.to(DEVICE), mask.to(DEVICE).bool()

    @staticmethod
    def _gather(rows, targets, chunk=512):
        return torch.cat([torch.gather(F.log_softmax(rows[i:i + chunk].float(), -1), 1, targets[i:i + chunk, None])[:, 0]
                          for i in range(0, rows.shape[0], chunk)])

    def token_logps(self, seqs):
        ids, att, sel = self._batch(seqs)
        rows = self.model(input_ids=ids, attention_mask=att).logits[:, :-1][sel]
        return self._gather(rows, ids[:, 1:][sel]), sel.nonzero()[:, 0]

    def seq_logps(self, seqs):
        lp, seq = self.token_logps(seqs)
        total = torch.zeros(len(seqs), device=DEVICE, dtype=lp.dtype).index_add(0, seq, lp)
        return total, torch.bincount(seq, minlength=len(seqs)).float()

    def token_kl(self, seqs, chunk=256):
        ids, att, sel = self._batch(seqs)
        targets = ids[:, 1:][sel]
        rows = self.model(input_ids=ids, attention_mask=att).logits[:, :-1][sel]
        with torch.no_grad(), self.model.disable_adapter():
            ref_rows = self.model(input_ids=ids, attention_mask=att).logits[:, :-1][sel]
        lp, lr, kl = [], [], []
        for i in range(0, rows.shape[0], chunk):
            a = F.log_softmax(rows[i:i + chunk].float(), -1)
            with torch.no_grad():
                b = F.log_softmax(ref_rows[i:i + chunk].float(), -1)
            t = targets[i:i + chunk, None]
            lp.append(torch.gather(a, 1, t)[:, 0])
            lr.append(torch.gather(b, 1, t)[:, 0])
            kl.append((b.exp() * (b - a)).sum(-1))
        return torch.cat(lp), torch.cat(lr), torch.cat(kl), sel.nonzero()[:, 0]

    def pair_seqs(self, pairs):
        return [self.encode(p["prompt"], p["chosen"]) for p in pairs] + [self.encode(p["prompt"], p["rejected"]) for p in pairs]

    def pair_logps(self, pairs):
        lp, nt = self.seq_logps(self.pair_seqs(pairs))
        n = len(pairs)
        return lp[:n], lp[n:], nt[:n], nt[n:]

    @torch.no_grad()
    def reference_logps(self, pairs, bs=4):
        out = []
        with self.model.disable_adapter():
            for i in range(0, len(pairs), bs):
                with autocast():
                    c, r, _, _ = self.pair_logps(pairs[i:i + bs])
                out.append(torch.stack([c, r], 1).float().cpu())
        return torch.cat(out)

    def adapter_state(self):
        return {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items() if "lora_" in k}

    def load_adapter(self, state):
        self.model.load_state_dict({k: v.to(DEVICE) for k, v in state.items()}, strict=False)

    def free(self):
        if DEVICE == "mps":
            torch.mps.empty_cache()


def cached_reference(policy, name, pairs):
    path = cache_path(f"{policy.key}_{name}_ref.pt")
    if os.path.exists(path):
        return torch.load(path)
    log(f"reference log-probs for {name}")
    ref = policy.reference_logps(pairs)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    torch.save(ref, tmp)
    os.replace(tmp, path)
    return ref
