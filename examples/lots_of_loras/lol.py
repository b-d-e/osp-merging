"""Public LoRA setting of the paper: Mistral-7B-Instruct-v0.2 with Lots-of-LoRAs adapters.

Adapters (Gabrielsson et al., "Compress then Serve", 2025): rank 16, alpha 32, on q/k/v_proj of every
layer, one per Super-NaturalInstructions task, ``Lots-of-LoRAs/Mistral-7B-Instruct-v0.2-4b-r16-task<N>``.
Each task's data ``Lots-of-LoRAs/<task>`` has train / valid / test splits.

Tasks are closed-label classification tasks; a prediction is the argmax over the task's labels of the summed
log-probability of the label tokens after the prompt (chat template). The task sets below were fixed in the
paper by a rule applied on the validation splits only (adapter acc >= 0.85, gain over base >= 0.15, >= 200 test
examples, greedy by gain with at most one task per source dataset).
"""

import json

import torch
import torch.nn.functional as F

import osp

BASE = "mistralai/Mistral-7B-Instruct-v0.2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

LABELS = {  # task -> closed label set (from the train split)
    "task496_semeval_answer_generation": ["No", "Yes"],
    "task201_mnli_neutral_classification": ["1", "2", "3"],
    "task158_count_frequency_of_words": ["1", "2", "3", "4"],
    "task1198_atomic_classification_owant": ["No", "Yes"],
    "task190_snli_classification": ["C", "N"],
    "task351_winomt_classification_gender_identifiability_anti": ["Identifiable", "Unidentifiable"],
    "task1505_root09_semantic_relation_classification": ["COORD", "HYPER", "RANDOM"],
    "task638_multi_woz_classification": ["Answer: (A) User", "Answer: (B) System"],
    "task512_twitter_emotion_classification": ["anger", "fear", "joy", "love", "sadness", "surprise"],
}
TASK_SETS = {
    "k8": list(LABELS)[:8],  # the paper's K = 8 set
    "k8-swapped": [t for t in list(LABELS) if t != "task496_semeval_answer_generation"],  # task496 -> task512
    "k4": list(LABELS)[:4],  # the paper's K = 4 set
}


def adapter_repo(task):
    return f"Lots-of-LoRAs/Mistral-7B-Instruct-v0.2-4b-r16-{task.split('_')[0]}"


def load_base():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16).to(DEVICE).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def load_adapter(repo, revision=None):
    """({site: (A (r, in), B (out, r))} in bf16 on DEVICE, scale alpha / r, commit sha)."""
    from huggingface_hub import HfApi, hf_hub_download
    from safetensors.torch import load_file

    sha = revision or HfApi().model_info(repo).sha
    cfg = json.load(open(hf_hub_download(repo, "adapter_config.json", revision=sha)))
    sd = load_file(hf_hub_download(repo, "adapter_model.safetensors", revision=sha))
    ads: dict = {}
    for k, v in sd.items():
        site, which = k.removeprefix("base_model.model.").rsplit(".lora_", 1)
        ads.setdefault(site, {})["A" if which.startswith("A") else "B"] = v.to(DEVICE, torch.bfloat16)
    return {s: (d["A"], d["B"]) for s, d in ads.items()}, cfg["lora_alpha"] / cfg["r"], sha


def lora_deltas(adapters, scale):
    """[{site: (A, B)}] for K experts -> {site: osp.LoRADelta}."""
    return {s: osp.LoRADelta([a[s][0] for a in adapters], [a[s][1] for a in adapters], scale) for s in adapters[0]}


def prompts(tok, inputs):
    return [
        tok.apply_chat_template([{"role": "user", "content": x}], tokenize=False, add_generation_prompt=True)
        for x in inputs
    ]


def encode_pairs(tok, prompt_texts, labels, max_len=2048):
    """Token ids of prompt + " " + label for every (prompt, label) pair, and the label-token mask."""
    ids, masks = [], []
    for p in prompt_texts:
        p_ids = tok(p, add_special_tokens=False)["input_ids"]
        if not p.startswith(tok.bos_token or ""):
            p_ids = [tok.bos_token_id, *p_ids]
        for lab in labels:
            l_ids = tok(" " + lab, add_special_tokens=False)["input_ids"]
            full = (p_ids + l_ids)[-max_len:]
            ids.append(full)
            masks.append([0] * (len(full) - len(l_ids)) + [1] * len(l_ids))
    return ids, masks


def _pad(tok, ids):
    L = max(map(len, ids))
    x = torch.full((len(ids), L), tok.pad_token_id, dtype=torch.long)
    att = torch.zeros((len(ids), L), dtype=torch.long)
    for j, s in enumerate(ids):
        x[j, : len(s)] = torch.tensor(s)
        att[j, : len(s)] = 1
    return x.to(DEVICE), att.to(DEVICE)


@torch.no_grad()
def label_scores(model, tok, prompt_texts, labels, batch=16):
    """(n_prompts, n_labels) summed log-probabilities of each label's tokens (length-sorted batches)."""
    ids, masks = encode_pairs(tok, prompt_texts, labels)
    out = torch.empty(len(ids), dtype=torch.float32)
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    for b in range(0, len(order), batch):
        idx = order[b : b + batch]
        x, att = _pad(tok, [ids[i] for i in idx])
        m = torch.zeros(x.shape, device=DEVICE)
        for j, i in enumerate(idx):
            m[j, : len(ids[i])] = torch.tensor(masks[i], dtype=torch.float32)
        logits = model(input_ids=x, attention_mask=att).logits.float()
        lp = F.log_softmax(logits[:, :-1], -1).gather(-1, x[:, 1:].unsqueeze(-1)).squeeze(-1)
        out[idx] = (lp * m[:, 1:]).sum(1).cpu()
    return out.view(len(prompt_texts), len(labels))


def label_position_logits(model, tok, pairs):
    """Next-token logits (rows, V) at the positions that predict the continuation tokens, for a list of
    (prompt, continuation) pairs; rows of all pairs are concatenated. This is OSP's output space here."""
    ids, pos = [], []
    for p, c in pairs:
        a, m = encode_pairs(tok, [p], [c])
        ids.append(a[0])
        pos.append([i - 1 for i, v in enumerate(m[0]) if v])
    x, att = _pad(tok, ids)
    h = model.model(input_ids=x, attention_mask=att).last_hidden_state
    rows = torch.cat([torch.full((len(p),), j, device=DEVICE) for j, p in enumerate(pos)])
    cols = torch.tensor([i for p in pos for i in p], device=DEVICE)
    return model.lm_head(h[rows, cols]).float()


def accuracy(scores, gold, labels):
    return float((scores.argmax(1) == torch.tensor([labels.index(g) for g in gold])).float().mean())
