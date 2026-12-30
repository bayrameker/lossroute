"""Compare singleton and joint coefficients in an offline DPOTrainer.

Uses synthetic one-token preferences and a random, one-layer transformer.
No checkpoint, tokenizer or training corpus is fetched. See docs/evidence.md.
"""

import argparse
import tempfile
from copy import deepcopy
from pathlib import Path

import torch
from datasets import Dataset, disable_progress_bars
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
from trl import DPOConfig, DPOTrainer

from lossroute import Batch, compare, to_json, write_html


def make_trainer(path, weighted=True):
    torch.manual_seed(17)
    disable_progress_bars()
    words = ["[PAD]", "[EOS]", "[UNK]", "find", "blue", "amber", "green", "red"]
    tokens = Tokenizer(
        WordLevel(dict(zip(words, range(len(words)), strict=True)), unk_token="[UNK]")
    )
    tokens.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokens, pad_token=words[0], eos_token=words[1], unk_token=words[2]
    )
    config = LlamaConfig(
        vocab_size=len(words),
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
        bos_token_id=None,
        pad_token_id=0,
        eos_token_id=1,
        attention_dropout=0.0,
        use_cache=False,
    )
    model = LlamaForCausalLM(config)
    data = Dataset.from_dict(
        {
            "prompt": ["find ", "find "],
            "chosen": ["blue", "amber"],
            "rejected": ["green", "red"],
        }
    )
    args = DPOConfig(
        output_dir=path,
        report_to="none",
        use_cpu=True,
        bf16=False,
        fp16=False,
        activation_checkpointing=False,
        loss_type=["sft"],
        use_weighting=weighted,
        disable_tqdm=True,
        per_device_train_batch_size=2,
        max_length=16,
    )
    return DPOTrainer(
        model=model,
        ref_model=deepcopy(model),
        processing_class=tokenizer,
        args=args,
        train_dataset=data,
    )


def measure(trainer, rows):
    """Read d(loss)/d(chosen negative log probability) before optimization."""
    targets = [4 + i for i in rows] + [6 + i for i in rows]
    ids = torch.tensor([[3, t] for t in targets])
    inputs = {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "completion_mask": torch.tensor([[0, 1]] * len(targets)),
    }
    seen = []

    def capture(_m, _args, out):
        seen.append(out.log_probs)

    hook = trainer.model.register_forward_hook(capture)
    try:
        loss = trainer.compute_loss(trainer.model, inputs)
    finally:
        hook.remove()
    if len(seen) != 1:
        raise RuntimeError("Expected one policy forward pass.")
    (grad,) = torch.autograd.grad(loss, seen[0])
    return (-grad[: len(rows), -1]).tolist()


def run(weighted):
    with tempfile.TemporaryDirectory() as tmp:
        trainer = make_trainer(tmp, weighted)
        joint = measure(trainer, [0, 1])
        reverse = measure(trainer, [1, 0])[::-1]
        torch.testing.assert_close(torch.tensor(joint), torch.tensor(reverse))
        # One completion token per row. Give each singleton half of the batch.
        isolated = [measure(trainer, [i])[0] for i in range(2)]
        return compare(
            [[g] for g in joint],
            Batch.dense(isolated, 1),
            "mean",
            name=f"TRL / DPOTrainer / SFT / use_weighting={weighted}",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--html", type=Path)
    args = parser.parse_args()
    reports = [run(False), run(True)]
    reports[0].assert_ok()
    for r in reports:
        c = r.cases[0]
        print(
            r.name,
            r.status,
            "expected",
            c.expected,
            "observed",
            c.observed,
            "moved",
            c.moved_share,
        )
    if args.out:
        args.out.write_text(to_json(reports), encoding="utf-8")
    if args.html:
        write_html(args.html, reports)
    return int(not reports[1].ok)


if __name__ == "__main__":
    raise SystemExit(main())
