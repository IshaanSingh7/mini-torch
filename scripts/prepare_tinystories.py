#!/usr/bin/env python3
"""Prepare bounded TinyStories token streams for the C++ trainer."""
import argparse
import pathlib
import struct
from array import array
import sys

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/tinystories")
    parser.add_argument("--vocab", type=int, default=4096)
    parser.add_argument("--train-tokens", type=int, default=5_000_000)
    parser.add_argument("--val-tokens", type=int, default=100_000)
    parser.add_argument("--tokenizer-stories", type=int, default=30_000)
    parser.add_argument("--gpt2", action="store_true", help="Use the original GPT-2 vocabulary, not a compact tokenizer")
    a = parser.parse_args()
    if min(a.train_tokens, a.val_tokens, a.tokenizer_stories) <= 0 or a.vocab < 300:
        parser.error("positive token limits and vocab >= 300 required")
    from datasets import load_dataset
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
    folder = pathlib.Path(a.output)
    folder.mkdir(parents=True, exist_ok=True)
    def stories(split):
        return (row["text"] for row in load_dataset("roneneldan/TinyStories", split=split, streaming=True))
    if a.gpt2:
        tokenizer = Tokenizer.from_pretrained("gpt2")
        eos = tokenizer.token_to_id("<|endoftext|>")
    else:
        from itertools import islice
        tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(vocab_size=a.vocab, special_tokens=["<unk>", "<eos>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=True)
        tokenizer.train_from_iterator(islice(stories("train"), a.tokenizer_stories), trainer=trainer)
        eos = tokenizer.token_to_id("<eos>")
    vocab = tokenizer.get_vocab_size()
    tokenizer.save(str(folder / "tokenizer.json"))
    def write_split(split, name, limit):
        path = folder / name
        count = 0
        with path.open("wb") as f:
            f.write(struct.pack("<4sIIQ", b"MTT1", vocab, eos, 0))
            for story in stories(split):
                ids = (tokenizer.encode(story, add_special_tokens=False).ids + [eos])[:limit-count]
                data = array("I", ids)
                if data.itemsize != 4:
                    raise RuntimeError("Expected 32-bit unsigned int")
                if sys.byteorder != "little":
                    data.byteswap()
                data.tofile(f)
                count += len(ids)
                if count >= limit:
                    break
            f.seek(0)
            f.write(struct.pack("<4sIIQ", b"MTT1", vocab, eos, count))
        print(f"{path}: {count:,} tokens")
    write_split("train", "train.bin", a.train_tokens)
    write_split("validation", "val.bin", a.val_tokens)
    print(f"Vocabulary: {vocab:,}; EOS token: {eos}")

if __name__ == "__main__":
    main()
