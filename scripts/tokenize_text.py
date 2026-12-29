#!/usr/bin/env python3
"""Encode a prompt or decode IDs produced by train_tinystories."""
import argparse
from pathlib import Path
from tokenizers import Tokenizer
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--tokenizer",default="data/tinystories/tokenizer.json")
g=p.add_mutually_exclusive_group(required=True)
g.add_argument("--encode")
g.add_argument("--decode",help="Text file containing space-separated token IDs")
a=p.parse_args()
t=Tokenizer.from_file(a.tokenizer)
if a.encode is not None:
    print(",".join(map(str,t.encode(a.encode,add_special_tokens=False).ids)))
else:
    print(t.decode([int(x) for x in Path(a.decode).read_text().split()],skip_special_tokens=True))
