from pathlib import Path
import sys
import os
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PRIOR = ROOT/"training"
sys.path.insert(0,str(PRIOR))
from core import (Encoder, STATES, SEED, propose, ranks, select, response, check, digest, read, write,
                  save_file, load_file, torch, nn, count_units, tokenizer_at)
from samples import load_splits, describe, Document, record, targets
from vendor.network import Layer
PIN=os.environ.get("OTUS_DATA_PIN", "")
ASSETS=PRIOR/"assets"
PREVIOUS=PRIOR/"run1"


def splits():
    from experiment import verify
    check(PREVIOUS/"FROZEN.json", os.environ["OTUS_BASELINE_PIN"])
    assert verify(PREVIOUS)["manifest"] == PIN
    plan=read(PREVIOUS/"plan.json")
    data=load_splits(PIN)
    for role in data:
        data[role]=data[role][:plan[role]["n"]]
        assert describe(data[role])==plan[role]
    return data
