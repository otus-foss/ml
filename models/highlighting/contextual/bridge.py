"""Current displayed text in, whole ranges in UTF-16 out."""

import sys
from pathlib import Path
from functools import lru_cache

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE))
from runtime import Runtime,LENGTHS,torch,response


@lru_cache(maxsize=1)
def engine():
    torch.set_num_threads(1)
    return Runtime(BASE/"run")


def predict(record,min_words=150,density=.08):
    if type(min_words) is not int or min_words not in LENGTHS:
        return response([],"off")
    return engine().predict(record,min_words,density)
