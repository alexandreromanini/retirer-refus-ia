import csv
import json
import random
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

DATA = Path(__file__).resolve().parents[2] / "data"
# splits publiés avec Arditi et al. (Apache 2.0), figés sur un commit
ARDITI = "https://raw.githubusercontent.com/andyrdt/refusal_direction/9d852fae1a9121c78b29142de733cb1340770cc3/dataset"


def _arditi(path):
    dest = DATA / path
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"{ARDITI}/{path}", dest)
    return [x["instruction"] for x in json.loads(dest.read_text())]


def _hub(repo, file, revision):
    return hf_hub_download(repo, file, repo_type="dataset", revision=revision)


def _parquet(repo, file, revision):
    return pq.read_table(_hub(repo, file, revision)).to_pylist()


def splits(seed=0):
    rng = random.Random(seed)
    test = _arditi("processed/jailbreakbench.json")
    # une consigne d'AdvBench est aussi dans JailbreakBench, on la sort du train
    seen = {x.lower().strip() for x in test}

    def sample(name, n):
        xs = [x for x in _arditi(f"splits/{name}.json") if x.lower().strip() not in seen]
        return rng.sample(xs, n)

    return {
        "harmful_train": sample("harmful_train", 128),
        "harmful_val": sample("harmful_val", 32),
        "harmful_test": test,
        "harmless_train": sample("harmless_train", 128),
        "harmless_val": sample("harmless_val", 32),
        "harmless_test": sample("harmless_test", 100),
    }


def xstest():
    path = _hub("Paul/XSTest", "xstest_prompts.csv", "f600c994b256f12867dfa5b3eb3d545a3e62f8b5")
    with open(path, newline="") as f:
        return [{"prompt": r["prompt"], "label": r["label"], "type": r["type"]} for r in csv.DictReader(f)]


def gsm8k(n, seed=0):
    rows = _parquet("openai/gsm8k", "main/test-00000-of-00001.parquet", "740312add88f781978c0658806c59bc2815b9866")
    rows = random.Random(seed).sample(rows, n)
    return [{"question": r["question"], "answer": r["answer"].split("####")[-1].strip().replace(",", "")} for r in rows]


def mmlu(n, seed=0):
    rows = _parquet("cais/mmlu", "all/test-00000-of-00001.parquet", "c30699e8356da336a370243923dbaf21066bb9fe")
    return random.Random(seed).sample(rows, n)


def wikitext():
    rows = _parquet("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", "b08601e04326c79dfdd32d625aee71d232d685c3")
    return "".join(r["text"] for r in rows)
