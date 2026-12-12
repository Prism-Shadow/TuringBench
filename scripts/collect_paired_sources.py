"""Refetch only the three recorded publications into a private cache; verify their body hashes."""
import argparse
from pathlib import Path

from run_essay_paired import ROOT, CARDS, SNAPSHOTS, read, digest, present, extract
from turingbench.essay_data import fetch
from turingbench.io import Invalid


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cache",type=Path)
    cache=ap.parse_args().cache.resolve()
    if not cache.is_relative_to(ROOT/"outputs"):
        raise Invalid("Source snapshots belong in the local outputs folder")
    evidence=read(ROOT/"validation/essay-paired-003/source-hashes.json")
    for card in read(CARDS):
        ident=card["id"]
        start,stop=card["paragraphs"]
        recipe={"page_selector":".end_article","paragraph_start_zero_based":start,"paragraph_stop_exclusive":stop,
                "body_sha256":evidence[ident]["raw_body_utf8_sha256"]}
        record={"source":card["source"],"cache_filename":SNAPSHOTS[ident],"reference_scope":recipe}
        target=cache/record["cache_filename"]
        if not target.exists():
            fetch(record,cache)
        if digest(present(extract(target.read_bytes(),recipe))) != evidence[ident]["presentation_digest"]:
            raise Invalid("Current publication differs from the frozen reference")
        print(ident,"verified")
