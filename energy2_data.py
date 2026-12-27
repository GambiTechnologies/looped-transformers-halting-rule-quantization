"""Source-only audit of unused ARC items. Export masked requests separately from keys."""

from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from random import Random

import pyarrow.parquet as pq

import arc_data as arc
from arc2_budget import read
from arc2_data import near_duplicates, verify_position
from data import SEED, digest, verify_sources
from energy_audit import check
from energy_report import save

CACHE = Path(".cache/energy2")
MANIFEST = Path("data/energy2.json")
QUOTAS = {"development": {"Easy": 60, "Challenge": 30}, "test": {"Easy": 20, "Challenge": 10}}


def eligible(tok, old):
    """Use ARC's original source priority, then remove past and near-duplicate items."""
    ids = set()
    questions = set()
    hashes = set()
    rows = {}
    for group in ("train", "validation", "test"):
        for level in ("Easy", "Challenge"):
            path = arc.ROOT / f"{level}-{group}.parquet"
            for raw in pq.read_table(path, use_threads=False).to_pylist():
                q = arc.normalize(raw["question"])
                opt = arc.prepare(raw)
                if not q or opt is None:
                    continue
                choices, label = opt
                prompt = arc.render(q, choices)
                n = len(tok.encode(prompt, add_special_tokens=False))
                k = raw["id"]
                h = sha256(prompt.encode()).hexdigest()
                if n > arc.LIMIT or k in ids or q.casefold() in questions or h in hashes:
                    continue
                ids.add(k)
                questions.add(q.casefold())
                hashes.add(h)
                if k in old:
                    check(h == old[k]["sha256"], "Historical prompt drift")
                    continue
                if n <= 49 or n >= 80:
                    p = dict(
                        id=k,
                        question=q,
                        choices=choices,
                        prompt=prompt,
                        label=label,
                        band="short" if n <= 49 else "long",
                        stratum=level,
                        source="test" if group == "test" else "development",
                        group=group,
                    )
                    rows[k] = verify_position(p, raw, 0, tok, [330, 389, 340, 422])
    check(old.keys() <= ids and len(old) == 5562, "Missing historical question")
    pairs = near_duplicates(
        dict(id=k, question=p["question"], split=k) for k, p in (old | rows).items()
    )
    rejected = sorted({k for a, b, _ in pairs for _, k in (a, b) if k in rows})
    for k in rejected:
        del rows[k]
    return rows, rejected


def select(rows):
    buckets = defaultdict(list)
    for k, p in rows.items():
        buckets[p["band"], p["source"], p["stratum"]].append(k)
    panel, counts = {}, {}
    for band in ("short", "long"):
        for source, levels in QUOTAS.items():
            for level, n in levels.items():
                name = f"{band}-{source}-{level}"
                pool = sorted(buckets[band, source, level])
                check(len(pool) >= 2 * n, "Insufficient unused items: " + name)
                counts[name] = len(pool)
                chosen = Random(f"{SEED}-energy2-panel-{name}").sample(pool, 2 * n)
                for i, k in enumerate(chosen):
                    p = rows[k]
                    panel[k] = dict(
                        session=1 + i // n,
                        **{
                            key: p[key]
                            for key in (
                                "id",
                                "band",
                                "source",
                                "group",
                                "stratum",
                                "tokens",
                                "sha256",
                            )
                        },
                    )
    return panel, counts


def export(tok):
    meta, records = arc.build(tok)
    check(
        meta == read(arc.MANIFEST) and meta["choice_ids"] == [330, 389, 340, 422],
        "Historical data drift",
    )
    rows, rejected = eligible(tok, {p["id"]: p for p in records})
    panel, counts = select(rows)
    CACHE.mkdir(exist_ok=True)
    hashes = {}
    for i in (1, 2):
        prompts = {k: rows[k]["prompt"] for k, p in panel.items() if p["session"] == i}
        path = CACHE / f"session{i}.json"
        save(path, prompts)
        hashes[path.name] = digest(path)
    path = CACHE / "keys.json"
    save(path, {k: rows[k]["label"] for k in panel})
    hashes[path.name] = digest(path)
    save(
        MANIFEST,
        dict(
            revision=arc.REVISION,
            history=digest(arc.MANIFEST),
            seed=SEED,
            eligible=counts,
            rejected=rejected,
            hashes=hashes,
            panel=panel,
        ),
    )
    print("Verified", len(records), "exclusions and", len(panel), "new items", counts)


def load(session):
    meta = read(MANIFEST)
    path = CACHE / f"session{session}.json"
    check(digest(path) == meta["hashes"][path.name], "Prompt export drift")
    prompts = read(path)
    panel = {k: p for k, p in meta["panel"].items() if p["session"] == session}
    check(prompts.keys() == panel.keys() and len(panel) == 240, "Session membership")
    for k, v in prompts.items():
        check(sha256(v.encode()).hexdigest() == panel[k]["sha256"], "Prompt drift")
    return {k: dict(id=k, prompt=v) for k, v in prompts.items()}


if __name__ == "__main__":
    from transformers import AutoTokenizer

    verify_sources()
    export(AutoTokenizer.from_pretrained(".cache/ouro", local_files_only=True))
