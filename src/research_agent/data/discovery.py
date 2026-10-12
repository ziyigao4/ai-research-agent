"""Dataset discovery. Each candidate records which of its fields were verified by inspection
and which are merely claimed by a card, a proposal or the adapter author."""

from __future__ import annotations

import json
import urllib.parse

from ..adapters.base import DatasetBundle
from ..literature.sources import HttpClient
from ..models import DatasetCandidate, DatasetProfile, Evidence, ResearchSpecification


def local_candidate(ds: DatasetBundle, profile: DatasetProfile) -> DatasetCandidate:
    meta = list(profile.metadata_columns)
    meta += [
        n
        for n, has in (
            ("groups", profile.has_groups),
            ("timestamps", profile.has_timestamps),
            ("coords", profile.has_coords),
        )
        if has
    ]
    return DatasetCandidate(
        name=ds.name,
        source="project_adapter",
        source_url=ds.source_url,
        version=ds.version,
        modality=ds.modality,
        num_examples=profile.num_examples,
        label_availability=f"{profile.num_labeled}/{profile.num_examples} rows labelled ({profile.label_coverage:.1%}); {profile.num_gold} gold",
        annotation_granularity="one label per example" if profile.num_labeled else "none",
        metadata_available=meta,
        license=ds.license,
        access_restrictions="already available locally",
        download_requirements="none (loaded by the project adapter)",
        download_size_mb=profile.storage_mb,
        known_limitations=list(profile.notes),
        verified_fields=[
            "num_examples",
            "label_availability",
            "annotation_granularity",
            "metadata_available",
            "download_size_mb",
        ],
        evidence=[
            Evidence(
                kind="computed",
                ref=f"dataset fingerprint {profile.fingerprint}",
                excerpt="loaded and profiled by research_agent.data.profile",
            ),
            Evidence(
                kind="user",
                ref="adapter.load_dataset()",
                excerpt=f"license='{ds.license}', source_url='{ds.source_url}', version='{ds.version}' are declared by the adapter author, not verified",
            ),
        ],
        accessible=True,
    )


def declared_candidates(spec: ResearchSpecification, known: set[str]) -> list[DatasetCandidate]:
    out = []
    for name in spec.candidate_datasets:
        if any(k.lower() in name.lower() or name.lower() in k.lower() for k in known):
            continue
        out.append(
            DatasetCandidate(
                name=name[:200],
                source="proposal",
                known_limitations=[
                    "Named in the proposal only. Existence, size, labels and license have NOT been verified."
                ],
                evidence=[Evidence(kind="file", ref="proposal", excerpt=name[:300])],
            )
        )
    return out


class HuggingFaceSource:
    """Hugging Face Hub metadata search (public API, metadata only - nothing is downloaded)."""

    name = "huggingface"

    def __init__(self, http: HttpClient):
        self.http = http

    def search(self, query: str, limit: int = 5) -> list[DatasetCandidate]:
        params = urllib.parse.urlencode({"search": query, "limit": limit, "full": "true"})
        url = f"https://huggingface.co/api/datasets?{params}"
        out = []
        for d in json.loads(self.http.get(url)):
            card = d.get("cardData") or {}
            tags = d.get("tags") or []

            def tag(prefix: str, tags=tags) -> list[str]:
                return [t.split(":", 1)[1] for t in tags if t.startswith(prefix + ":")]

            lic = card.get("license") or (tag("license") or ["unknown"])
            size = card.get("size_categories") or tag("size_categories")
            limits = ["Hub card metadata only; the data itself was not downloaded or inspected."]
            if size:
                limits.append(f"Card-declared size category: {size} (not a verified count).")
            out.append(
                DatasetCandidate(
                    name=d.get("id", ""),
                    source=self.name,
                    source_url=f"https://huggingface.co/datasets/{d.get('id', '')}",
                    version=d.get("sha") or "",
                    modality=", ".join(tag("modality")) or "unknown",
                    license=", ".join(lic) if isinstance(lic, list) else str(lic),
                    access_restrictions="gated (requires accepting terms/authentication)"
                    if d.get("gated")
                    else ("private" if d.get("private") else "public"),
                    download_requirements="`datasets` library or direct download; size unknown until inspected",
                    known_limitations=limits,
                    evidence=[
                        Evidence(
                            kind="url",
                            ref=url,
                            excerpt=f"id={d.get('id')}, lastModified={d.get('lastModified')}, downloads={d.get('downloads')}",
                        )
                    ],
                )
            )
        return out
