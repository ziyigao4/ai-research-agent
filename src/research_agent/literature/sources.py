"""Literature retrieval: pluggable sources behind one interface, with an on-disk HTTP cache.

Only metadata/abstracts are fetched. A source is contacted only if the project config lists it
under network.allowed_sources. Parsers are unit-tested against recorded-format fixtures.
"""

from __future__ import annotations

import hashlib
import json
import re
import ssl
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path

from ..models import Paper

USER_AGENT = "research-agent/0.1 (personal research tool; metadata lookup)"


def _ssl_context() -> ssl.SSLContext:
    """Verify TLS against certifi's CA bundle (python.org builds on macOS ship without system roots)."""
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _urllib_fetch(url: str) -> bytes:
    if not url.startswith("https://"):
        raise ValueError("only https URLs are fetched")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30, context=_ssl_context()) as resp:  # noqa: S310
        return resp.read()


class HttpClient:
    """GET with a persistent cache and polite rate limiting. `fetch` is injectable for tests."""

    def __init__(self, cache_dir: Path, min_interval_s: float = 3.0, fetch: Callable[[str], bytes] = _urllib_fetch):
        self.cache_dir, self.min_interval_s, self.fetch = cache_dir, min_interval_s, fetch
        self._last = 0.0
        self.network_calls = 0
        self.cache_hits = 0

    def get(self, url: str) -> bytes:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self.cache_dir / (hashlib.sha256(url.encode()).hexdigest()[:24] + ".bin")
        if path.exists():
            self.cache_hits += 1
            return path.read_bytes()
        wait = self.min_interval_s - (time.monotonic() - self._last)
        if wait > 0 and self.network_calls:
            time.sleep(wait)
        data = self.fetch(url)
        self._last = time.monotonic()
        self.network_calls += 1
        path.write_bytes(data)
        (path.with_suffix(".url")).write_text(url)
        return data


class LiteratureSource(ABC):
    name: str

    @abstractmethod
    def search(self, query: str, limit: int) -> list[Paper]: ...


def norm_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def canonical_key(doi: str | None, arxiv_id: str | None, title: str, year: int | None) -> str:
    if doi:
        return "doi:" + doi.lower().removeprefix("https://doi.org/")
    if arxiv_id:
        return "arxiv:" + arxiv_id
    return "title:" + hashlib.sha256(f"{norm_title(title)}|{year}".encode()).hexdigest()[:16]


def make_paper(source: str, query: str, **kw) -> Paper:
    kw["title"] = " ".join((kw.get("title") or "").split())
    kw["abstract"] = " ".join((kw.get("abstract") or "").split())
    key = canonical_key(kw.get("doi"), kw.get("arxiv_id"), kw["title"], kw.get("year"))
    return Paper(key=key, sources=[source], queries=[query], **kw)


class ArxivSource(LiteratureSource):
    name = "arxiv"
    NS = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}

    def __init__(self, http: HttpClient):
        self.http = http

    def search(self, query: str, limit: int) -> list[Paper]:
        params = urllib.parse.urlencode({"search_query": f"all:{query}", "start": 0, "max_results": limit})
        root = ET.fromstring(self.http.get(f"https://export.arxiv.org/api/query?{params}"))
        papers = []
        for e in root.findall("a:entry", self.NS):
            url = (e.findtext("a:id", "", self.NS) or "").strip()
            m = re.search(r"arxiv\.org/abs/(.+?)(v\d+)?$", url)
            published = e.findtext("a:published", "", self.NS) or ""
            papers.append(
                make_paper(
                    self.name,
                    query,
                    title=e.findtext("a:title", "", self.NS),
                    abstract=e.findtext("a:summary", "", self.NS),
                    authors=[a.findtext("a:name", "", self.NS) for a in e.findall("a:author", self.NS)],
                    year=int(published[:4]) if published[:4].isdigit() else None,
                    arxiv_id=m.group(1) if m else None,
                    doi=e.findtext("x:doi", None, self.NS),
                    url=url,
                )  # fmt: skip
            )
        return papers


class SemanticScholarSource(LiteratureSource):
    name = "semantic_scholar"

    def __init__(self, http: HttpClient):
        self.http = http

    def search(self, query: str, limit: int) -> list[Paper]:
        params = urllib.parse.urlencode(
            {"query": query, "limit": limit, "fields": "title,abstract,year,authors,externalIds,venue,url"}
        )
        data = json.loads(self.http.get(f"https://api.semanticscholar.org/graph/v1/paper/search?{params}"))
        papers = []
        for d in data.get("data") or []:
            ext = d.get("externalIds") or {}
            papers.append(
                make_paper(
                    self.name,
                    query,
                    title=d.get("title"),
                    abstract=d.get("abstract"),
                    year=d.get("year"),
                    authors=[a.get("name", "") for a in d.get("authors") or []],
                    doi=ext.get("DOI"),
                    arxiv_id=ext.get("ArXiv"),
                    venue=d.get("venue") or "",
                    url=d.get("url") or "",
                )  # fmt: skip
            )
        return papers


class CrossrefSource(LiteratureSource):
    name = "crossref"

    def __init__(self, http: HttpClient):
        self.http = http

    def search(self, query: str, limit: int) -> list[Paper]:
        params = urllib.parse.urlencode({"query": query, "rows": limit})
        data = json.loads(self.http.get(f"https://api.crossref.org/works?{params}"))
        papers = []
        for d in (data.get("message") or {}).get("items") or []:
            parts = ((d.get("issued") or {}).get("date-parts") or [[None]])[0]
            papers.append(
                make_paper(
                    self.name,
                    query,
                    title=(d.get("title") or [""])[0],
                    abstract=re.sub(r"<[^>]+>", " ", d.get("abstract") or ""),
                    authors=[f"{a.get('given', '')} {a.get('family', '')}".strip() for a in d.get("author") or []],
                    year=parts[0] if parts and isinstance(parts[0], int) else None,
                    doi=d.get("DOI"),
                    venue=(d.get("container-title") or [""])[0],
                    url=d.get("URL") or "",
                )  # fmt: skip
            )
        return papers


class LocalCollectionSource(LiteratureSource):
    """User-provided PDFs / text files. Returned once regardless of the query: the user chose them."""

    name = "local"

    def __init__(self, dirs: list[Path]):
        self.dirs = dirs
        self._served = False

    def search(self, query: str, limit: int) -> list[Paper]:
        if self._served:
            return []
        self._served = True
        from ..ingestion.loaders import IngestionError, load_document

        papers = []
        for d in self.dirs:
            for f in sorted(d.glob("*")):
                if f.suffix.lower() not in {".pdf", ".txt", ".md"}:
                    continue
                try:
                    text = load_document(f)
                except (IngestionError, Exception):  # noqa: BLE001 - a bad file must not stop the review
                    continue
                first_line = next((ln.strip("# ").strip() for ln in text.splitlines() if ln.strip()), f.stem)
                papers.append(
                    make_paper(
                        self.name,
                        "(local collection)",
                        title=first_line[:300],
                        abstract=text[:1500],
                        url=f.resolve().as_uri(),
                    )
                )
        return papers


def merge_papers(papers: list[Paper]) -> list[Paper]:
    """Deduplicate by DOI / arXiv id, then by normalised title (same paper, different ids per source)."""
    by_key: dict[str, Paper] = {}
    by_title: dict[str, str] = {}
    for p in papers:
        if not p.title:
            continue
        key = p.key if p.key in by_key else by_title.get(norm_title(p.title), p.key)
        if key in by_key:
            q = by_key[key]
            q.doi = q.doi or p.doi
            q.arxiv_id = q.arxiv_id or p.arxiv_id
            q.abstract = q.abstract or p.abstract
            q.year = q.year or p.year
            q.venue = q.venue or p.venue
            q.url = q.url or p.url
            q.authors = q.authors or p.authors
            q.sources = sorted(set(q.sources) | set(p.sources))
            q.queries = sorted(set(q.queries) | set(p.queries))
        else:
            by_key[key] = p.model_copy(deep=True)
            by_title[norm_title(p.title)] = key
    return list(by_key.values())


def build_sources(
    allowed: list[str], local_dirs: list[Path], http: HttpClient
) -> tuple[list[LiteratureSource], list[str]]:
    registry = {"arxiv": ArxivSource, "semantic_scholar": SemanticScholarSource, "crossref": CrossrefSource}
    sources: list[LiteratureSource] = [registry[n](http) for n in allowed if n in registry]
    notes = [f"'{n}' is not a known literature source" for n in allowed if n not in registry and n != "huggingface"]
    dirs = [d for d in local_dirs if d.is_dir()]
    if dirs:
        sources.append(LocalCollectionSource(dirs))
    return sources, notes
