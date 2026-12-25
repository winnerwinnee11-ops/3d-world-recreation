"""Stage 0a: movie research from public web sources.

The agent is given a real movie (title, optionally a legally owned file).
Before touching frames it must understand the film: plot, scene/location
list, how the world is laid out, and which parts are even reconstructable.
Sources are public metadata only -- Wikipedia (REST/action API, no key),
user-supplied source URLs (movie sites, reviews, location guides), or an
offline research fixture JSON. No footage, stills or subtitles are
downloaded here; rights for the movie file itself are gated downstream.
"""
import html, json, re, urllib.parse, urllib.request

USER_AGENT = "3d-world-recreation/0.2 (movie world research; public metadata only)"

# Words that mark a place/world element worth reconstructing.
LOCATION_WORDS = {
    "palace", "hall", "gallery", "galleries", "staircase", "corridor",
    "room", "rooms", "ballroom", "throne", "museum", "street", "city",
    "town", "village", "castle", "house", "home", "hotel", "station",
    "temple", "church", "cathedral", "bridge", "river", "harbour",
    "harbor", "port", "market", "square", "plaza", "garden", "park",
    "forest", "mountain", "desert", "island", "ship", "spaceship",
    "interior", "exterior", "courtyard", "tower", "kitchen", "office",
    "school", "hospital", "theatre", "theater", "library", "prison",
    "farm", "cabin", "apartment", "building", "district", "neighbourhood",
    "neighborhood", "estate", "mansion", "cave", "tunnel", "roof",
}
CAMERA_WORDS = {
    "single take": 1.0, "one take": 1.0, "long take": 0.9,
    "continuous shot": 0.95, "steadicam": 0.9, "tracking shot": 0.8,
    "dolly": 0.6, "pan": 0.3, "handheld": 0.4, "static": 0.2,
    "aerial": 0.5, "establishing shot": 0.7,
}
DYNAMIC_WORDS = {"crowd", "battle", "chase", "explosion", "dancers",
                 "dancing", "extras", "army", "protest", "traffic",
                 "storm", "fire", "flood", "war"}


def _fetch(url, timeout=20):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def fetch_wikipedia(title, year=None):
    """Public metadata from Wikipedia: summary + full plain-text extract."""
    query = title + (f" {year} film" if year else " film")
    api = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode({
        "action": "query", "list": "search", "srsearch": query,
        "format": "json", "srlimit": 5})
    hits = json.loads(_fetch(api))["query"]["search"]
    if not hits:
        raise LookupError(f"no Wikipedia page found for {query!r}")
    page = hits[0]["title"]
    api = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode({
        "action": "query", "prop": "extracts", "explaintext": 1,
        "titles": page, "format": "json", "formatversion": 2})
    pages = json.loads(_fetch(api))["query"]["pages"]
    extract = pages[0].get("extract", "")
    return {"source": "wikipedia", "title": page,
            "url": "https://en.wikipedia.org/wiki/" +
                   urllib.parse.quote(page.replace(" ", "_")),
            "text": extract}


def fetch_source_url(url):
    """Fetch a user-supplied public page, strip to plain text (metadata)."""
    raw = _fetch(url)
    text = re.sub(r"(?is)<(script|style|nav|footer|header).*?</\1>", " ", raw)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    text = html.unescape(re.sub(r"\s+", " ", text)).strip()
    return {"source": "user_url", "title": url, "url": url, "text": text[:60000]}


def _section(text, names):
    """Return the body of the first matching == Section == in wiki text."""
    parts = re.split(r"\n==+\s*([^=\n]+?)\s*==+\n", text)
    for i in range(1, len(parts) - 1, 2):
        if parts[i].strip().lower() in names:
            return parts[i + 1].strip()
    return ""


def _sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 25]


def extract_locations(text, limit=24):
    """Location/world candidates: capitalised place phrases + location nouns,
    ranked by mention count. Heuristic, explainable, no model download."""
    counts = {}
    for phrase in re.findall(r"\b(?:the\s+)?([A-Z][a-z]+(?:\s+(?:of|de|the)\s+|\s+)"
                             r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b", text):
        words = {w.lower() for w in phrase.split()}
        if words & LOCATION_WORDS:
            counts[phrase] = counts.get(phrase, 0) + 1
    for word in LOCATION_WORDS:
        n = len(re.findall(rf"\b{word}\b", text.lower()))
        if n >= 2:
            counts.setdefault(word, n)
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [{"name": name, "mentions": n} for name, n in ranked[:limit]]


def extract_scene_candidates(text, limit=16):
    """Sentences describing a place the camera visits = scene candidates."""
    out = []
    for s in _sentences(text):
        low = s.lower()
        locs = [w for w in LOCATION_WORDS if re.search(rf"\b{w}\b", low)]
        if not locs:
            continue
        cam = max([v for k, v in CAMERA_WORDS.items() if k in low], default=0.0)
        dyn = sorted(DYNAMIC_WORDS & set(re.findall(r"[a-z]+", low)))
        out.append({"description": s[:400], "location_words": sorted(set(locs)),
                    "camera_signal": cam, "dynamic_words": dyn})
    out.sort(key=lambda c: (-c["camera_signal"], len(c["dynamic_words"])))
    return out[:limit]


def analyse_sources(title, year, sources):
    """Merge fetched sources into one research dossier (typed dict)."""
    full = "\n".join(s["text"] for s in sources)
    plot = ""
    for s in sources:
        plot = _section(s["text"], {"plot", "synopsis", "story"}) or plot
    lead = full.split("\n===", 1)[0].strip()
    camera = {k: v for k, v in CAMERA_WORDS.items() if k in full.lower()}
    return {
        "movie": {"title": title, "year": year},
        "sources": [{"source": s["source"], "title": s["title"], "url": s["url"],
                     "chars": len(s["text"])} for s in sources],
        "summary": lead[:2000],
        "plot": plot[:6000],
        "locations": extract_locations(full),
        "scene_candidates": extract_scene_candidates(
            (plot + "\n" + full) if plot else full),
        "camera_language": camera,
        "single_take": any(k in full.lower() for k in
                           ("single take", "one take", "continuous shot",
                            "unbroken", "no cuts", "without a cut")),
        "rights_note": "public metadata only; no footage/stills downloaded. "
                       "Movie file must be legally owned / public domain; "
                       "derived world stays private without rights.",
    }


def research_movie(title, year=None, source_urls=(), fixture=None):
    """fixture: path/dict of pre-fetched research (offline, tests, curated
    scene lists). Otherwise live Wikipedia + optional user source URLs."""
    if fixture is not None:
        if isinstance(fixture, (str, bytes)):
            import pathlib
            fixture = json.loads(pathlib.Path(fixture).read_text())
        dossier = analyse_sources(title, year, fixture.get("sources_text", [])) \
            if fixture.get("sources_text") else dict(fixture)
        dossier.setdefault("movie", {"title": title, "year": year})
        # Curated scene list in a fixture wins over heuristic extraction.
        if fixture.get("scenes"):
            dossier["scenes"] = fixture["scenes"]
        if fixture.get("sources"):
            dossier["sources"] = fixture["sources"]
        dossier["research_method"] = "fixture (curated public metadata)"
        return dossier
    sources = [fetch_wikipedia(title, year)]
    for url in source_urls:
        sources.append(fetch_source_url(url))
    dossier = analyse_sources(title, year, sources)
    dossier["research_method"] = "live: wikipedia + user source urls"
    return dossier
