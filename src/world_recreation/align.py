"""Stage 7-8: disjoint-shot alignment graph -> world chunks.
Real pose sources: VGGT (pin checkpoint licence), MASt3R-SfM
(CC BY-NC-SA, research only), COLMAP (BSD) for continuous shots.
Edges need real landmark overlap; zero-overlap = separate chunk + portal."""
from .models import AlignmentEdge

def build_chunks(frame_ids, edges, min_overlap=0.20, min_chunk_views=3):
    parent = {f: f for f in frame_ids}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    accepted, rejected = [], []
    for e in edges:
        if e.overlap >= min_overlap and e.a in parent and e.b in parent:
            parent[find(e.a)] = find(e.b); accepted.append(e)
        else:
            rejected.append(e)
    groups = {}
    for f in frame_ids: groups.setdefault(find(f), []).append(f)
    chunks, orphans = [], []
    for i, members in enumerate(sorted(groups.values(), key=len, reverse=True)):
        if len(members) >= min_chunk_views:
            chunks.append({"chunk_id": f"world_{i:02d}", "frames": sorted(members),
                           "portal_to": []})
        else:
            orphans.extend(members)
    # Portal plan: consecutive chunks joined by door/teleporter, labelled generative.
    for a, b in zip(chunks, chunks[1:]):
        a["portal_to"].append({"to": b["chunk_id"], "type": "door_portal",
                                "note": "zero/low overlap: connection is authored, not reconstructed"})
    return chunks, orphans, accepted, rejected

def mock_edges(frames):
    """Deterministic mock: same-location frames overlap, cross-location do not."""
    edges = []
    for i, a in enumerate(frames):
        for b in frames[i+1:]:
            same = a.shot_id.split("_")[0] == b.shot_id.split("_")[0]
            edges.append(AlignmentEdge(a.frame_id, b.frame_id, 0.55 if same else 0.05, "mock"))
    return edges
