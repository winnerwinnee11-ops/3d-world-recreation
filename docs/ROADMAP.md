# Roadmap

Objective 1 (current): movie -> aligned hard-cut clip + discrete
keyframes -> Atlas/HY -> navigable chunk worlds.

Done:
- [x] Pipeline + gates + payloads, proven on synthetic disjoint-cut movie
- [x] GitHub repo created, text snapshot pushed + read-back verified
- [x] Hard cuts by default (xfade banned for reconstruction input),
      discrete frame folder export
- [x] cropdetect letterbox stripping + focal/aspect grouping
- [x] Movie agent stage 0: research/plan/targeting modules + CLI
      (research/plan/agent), Russian Ark fixture, synthetic proof
- [x] Optional adapter interfaces: Qwen2.5-VL/Florence-2 classify,
      Pi3/MapAnything/VGGT align, Depth Anything 3/ViewCrafter gapfill
      (hard gate when explicitly requested but not installed)

Next (unchecked milestones — no claim without inspected output):
1. Real-movie targeting confirmation (contact-sheet window check) +
   GPU proof: Pi3 or MapAnything + SAM 2 on real disjoint
   shots (public-domain/owned), measured overlap graph report.
   NCC fallback cannot handle rotation/perspective/focal change.
2. VLM classifier run (Florence-2 MIT first) vs heuristic on real shots.
3. Atlas draft splat ($0.50, spend cap) or HY WorldMirror run on one
   chunk from discrete frames; inspect renders vs source.
4. SuperSplat clean -> .sog/.spz -> Spark viewer mount, phone test
   (500-800k splats, movement + screenshot gate).
5. Repo description/topics (docs/REPO-METADATA.md, web UI/gh CLI).
6. Agent wrapper: one command, stage reports, spend/quota gates, resume.

- [x] Lyra 2.0 flow: spatial order + gaps + expansion plan +
      provenance (docs/LYRA-FLOW.md)
- [ ] Lyra execution H100-class + re-anchor validation proof
