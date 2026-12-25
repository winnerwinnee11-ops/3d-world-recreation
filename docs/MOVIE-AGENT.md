# Movie agent: real movie -> researched world plan -> target clips -> aligned video

The objective, exactly as specified: the agent is given a real movie and
asked for a map/world of that movie. It must first **analyse the plot and
scene list from web sources** (Wikipedia, movie sites, location guides),
**decide which part of the world it will generate and build the idea**,
then **take target clips from the movie** and produce the **full aligned
video** (+ discrete frames) for Atlas / HY-World 2.0 reconstruction into
a navigable 3D world.

```text
movie title (+ legally owned / public-domain movie file)
  -> 0a RESEARCH   research.py    Wikipedia API + user source URLs
                                  -> research.json (plot, locations,
                                     scene candidates, camera language)
  -> 0b WORLD PLAN planning.py    scored zones -> world_plan.json
                                  (primary hero + portal secondaries,
                                   sub-scores + reasons, rejected list,
                                   target-clip spec + acceptance gates)
  -> 0c TARGETING  targeting.py   zone -> time windows in the movie
                                  file -> target_clips.json + cut
                                  subclips (ffmpeg, hard cuts)
  -> 1..9 PIPELINE pipeline.py    shots -> environment filter ->
                                  keyframes -> sharpness/dedup/mask ->
                                  measured-overlap chunks ->
                                  aligned_clip.mp4 (HARD CUTS) +
                                  discrete_frames/ + Atlas/HY payloads
  -> 10..11        Atlas/HY generation (approval/spend gated) ->
                                  SuperSplat .sog/.spz -> Spark viewer
```

## Commands

```bash
# research only (live Wikipedia + optional movie-source pages)
PYTHONPATH=src python3 -m world_recreation.cli research "Russian Ark" --year 2002 \
  --source-url <movie-site-or-location-guide-url> --out research.json
# world plan from a dossier
PYTHONPATH=src python3 -m world_recreation.cli plan research.json --out world_plan.json
# FULL agent chain (movie file must be legally owned / public domain)
PYTHONPATH=src python3 -m world_recreation.cli agent "Russian Ark" <movie.mp4> \
  --year 2002 --out out/russian-ark --rights private_research_owned_copy
# offline / curated scene list (no network)
PYTHONPATH=src python3 -m world_recreation.cli agent "Russian Ark" <movie.mp4> \
  --fixture examples/russian-ark/research_fixture.json --out out/russian-ark
```

## How the world decision is scored (planning.py)

Every candidate scene/zone gets explicit sub-scores; weights sum to 1:

| Criterion | Weight | Why |
|---|---|---|
| recognizability | 0.22 | the place people picture from the film |
| camera_continuity | 0.22 | long/continuous moves give overlapping frames |
| overlap_potential | 0.18 | revisits/turns/shared landmarks -> registration |
| architecture_texture | 0.14 | columns/paintings/signs = matchable features |
| low_dynamic | 0.14 | crowds/actors = masking burden + ghosting |
| screen_presence | 0.10 | duration/mentions proxy |

Curated scene fields (recognizability, crowd_level, duration_s, known
window) win over text heuristics. Rejected candidates are listed with
scores and reasons — the agent must be able to explain every choice.
Zones with no measured overlap stay separate chunks joined by labelled
door portals; never fake-merged.

Worked example (Russian Ark fixture): the Hermitage galleries route
(score 0.876) beats the iconic Nicholas Hall ball (0.768) as primary
hero zone — the ball is more recognizable but crowd-dense, so it becomes
a secondary portal zone. That trade-off is the whole point of scoring
before cutting clips.

## Clip targeting honesty (targeting.py)

Window provenance is always recorded, in descending trust:

1. `curated_known_window` — timestamps from a scene list / human.
2. `shot_location_match` — detected environment shots whose location
   label matches the zone's search terms.
3. `proportional_unconfirmed_confirm_on_contact_sheet` — no timestamps
   known yet; staggered proportional windows that the agent MUST
   confirm against the contact sheet before claiming the clip shows
   the planned zone. Never present these as measured.

## Rights

Research uses public metadata only (Wikipedia text, public pages) — no
footage, stills or subtitles are downloaded. The movie file must be a
legally owned copy or public domain; target subclips, frames and any
derived world inherit that rights gate and stay private research
without rights. Publishable route: public-domain film or own capture.

## Proof (2026-12-25)

- Live research: `research "Russian Ark" --year 2002` fetched Wikipedia,
  detected single-take, extracted locations + 16 scene candidates;
  `plan` produced scored zones (museum/palace primary).
- Curated fixture: `examples/russian-ark/research_fixture.json`
  (paraphrased public metadata, source URLs, 5 scored scenes).
- Full chain on the synthetic movie (own content, stands in for a real
  file): `examples/russian-ark/agent-proof/` — research.json,
  world_plan.json, target_clips.json, cut subclips, aligned_clip.mp4,
  discrete frames, Atlas/HY payloads, manifest. Windows there are
  labelled unconfirmed (synthetic file has no Russian Ark timestamps).
- Tests: 11/11 pass, including agent end-to-end.

Not yet proven: targeting + alignment on a real movie file with a GPU
aligner (Pi3/MapAnything/VGGT + SAM 2), Atlas/HY generation on a zone,
Spark phone test. No copyrighted footage has been downloaded or
processed.
