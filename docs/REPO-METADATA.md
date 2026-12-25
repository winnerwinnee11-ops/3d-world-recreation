# GitHub repo metadata plan

Repo: https://github.com/winnerwinnee11-ops/3d-world-recreation (public, main)

The GitHub MCP connector used for pushes has no repo-metadata tool
(no description/topics/homepage update in its tool list, checked
2026-12-25), so set these once in the GitHub web UI
(repo page → ⚙ next to About) or with an authenticated `gh` CLI:

- **Description:** Movie → agent → aligned hard-cut clip + discrete
  keyframes → Atlas / HY-World 2.0 navigable 3D world. Shot
  segmentation, sharpness/dedup gates, measured-overlap world chunks,
  portals for zero-overlap cuts.
- **Website:** (leave empty until a Spark viewer demo is deployed)
- **Topics:** gaussian-splatting, 3d-reconstruction, movie-to-3d,
  colmap, vggt, pi3, mapanything, gaussian-splat, world-labs-atlas,
  hy-world, pyscenedetect, sam2, computer-vision, ai-agents

```bash
gh repo edit winnerwinnee11-ops/3d-world-recreation \
  --description "Movie -> agent -> aligned hard-cut clip + discrete keyframes -> Atlas / HY-World 2.0 navigable 3D world" \
  --add-topic gaussian-splatting --add-topic 3d-reconstruction \
  --add-topic movie-to-3d --add-topic colmap --add-topic vggt \
  --add-topic pi3 --add-topic mapanything --add-topic world-labs-atlas \
  --add-topic hy-world --add-topic pyscenedetect --add-topic sam2 \
  --add-topic computer-vision --add-topic ai-agents
```

Unchecked downstream milestones live in README checklist + ROADMAP:
real VGGT/Pi3 overlap report, Atlas draft splat / HY-World run,
Spark viewer mobile test. Do not mark them done without inspected
output.
