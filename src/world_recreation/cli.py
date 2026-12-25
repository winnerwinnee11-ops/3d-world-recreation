import argparse, json
from .pipeline import mock_movie, run, run_real, run_agent
from .export import write_json

def main():
    p = argparse.ArgumentParser(prog="world-recreation")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="mock chain (no video)")
    d.add_argument("--out", default="/tmp/3d-world-recreation-demo")
    m = sub.add_parser("make-test-movie", help="generate synthetic disjoint-cut movie")
    m.add_argument("--out", default="examples/synthetic-movie.mp4")
    r = sub.add_parser("run", help="real pipeline on a movie file")
    r.add_argument("movie"); r.add_argument("--out", default="out")
    r.add_argument("--rights", default="own_capture",
                   choices=["public_domain","own_capture","licensed","private_research_owned_copy"])
    r.add_argument("--fps", type=float, default=2.0)
    r.add_argument("--transition", default="hard_cut",
                   choices=["hard_cut","crossfade"],
                   help="crossfade is REVIEW ONLY, never WorldMirror input")
    r.add_argument("--classifier", default="heuristic",
                   choices=["heuristic","qwen2.5-vl","florence2"])
    r.add_argument("--aligner", default="ncc",
                   choices=["ncc","pi3","mapanything","vggt"])
    r.add_argument("--expansion", default="lyra2-plan",
                   choices=["none","lyra2-plan","lyra2"],
                   help="lyra2-plan = spatial gaps + Lyra jobs (no run); "
                        "lyra2 = execute (hard gate: H100-class, research licence)")
    r.add_argument("--no-crop", action="store_true",
                   help="skip cropdetect letterbox stripping")
    # Stage 0: movie research -> world plan -> target clips -> aligned clip
    rs = sub.add_parser("research", help="research a movie from web sources (Wikipedia + URLs)")
    rs.add_argument("title"); rs.add_argument("--year", type=int)
    rs.add_argument("--source-url", action="append", default=[])
    rs.add_argument("--fixture", help="offline curated research JSON")
    rs.add_argument("--out", default="research.json")
    pl = sub.add_parser("plan", help="score world zones from a research dossier")
    pl.add_argument("research_json"); pl.add_argument("--max-zones", type=int, default=3)
    pl.add_argument("--out", default="world_plan.json")
    ag = sub.add_parser("agent", help="FULL chain: research -> world plan -> target clips -> aligned clip")
    ag.add_argument("title"); ag.add_argument("movie", nargs="?",
                    help="legally owned / public-domain movie file (omit = plan only)")
    ag.add_argument("--year", type=int)
    ag.add_argument("--source-url", action="append", default=[])
    ag.add_argument("--fixture", help="offline curated research JSON")
    ag.add_argument("--out", default="out/agent")
    ag.add_argument("--max-zones", type=int, default=3)
    ag.add_argument("--rights", default="private_research_owned_copy",
                    choices=["public_domain","own_capture","licensed","private_research_owned_copy"])
    ag.add_argument("--fps", type=float, default=2.0)
    args = p.parse_args()
    if args.cmd == "demo":
        shots, frames = mock_movie(); man = run(shots, frames, args.out)
    elif args.cmd == "make-test-movie":
        from .synthetic import make_test_movie
        print(json.dumps(make_test_movie(args.out), indent=2)); return
    elif args.cmd == "research":
        from .research import research_movie
        dossier = research_movie(args.title, year=args.year,
                                 source_urls=args.source_url, fixture=args.fixture)
        write_json(args.out, dossier)
        print(json.dumps({"out": args.out, "movie": dossier["movie"],
                          "locations": dossier.get("locations", [])[:8],
                          "scene_candidates": len(dossier.get("scene_candidates", [])),
                          "single_take": dossier.get("single_take")}, indent=2)); return
    elif args.cmd == "plan":
        from .planning import build_world_plan
        import pathlib
        dossier = json.loads(pathlib.Path(args.research_json).read_text())
        plan = build_world_plan(dossier, max_zones=args.max_zones)
        write_json(args.out, plan)
        print(json.dumps({"out": args.out, "idea": plan["idea"],
                          "zones": [(z["zone_id"], z["name"], z["score"]) for z in plan["zones"]]},
                         indent=2)); return
    elif args.cmd == "agent":
        result = run_agent(args.title, args.movie, args.out, year=args.year,
                           rights=args.rights, source_urls=args.source_url,
                           fixture=args.fixture, max_zones=args.max_zones, fps=args.fps)
        plan = result["world_plan"]
        summary = {"out": args.out, "idea": plan["idea"],
                   "zones": [(z["zone_id"], z["role"], z["name"], z["score"])
                             for z in plan["zones"]],
                   "target_clips": result["target_clips"]}
        if "manifest" in result:
            man = result["manifest"]
            summary["chunks"] = [c["chunk_id"]+":"+str(len(c["frames"])) for c in man["chunks"]]
            summary["selected"] = man["selected_frame_ids"]
            summary["aligned_clip"] = man["gates"].get("aligned_clip")
        print(json.dumps(summary, indent=2)); return
    else:
        man = run_real(args.movie, args.out, rights=args.rights, fps=args.fps,
                       transition=args.transition, classifier=args.classifier,
                       aligner=args.aligner, crop_letterbox=not args.no_crop,
                       expansion=args.expansion)
    print(json.dumps({"out": args.out,
                      "chunks": [c["chunk_id"]+":"+str(len(c["frames"])) for c in man["chunks"]],
                      "selected": man["selected_frame_ids"], "gates": man["gates"]}, indent=2))

if __name__ == "__main__":
    main()
