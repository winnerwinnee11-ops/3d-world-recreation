import argparse, json
from .pipeline import mock_movie, run, run_real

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
    r.add_argument("--no-crop", action="store_true",
                   help="skip cropdetect letterbox stripping")
    args = p.parse_args()
    if args.cmd == "demo":
        shots, frames = mock_movie(); man = run(shots, frames, args.out)
    elif args.cmd == "make-test-movie":
        from .synthetic import make_test_movie
        print(json.dumps(make_test_movie(args.out), indent=2)); return
    else:
        man = run_real(args.movie, args.out, rights=args.rights, fps=args.fps,
                       transition=args.transition, classifier=args.classifier,
                       aligner=args.aligner, crop_letterbox=not args.no_crop)
    print(json.dumps({"out": args.out,
                      "chunks": [c["chunk_id"]+":"+str(len(c["frames"])) for c in man["chunks"]],
                      "selected": man["selected_frame_ids"], "gates": man["gates"]}, indent=2))

if __name__ == "__main__":
    main()
