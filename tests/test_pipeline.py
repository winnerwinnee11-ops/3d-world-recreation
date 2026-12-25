import sys, pathlib, tempfile, unittest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]/"src"))
from world_recreation.pipeline import mock_movie, run
from world_recreation.keyframes import laplacian_variance
from world_recreation.dedup import cosine
from world_recreation.align import build_chunks
from world_recreation.models import AlignmentEdge

class TestPipeline(unittest.TestCase):
    def test_demo_chunks_and_gates(self):
        shots, frames = mock_movie()
        with tempfile.TemporaryDirectory() as td:
            m = run(shots, frames, td)
            self.assertEqual(len(m["chunks"]), 2)               # palace + street, not merged
            self.assertTrue(m["gates"]["sharpness_floor"])
            self.assertFalse(m["gates"]["upload_allowed"])      # private research rights gate
            rejected = [f for f in m["frames"] if f["reject_reason"]]
            self.assertTrue(any("blur" in f["reject_reason"] for f in rejected))
            for name in ("manifest.json","aligned_clip_plan.json","atlas_payload.json","hyworld_payload.json"):
                self.assertTrue((pathlib.Path(td)/name).exists(), name)
    def test_zero_overlap_never_merges(self):
        chunks, orphans, acc, rej = build_chunks(["a","b","c","d"],
            [AlignmentEdge("a","b",0.6), AlignmentEdge("c","d",0.6), AlignmentEdge("b","c",0.0)])
        self.assertEqual(len(chunks), 0)  # chunks below min views -> orphans, no fake merge
        self.assertEqual(sorted(orphans), ["a","b","c","d"])
    def test_laplacian_and_cosine(self):
        sharp = [[0,255,0,255],[255,0,255,0],[0,255,0,255],[255,0,255,0]]
        flat = [[128]*4 for _ in range(4)]
        self.assertGreater(laplacian_variance(sharp), laplacian_variance(flat))
        self.assertAlmostEqual(cosine([1,0],[1,0]), 1.0)

if __name__ == "__main__":
    unittest.main()

class TestRealPipeline(unittest.TestCase):
    def test_synthetic_movie_end_to_end(self):
        from world_recreation.synthetic import make_test_movie
        from world_recreation.pipeline import run_real
        with tempfile.TemporaryDirectory() as td:
            movie = pathlib.Path(td)/"movie.mp4"
            make_test_movie(movie)
            m = run_real(movie, pathlib.Path(td)/"out", rights="own_capture")
            self.assertEqual(m["gates"]["shots_detected"], 6)   # truth: 6 shots
            self.assertEqual(m["gates"]["shots_kept"], 4)       # dialogue+credits dropped
            self.assertEqual(len(m["chunks"]), 2)               # palace + street, portal-joined
            self.assertEqual(m["orphan_frames"], [])
            rejected = [f for f in m["frames"] if f["reject_reason"]]
            self.assertTrue(any("blur" in f["reject_reason"] for f in rejected))
            for name in ("manifest.json","aligned_clip.mp4","contact_sheet.jpg",
                         "atlas_payload.json","hyworld_payload.json"):
                self.assertTrue((pathlib.Path(td)/"out"/name).exists(), name)

class TestUpgrades2026(unittest.TestCase):
    def test_hard_cut_default_no_xfade(self):
        from world_recreation.export import clip_plan, hyworld_payload
        from world_recreation.models import Keyframe
        f = Keyframe("frame_000", "s", 0.0, path="x.jpg")
        plan = clip_plan([{"chunk_id": "world_00", "frames": ["frame_000"]}],
                         {"frame_000": f})
        self.assertEqual(plan["transition"], "hard_cut")
        self.assertEqual(plan["segments"][0]["crossfade_s"], 0.0)
        hy = hyworld_payload([{"chunk_id": "world_00"}])
        self.assertIn("discrete", hy["preferred_input"])
        self.assertIn("crossfad", hy["warning"])

    def test_cropdetect_parse_and_geometry_groups(self):
        from world_recreation.media import parse_cropdetect
        from world_recreation.geometry import aspect_bucket, focal_group, group_frames
        from world_recreation.models import Keyframe
        txt = "crop=640:272:0:44\ncrop=640:272:0:44\ncrop=640:360:0:0"
        self.assertEqual(parse_cropdetect(txt)["h"], 272)
        self.assertEqual(aspect_bucket(640, 272), "2.39:1")
        self.assertEqual(aspect_bucket(640, 360), "16:9")
        self.assertEqual(focal_group(0.6), "wide")
        self.assertEqual(focal_group(1.0), "normal")
        self.assertEqual(focal_group(2.0), "tele")
        self.assertEqual(focal_group(None), "unknown")
        frames = [Keyframe("a", "s", 0, width=640, height=272),
                  Keyframe("b", "s", 1, width=640, height=360)]
        self.assertEqual(len(group_frames(frames)), 2)

    def test_adapter_registry_and_hard_gate(self):
        from world_recreation import adapters
        self.assertEqual(adapters.parse_vlm_label("Environment"), "environment")
        self.assertEqual(adapters.parse_vlm_label("face dialogue"), "dialogue")
        self.assertIn("non-commercial", adapters.ADAPTERS["qwen2.5-vl"]["licence"])
        self.assertIn("MIT", adapters.ADAPTERS["florence2"]["licence"])
        plan = adapters.gapfill_plan({"chunk_id": "world_00"})
        self.assertEqual(plan["label"], "generative_fill_not_measured")
        if not adapters.adapter_status("pi3")["available"]:
            with self.assertRaises(adapters.AdapterUnavailable):
                adapters.align_feedforward([], backend="pi3")

    def test_letterbox_stripped_and_discrete_frames(self):
        import subprocess
        from world_recreation.synthetic import make_test_movie
        from world_recreation.media import detect_letterbox, extract_frames
        from world_recreation.pipeline import run_real
        from PIL import Image
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            movie = td/"movie.mp4"; make_test_movie(movie)
            boxed = td/"boxed.mp4"  # 640x360 -> pad to 640x480 letterbox
            subprocess.run(["ffmpeg","-y","-v","error","-i",str(movie),
                            "-vf","pad=640:480:0:60:black","-c:a","copy",
                            str(boxed)], check=True)
            crop = detect_letterbox(boxed)
            self.assertIsNotNone(crop)
            self.assertTrue(crop["is_letterbox"], crop)
            self.assertLess(crop["h"], 480)
            frames = extract_frames(boxed, td/"fr", fps=1.0, crop=crop)
            with Image.open(frames[0][1]) as _im: w, h = _im.size
            self.assertLess(h, 480)
            m = run_real(movie, td/"out", rights="own_capture")
            self.assertEqual(m["gates"]["transition"], "hard_cut")
            self.assertGreater(m["gates"]["discrete_frames"], 0)
            self.assertTrue((td/"out"/"discrete_frames_index.json").exists())
            self.assertTrue(m["gates"]["geometry_groups"])

class TestMovieAgent(unittest.TestCase):
    FIXTURE = pathlib.Path(__file__).resolve().parents[1]/"examples"/"russian-ark"/"research_fixture.json"
    def test_research_fixture_and_plan_scoring(self):
        from world_recreation.research import research_movie
        from world_recreation.planning import build_world_plan
        dossier = research_movie("Russian Ark", year=2002, fixture=str(self.FIXTURE))
        self.assertTrue(dossier["single_take"])
        plan = build_world_plan(dossier, max_zones=3)
        # galleries route beats iconic-but-crowded ball on reconstruction score
        self.assertIn("galleries", plan["zones"][0]["name"])
        self.assertEqual(plan["zones"][0]["role"], "primary_hero")
        self.assertGreater(plan["zones"][0]["score"], plan["zones"][1]["score"])
        self.assertTrue(plan["rejected_candidates"])
        for z in plan["zones"]:
            self.assertIn("acceptance", z["target_clip"])
    def test_targeting_methods_and_stagger(self):
        from world_recreation.targeting import match_zone_windows, windows_cover
        plan = {"zones": [
            {"zone_id": "zone_00", "name": "A", "role": "primary_hero",
             "known_window": {"start_s": 10, "end_s": 70}, "search_terms": ["a"],
             "target_clip": {"goal_s": 240}},
            {"zone_id": "zone_01", "name": "B", "role": "secondary_portal",
             "known_window": None, "search_terms": ["street"],
             "target_clip": {"goal_s": 240}}]}
        shots = [{"shot_id": "s1", "start_s": 100, "end_s": 160,
                  "kind": "environment", "location": "main street"}]
        targets = match_zone_windows(plan, shots, duration_s=600)
        self.assertEqual(targets[0]["method"], "curated_known_window")
        self.assertEqual(targets[1]["method"], "shot_location_match")
        self.assertEqual(windows_cover(targets, 120), "zone_01")
        self.assertIsNone(windows_cover(targets, 300))
    def test_agent_end_to_end_synthetic(self):
        from world_recreation.synthetic import make_test_movie
        from world_recreation.pipeline import run_agent
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td); movie = td/"movie.mp4"
            make_test_movie(movie)
            result = run_agent("Russian Ark", movie, td/"out", year=2002,
                               fixture=str(self.FIXTURE), rights="own_capture",
                               max_zones=2)
            self.assertEqual(len(result["world_plan"]["zones"]), 2)
            self.assertTrue(result["manifest"]["chunks"])
            for name in ("research.json", "world_plan.json", "target_clips.json",
                         "target_clips_cut.json", "aligned_clip.mp4",
                         "manifest.json", "atlas_payload.json"):
                self.assertTrue((td/"out"/name).exists(), name)
            # unconfirmed windows are labelled, never claimed measured
            self.assertIn("unconfirmed", result["target_clips"][0]["method"])

class TestSpatialLyraFlow(unittest.TestCase):
    def _frames(self):
        from world_recreation.models import Keyframe
        return {f"f{i}": Keyframe(f"f{i}", f"shot_{i//2}", float(i*10),
                path=f"frames/f{i}.jpg", sharpness=400) for i in range(4)}
    def test_spatial_order_pose_and_overlap(self):
        from world_recreation.models import AlignmentEdge
        from world_recreation.spatial import order_spatially
        poses={f"f{i}":{"position":[float(i),0,0],"direction":[0,0,1]} for i in range(4)}
        order,method,_=order_spatially(["f3","f1","f0","f2"],[],poses=poses)
        self.assertEqual(method,"pose_nearest_neighbour")
        self.assertEqual(len(order),4)
        edges=[AlignmentEdge("f0","f1",0.9),AlignmentEdge("f1","f2",0.25),
               AlignmentEdge("f2","f3",0.9),AlignmentEdge("f0","f3",0.05)]
        order,method,steps=order_spatially(["f0","f1","f2","f3"],edges)
        self.assertIn("overlap_graph",method); self.assertEqual(set(order),{"f0","f1","f2","f3"})
    def test_gaps_provenance_and_lyra_plan(self):
        from world_recreation.models import AlignmentEdge
        from world_recreation.spatial import enrich_chunks_spatial, MEASURED_ANCHOR, GENERATIVE_CONTINUATION
        frames=self._frames()
        chunks=[{"chunk_id":"world_00","frames":["f0","f1","f2","f3"],"portal_to":[]},
                {"chunk_id":"world_01","frames":["f0"],"portal_to":[]}]
        edges=[AlignmentEdge("f0","f1",0.9),AlignmentEdge("f1","f2",0.25),AlignmentEdge("f2","f3",0.9)]
        gaps,plan,prov=enrich_chunks_spatial(chunks,edges,frames,orphans=["f9"])
        types={g["type"] for g in gaps}
        self.assertIn("weak_link_bridge",types)
        self.assertIn("disconnected_chunks",types)
        self.assertIn("coverage_unknown_no_poses",types)
        self.assertTrue(all(v==MEASURED_ANCHOR for k,v in prov.items() if k.startswith("f")))
        self.assertTrue(any(v==GENERATIVE_CONTINUATION for v in prov.values()))
        self.assertTrue(plan["jobs"])
        self.assertIn("Research",plan["facts"]["weights_licence"])
        for j in plan["jobs"]:
            self.assertEqual(j["output_provenance"],GENERATIVE_CONTINUATION)
            self.assertEqual(j["seed_provenance"],MEASURED_ANCHOR)
    def test_lyra_adapter_hard_gate(self):
        from world_recreation import adapters
        self.assertIn("lyra2",adapters.ADAPTERS)
        with self.assertRaises(adapters.AdapterUnavailable):
            adapters.expand_lyra2({})
