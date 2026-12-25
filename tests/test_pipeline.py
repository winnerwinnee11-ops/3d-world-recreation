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
