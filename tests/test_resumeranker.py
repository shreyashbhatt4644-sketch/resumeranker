import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app import cosine, extract_skills, load_sample, rank_jobs, tfidf_vectors, tokenize
class T(unittest.TestCase):
    def test_tokenize_stopwords(self): self.assertNotIn("the",tokenize("the python and sql"))
    def test_extract_skills(self):
        s=extract_skills("I know Python, SQL and Power BI.")
        self.assertIn("python",s); self.assertIn("power bi",s)
    def test_skill_word_boundary(self): self.assertNotIn("java",extract_skills("javascript developer"))
    def test_cosine_identical_high(self):
        vecs,_=tfidf_vectors(["python sql data","python sql data","cricket sport"])
        self.assertGreater(cosine(vecs[0],vecs[1]),0.99); self.assertLess(cosine(vecs[0],vecs[2]),0.1)
    def test_ranking_sorted_with_gaps(self):
        resume,jobs=load_sample(); ranked=rank_jobs(resume,jobs)
        self.assertEqual(len(ranked),5)
        scores=[r["combined_score"] for r in ranked]; self.assertEqual(scores,sorted(scores,reverse=True))
        self.assertEqual(ranked[0]["title"],"Software Developer")
    def test_gap_report(self):
        ranked=rank_jobs("python sql",[{"title":"Data Analyst","company":"X","description":"python sql tableau excel"}])
        self.assertIn("tableau",ranked[0]["missing_skills"]); self.assertIn("python",ranked[0]["matched_skills"])
if __name__=="__main__": unittest.main()
