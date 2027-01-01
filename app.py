"""ResumeRanker - resume-to-job matching with TF-IDF cosine + skill gaps.
Stdlib only, offline. Sample resume/jobs are synthetic and labelled.
"""
import json, math, re, sys
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
BASE=Path(__file__).parent
STOP=set("the a an and or of to in is are was were for on with as by at from this that it be we you will our your".split())
SKILLS=["python","sql","javascript","react","java","c++","html","css","git","linux","excel","power bi","tableau","machine learning","data analysis","statistics","rest api","flask","fastapi","node.js","mongodb","postgresql","mysql","sqlite","docker","aws","azure","pandas","numpy","nlp","rag","llm","etl","data engineering","business analysis","communication","agile","testing","ci/cd","typescript","php","django"]

def tokenize(text):
    return [t for t in re.findall(r"[a-z0-9+#.]+",text.lower()) if t not in STOP and len(t)>1]

def tfidf_vectors(docs):
    tokenised=[tokenize(d) for d in docs]; n=len(docs); df=Counter()
    for toks in tokenised: df.update(set(toks))
    idf={t:math.log((1+n)/(1+d))+1 for t,d in df.items()}
    vecs=[]
    for toks in tokenised:
        tf=Counter(toks); vec={t:(1+math.log(c))*idf[t] for t,c in tf.items()}
        norm=math.sqrt(sum(v*v for v in vec.values())) or 1.0
        vecs.append({t:v/norm for t,v in vec.items()})
    return vecs,idf

def cosine(a,b):
    if len(a)>len(b): a,b=b,a
    return round(sum(w*b.get(t,0.0) for t,w in a.items()),4)

def extract_skills(text, skills=SKILLS):
    low=" "+text.lower()+" "
    found=[]
    for s in skills:
        if re.search(r"(?<![a-z0-9])"+re.escape(s)+r"(?![a-z0-9])",low): found.append(s)
    return sorted(found)

def rank_jobs(resume_text, jobs):
    """jobs: list of dicts with title/company/description"""
    docs=[resume_text]+[j["description"]+" "+j.get("title","") for j in jobs]
    vecs,_=tfidf_vectors(docs); resume_vec=vecs[0]
    resume_skills=set(extract_skills(resume_text)); ranked=[]
    for job,vec in zip(jobs,vecs[1:]):
        job_skills=set(extract_skills(job["description"]))
        matched=sorted(resume_skills & job_skills); missing=sorted(job_skills-resume_skills)
        skill_pct=round(100*len(matched)/len(job_skills),1) if job_skills else 0.0
        score=cosine(resume_vec,vec)
        ranked.append({"title":job["title"],"company":job.get("company",""),
                       "tfidf_cosine":score,"skill_match_pct":skill_pct,
                       "combined_score":round(0.6*score+0.4*skill_pct/100,4),
                       "matched_skills":matched,"missing_skills":missing})
    return sorted(ranked,key=lambda r:-r["combined_score"])

def load_sample():
    resume=(BASE/"sample_data"/"sample_resume.txt").read_text(encoding="utf-8")
    jobs=json.loads((BASE/"sample_data"/"jobs.json").read_text(encoding="utf-8"))
    return resume,jobs

def serve(port=8005):
    resume,jobs=load_sample()
    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            u=urlparse(self.path); q=parse_qs(u.query)
            if u.path=="/api/rank":
                text=q.get("resume",[""])[0] or resume
                body=json.dumps(rank_jobs(text,jobs),indent=2).encode(); ct="application/json"
            elif u.path=="/":
                rows="".join(f"<tr><td>{r['title']}</td><td>{r['company']}</td><td>{r['combined_score']}</td><td>{r['skill_match_pct']}%</td><td>{', '.join(r['missing_skills'])}</td></tr>" for r in rank_jobs(resume,jobs))
                body=f"<!doctype html><title>ResumeRanker</title><body style='font-family:sans-serif;max-width:900px;margin:40px auto'><h1>ResumeRanker</h1><p>Synthetic sample resume vs sample jobs.</p><table border=1 cellspacing=0 cellpadding=6><tr><th>Role</th><th>Company</th><th>Score</th><th>Skills</th><th>Gaps</th></tr>{rows}</table></body>".encode(); ct="text/html"
            else: self.send_response(404); self.end_headers(); return
            self.send_response(200); self.send_header("Content-Type",ct); self.end_headers(); self.wfile.write(body)
        def log_message(self,*a): pass
    print(f"ResumeRanker at http://localhost:{port}"); HTTPServer(("",port),H).serve_forever()

def main(argv=None):
    argv=list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0]=="rank":
        resume,jobs=load_sample()
        if len(argv)>1: resume=Path(argv[1]).read_text(encoding="utf-8")
        print(json.dumps({"resume_skills":extract_skills(resume),"ranked_jobs":rank_jobs(resume,jobs)},indent=2))
    elif argv and argv[0]=="skills":
        print(json.dumps(extract_skills(" ".join(argv[1:]))))
    else: serve(int(argv[0]) if argv else 8005)

if __name__=="__main__": main()
