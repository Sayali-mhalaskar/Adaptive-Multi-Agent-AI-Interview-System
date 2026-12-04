"""One-off cleanup: remove duplicate resume rows (same user + same text).
Keeps the one used by interview sessions, else the one with a job role, else the newest.
Usage: python dedupe_resumes.py [path/to/interview_system.db]"""
import os, sqlite3, sys
db = sys.argv[1] if len(sys.argv) > 1 else "interview_system.db"
c = sqlite3.connect(db)
rows = c.execute("select id,user_id,branch,raw_text,job_role,filepath,created_at from resumes").fetchall()
used = {r[0] for r in c.execute("select distinct resume_id from interview_sessions")}
groups = {}
for r in rows:
    groups.setdefault((r[1], r[2], r[3]), []).append(r)
for g in groups.values():
    if len(g) < 2: continue
    g.sort(key=lambda r: (r[0] in used, bool(r[4]), r[6]), reverse=True)
    for r in g[1:]:
        if r[0] in used: continue
        c.execute("delete from resumes where id=?", (r[0],))
        try: os.remove(r[5])
        except OSError: pass
        print("removed duplicate resume id", r[0])
c.commit()
