"""Verify only the bundled construction fixtures and file checksums.

Not RGFormer, not a production database validator, not a substitute for model tests.
Python 3.11 standard library; no external dependencies.
"""
import argparse
import hashlib
import json
import math
import sqlite3
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "examples" / "database"
GEOM = ROOT / "examples" / "geometry"
TOL = 1e-6

def require(ok, message):
    if not ok:
        raise AssertionError(message)

def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def close(a, b):
    return math.isclose(a, b, rel_tol=TOL, abs_tol=TOL)

def dot(a, b):
    return sum(x*y for x,y in zip(a,b))

def sub(a,b):
    return tuple(x-y for x,y in zip(a,b))

def norm(a):
    return math.sqrt(dot(a,a))

def axes(p):
    return tuple(zip(*p["rotation"]))

def world(p, local):
    return tuple(c+sum(p["rotation"][i][j]*local[j] for j in range(3))
                 for i,c in enumerate(p["center"]))

def local(p, point):
    return tuple(dot(a,sub(point,p["center"])) for a in axes(p))

def corners(p, thick=False):
    return [world(p,(a*p["length"]/2,b*p["width"]/2,e*p["thickness"]/2))
            for a in (-1,1) for b in (-1,1) for e in ((-1,1) if thick else (0,))]

def box_signature(p):
    # Exact-equivalence check for the small deliberately simple fixtures.
    return tuple(sorted(tuple(round(v,10) for v in q) for q in corners(p,True)))

def check_plate(p):
    require(len(p["center"])==3 and len(p["rotation"])==3 and
            all(len(row)==3 for row in p["rotation"]),"plate shape")
    require(all(math.isfinite(v) for v in p["center"]) and
            all(math.isfinite(v) for row in p["rotation"] for v in row),"finite geometry")
    require(all(math.isfinite(p[k]) and p[k]>0 for k in ("length","width","thickness")),"positive dimensions")
    u,v,n=axes(p)
    for i,a in enumerate((u,v,n)):
        for j,b in enumerate((u,v,n)):
            require(close(dot(a,b),float(i==j)),"orthogonal rotation")
    cross=(u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0])
    require(all(close(a,b) for a,b in zip(cross,n)),"right-handed rotation")

def check_fixture_db():
    expected_counts=[8,8,1,100,3]
    expected_patches=[1,2,1,1,2]
    uri=(DB/"index.sqlite3").resolve().as_uri()+"?mode=ro"
    conn=sqlite3.connect(uri,uri=True)
    try:
        require(conn.execute("PRAGMA integrity_check").fetchone()==("ok",),"SQLite integrity")
        require(conn.execute("PRAGMA journal_mode").fetchone()[0]=="delete","standalone DB journal")
        meta=conn.execute("SELECT schema_version,database_id,sample_count,thickness_median_normalized FROM metadata").fetchall()
        require(len(meta)==1,"metadata cardinality")
        ver, dbid, S, h0=meta[0]
        require((ver,dbid,S)==(1,"rgformer_construction_fixture_v1",5),"fixture metadata")
        seen=set(); hs=[]
        for k in range(S):
            row=conn.execute("SELECT sample_id,scan,model FROM samples WHERE sample_index=?",(k,)).fetchone()
            require(row is not None,"missing index")
            sid,scan,model=row
            require(sid not in seen and sid==f"sample_{k+1:03d}","sample ID")
            seen.add(sid)
            pts=[tuple(map(float,l.split())) for l in (DB/scan).read_text(encoding="utf-8").splitlines()]
            require(len(pts)==expected_counts[k] and all(len(p)==3 and all(math.isfinite(v) for v in p) for p in pts),"TXT shape/count")
            obj=load_json(DB/model)
            require(obj["schema_version"]==1 and obj["frame"]=="normalized_input" and
                    obj["reference_plane"]=="midplane" and
                    obj["rotation_convention"]=="local_to_world_matrix_columns_u_v_n" and
                    obj["size_convention"]=="full_dimensions","reference schema")
            plates=obj["patches"]
            require(len(plates)==expected_patches[k],"reference plate count")
            for p in plates:
                check_plate(p)
                hs.append(p["thickness"])
            # Bundled points lie in at least one annotated solid; this is a fixture invariant,
            # NOT a general production rule or training loss.
            for pt in pts:
                require(any(all(abs(v)<=p[a]/2+TOL for v,a in zip(local(p,pt),("length","width","thickness"))) for p in plates),"fixture point/plate alignment")
            if k==3:
                require(len(set(pts))<len(pts) and len(pts)>64,"dense duplicate fixture")
            if k in (1,4):
                bounds=[(min(pt[j] for pt in pts),max(pt[j] for pt in pts)) for j in range(3)]
                require(any(q[j]<bounds[j][0]-TOL or q[j]>bounds[j][1]+TOL for q in corners(plates[1]) for j in range(3)),"occluded reference exceeds scan bounds")
        require(close(statistics.median(hs),h0),"offline thickness median")
        require(conn.execute("SELECT count(*) FROM samples").fetchone()==(S,),"fixture count")
        try:
            conn.execute("DELETE FROM samples WHERE sample_index=0")
        except sqlite3.OperationalError:
            pass
        else:
            raise AssertionError("database must be read-only")
    finally:
        conn.close()
    print("PASS fixture SQLite: 5 paired records, read-only indexed lookup, exact point/plate counts, alignment, median h0=0.02")

def distance_to_plate(x,p):
    a,b,c=local(p,x)
    return math.sqrt(max(abs(a)-p["length"]/2,0)**2+
                     max(abs(b)-p["width"]/2,0)**2+c*c)

def direction(src,dst,tol,g=16):
    hit=total=dsum=0.
    for p in src:
        w=p["length"]*p["width"]/(g*g)
        for i in range(g):
            for j in range(g):
                x=world(p,(((i+.5)/g-.5)*p["length"],((j+.5)/g-.5)*p["width"],0.))
                v=min(distance_to_plate(x,q) for q in dst)
                total+=w; hit+=w*(v<=tol); dsum+=w*v
    return hit/total,dsum/total

def check_cases():
    doc=load_json(GEOM/"cases.json")
    for case in doc["cases"]:
        ref=load_json(GEOM/case["reference"])["patches"]
        obj=load_json(GEOM/case["prediction"])
        pred=obj["patches"]
        for p in pred+ref: check_plate(p)
        if obj["termination"]!="eos" or not pred:
            got=dict(C=0.,Q=0.,F=0.,mean_distance=None,mean_normalized_distance=None,volume_iou=0.)
        else:
            points=[q for p in ref for q in corners(p)]
            D=max(norm(sub(a,b)) for a in points for b in points)
            tol=D*doc["surface_tolerance_ratio"]
            C,df=direction(ref,pred,tol)
            Q,dr=direction(pred,ref,tol)
            F=2*C*Q/(C+Q) if C+Q else 0.
            md=(df+dr)/2
            # Analytic volume checks are restricted to fixture equality or completely
            # disjoint slabs; this does not implement the production IoU integrator.
            if set(map(box_signature,pred))==set(map(box_signature,ref)):
                iou=1.
            else:
                pz=[x[2] for p in pred for x in corners(p,True)]
                rz=[x[2] for p in ref for x in corners(p,True)]
                require(max(pz)<min(rz) or max(rz)<min(pz),"unexpected analytic volume fixture")
                iou=0.
            got=dict(C=C,Q=Q,F=F,mean_distance=md,mean_normalized_distance=md/D,volume_iou=iou)
        for k,v in case["expected"].items():
            require((got[k] is None if v is None else got[k] is not None and close(got[k],v)),f"{case['case']}: {k}")
    print("PASS geometry expectations: 6 cases (identity, D4, offset, empty EOS, timeout, duplicate)")

def check_hashes():
    path=ROOT/"SHA256SUMS.txt"
    count=0
    for line in path.read_text(encoding="utf-8").splitlines():
        digest,rel=line.split("  ",1)
        p=ROOT/rel
        require(p.is_file(),f"missing file: {rel}")
        require(hashlib.sha256(p.read_bytes()).hexdigest()==digest,f"checksum mismatch: {rel}")
        count+=1
    print(f"PASS file checksums: {count} files")

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fixtures-only",action="store_true",help="skip checksum manifest (package creation only)")
    args=ap.parse_args()
    if not args.fixtures_only: check_hashes()
    check_fixture_db()
    check_cases()
    print("PASS construction materials only; RGFormer model/Windows/CUDA tests remain pending.")

if __name__=="__main__":
    main()
