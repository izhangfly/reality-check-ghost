import json,glob,collections,sys
d={}
for a in ['S8w','S9']:
    d[a]={}
    for f in glob.glob(f'/home/deploy/team/intmatrix/runs15/{a}.jsonl*'):
        for l in open(f):
            r=json.loads(l); d[a][(r['task'],int(r['seed']))]=r
common=sorted(set(d['S8w'])&set(d['S9']))
print('paired episodes',len(common))
for a in d:
    rows=[d[a][k] for k in common]
    wm=[r for r in rows if r.get('wrong_size_moved')]
    mm=[r for r in rows if r.get('kit_mismatch')]
    mmev=sum(len(r.get('kit_mismatch') or []) for r in rows)
    err=sum(1 for r in rows if r.get('error') or r.get('size_err'))
    pts=sum(r['points'] for r in rows)/max(len(rows),1); succ=sum(r['success'] for r in rows)
    pairs=collections.Counter((x['est_kit'],x['true_kit']) for r in rows for x in (r.get('kit_mismatch') or []))
    print(f"{a}: mean {pts:.1f} succ {succ}/{len(rows)} | episodes with a wrong-size part moved: {len(wm)} | episodes with est!=true kit at grasp: {len(mm)} ({mmev} events) | errors {err}")
    print('   est->true kit at grasp:', dict(pairs.most_common(8)))
    print('   wrong-size moved examples:', [(r['task'],r['seed'],[(x['kit'],x['move_mm']) for x in r['wrong_size_moved']]) for r in wm[:6]])
for k in [('s6_01_tray_bolt_m24x70',61001),('s6_07_tray_nut_m30',61061)]:
    for a in d:
        r=d[a].get(k)
        if r: print(k,a,round(r['points'],1),r.get('end_reason'),'wrong_moved',r.get('wrong_size_moved'),'mismatch',[(x['est_kit'],x['true_kit'],x['xy_mm']) for x in r.get('kit_mismatch') or []])
# paired diff on points
import random
diffs=[d['S9'][k]['points']-d['S8w'][k]['points'] for k in common]
if diffs:
    m=sum(diffs)/len(diffs); rng=random.Random(0); bs=sorted(sum(rng.choice(diffs) for _ in diffs)/len(diffs) for _ in range(4000))
    print(f"S9-S8w mean pts {m:+.1f} [{bs[200]:+.1f}, {bs[3799]:+.1f}] n={len(diffs)}")
