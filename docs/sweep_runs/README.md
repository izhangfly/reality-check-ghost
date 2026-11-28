Raw per-episode rows of the random sweep (gzipped JSON, `{"episodes": [...]}`, same schema as tools/modal_stress.py output + `pack`, `profile`, `arm`), read by `tools/sweep_classify.py`.
- `b4_fresh.json.gz`: batch 4, build-sub9 bdd9413 + det_alex_v1 + statehead weights, 513 fresh episodes (packs configs/sweep/b4_*, branch random-sweep-sub9).
- `b5_fresh.json.gz`: batch 5, build-sub9p5 cacb762, 513 fresh episodes (packs configs/sweep/b5_*, branch random-sweep-sub95).
- `sh_ab.json.gz`: paired RC_STATEHEAD=0 vs 1 on the 17 batch-4 mis-sized failures (build-sub9, packed L40S, same seeds, --deterministic).
Scenes come only from the public rules and parts kit (tools/gen_standins.py, tools/gen_fastener_stress.py).
