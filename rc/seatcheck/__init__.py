"""seatcheck_v1: post-place seated / near-miss / empty verifier on the VERIFY wrist view (learned component).

    rc/seatcheck/capture.py   sim side: at Hint.VERIFY snapshot the engine state, perturb the placed part, label each
                              variant with the engine's own goal test, render the wrist view, crop around the seat
    rc/seatcheck/model.py     judge-safe: crop geometry, the small CNN, CPU inference (<8 ms per call)
    tools/gen_seatcheck.py    Modal data generator (L40S, EGL) + trainer (H100) + held-out report
"""
