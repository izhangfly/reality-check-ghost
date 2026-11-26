"""Stand-in for the organisers' private `rc_engine` package, backed by MockCell, with the API shape seen in
their rehearsal code (CupsEnv, PUBLIC, schema.JointDelta, obs.images["top"], env.data / env.target /
env.cup_body ...). Only for testing rc.sim.rc_engine_env before Saturday: it checks OUR side of the adapter,
not the real engine's API, which must be re-verified at kick-off."""
