# 6-DOF powered descent guidance

![Monte Carlo run 848, the largest initial offset of the campaign, replayed at 2x speed](docs/media/hero.gif)

Fuel-optimal landing guidance for a single-engine reusable rocket, flown closed loop in a 6-DOF simulation.
Successive convexification (SCvx) solves the free-final-time trajectory from a 3-DOF lossless-convexification
warm start and re-plans every 2 s. Time-varying LQR tracks it at 50 Hz against a 200 Hz truth plant with wind,
engine lag, dispersed mass and aero, and navigation error.

## Results

<!-- results:begin -->
| Result | Measured |
| --- | --- |
| Monte Carlo landings within all touchdown limits (re-guidance + TVLQR, 1000 dispersed runs) | **1000 / 1000** (95 % CI 99.6-100.0 %) |
| Touchdown miss, CEP50 / CEP95 / worst | 0.44 m / 0.94 m / 1.30 m |
| Touchdown vertical speed, median / worst (limit 2.5) | 1.30 / 1.58 m/s |
| Touchdown tilt, p99 / worst (limit 5°) | 0.47° / 0.82° |
| In-flight re-solve wall time, median / p99 / worst | 127 / 307 / 397 ms (0 of 8905 over the 1 s budget) |
| Same cases without re-guidance (one-shot + TVLQR) | 983 / 1000, CEP95 1.49 m |
| Largest in-flight tilt, p99: guidance model with aero / vacuum (plan limit 20°) | 24.1° / 30.9° |
| At 3× the documented dispersions (300 runs): re-guidance / one-shot | 91.7 % / 34.3 % |
| Open-loop propagation of the SCvx solution, final position error (4 scenarios) | 0.08-0.42 mm |
| 6-DOF fuel above the 3-DOF lossless-convexification bound (4 scenarios) | 0.4-8.0 % |
| Lossless convexification: nodes where the relaxation is not tight (gap > 1e-4), 8 solves | 1 of 240 (median gap 2e-07) |
| PTR iterations to converge from the 3-DOF warm start | 10-19 |
| Solve time: per PTR iteration / full solve, mean | 28 ms / 312 ms |
<!-- results:end -->

## Run it

```bash
uv sync                                  # Python 3.12+
make test                                # fast test suite
uv run pdg fly --scenario crossrange     # one landing in a few seconds
make all                                 # every number, figure and the 3D viewer (~50 min)
```

Interactive replay: open `viewer/dist/index.html`.

## More

- [Full write-up](docs/details.md): architecture, design decisions, references
- [Results tables](docs/results.md) and [theory and derivations](docs/theory.md)

## License

MIT, see [LICENSE](LICENSE).
