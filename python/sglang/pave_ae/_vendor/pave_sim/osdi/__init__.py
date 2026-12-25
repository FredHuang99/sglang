"""OSDI'27 simulation extensions: Poisson workloads, configuration ladders, controllers and baselines.

Everything here is additive. The archived A-E engine paths in pave_sim.engine are untouched;
pave_sim.osdi.engine.OsdiSimulator subclasses them and only takes over when a run asks for an
OSDI controller.
"""
