"""The TEM command surface: what an operator does at the TEM console, one bounded,
logged action at a time.

``autoacem tem <command>`` is the entry point; :mod:`.commands` is the command
table, :mod:`.runner` runs one action through the plan driver, :mod:`.door` is
the operator's stop, :mod:`.journal` the step log, :mod:`.observe` the
before/after frames, :mod:`.tiltcomp` tilt compensation and :mod:`.preflight`
the start-of-session self-check.
"""
