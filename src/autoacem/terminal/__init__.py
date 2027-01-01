"""Terminal hosting for the console's Claude panel, free of Qt (DESIGN §3.26).

``pty_process`` runs a child on a pseudo-terminal (POSIX pty, Windows ConPTY);
``claude`` decides which Claude Code to run, where, and what it is told;
``seen`` is the Read hook and the spool of pictures Claude has looked at;
``views`` renders and describes pictures for Claude (``autoacem look``, ✻). The
Qt half — the xterm.js view, the dockable panel, Claude's view — lives in
``autoacem.qtui``.
"""
