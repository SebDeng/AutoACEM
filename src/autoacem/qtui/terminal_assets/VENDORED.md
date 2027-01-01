# Vendored terminal assets

The Claude panel renders the `claude` CLI with xterm.js, the terminal that
VS Code's integrated terminal is built on. The files here are copied verbatim
from the npm registry (the UMD builds, with only the trailing
`//# sourceMappingURL` line removed), so the console works on a microscope
PC without network access. They are MIT-licensed: see `LICENSES.txt`.

| File | Package | Version | sha256 |
| --- | --- | --- | --- |
| `xterm.js` | `@xterm/xterm` | 6.0.0 | `98d0973151aff299…` |
| `xterm.css` | `@xterm/xterm` | 6.0.0 | `854a7c0fb70e8b1a…` |
| `addon-fit.js` | `@xterm/addon-fit` | 0.11.0 | `4df3789fa7bff5d5…` |
| `addon-web-links.js` | `@xterm/addon-web-links` | 0.12.0 | `e34337f790d1cc81…` |
| `addon-unicode11.js` | `@xterm/addon-unicode11` | 0.9.0 | `19b5afa48aa21fb5…` |

To update: `npm pack @xterm/xterm @xterm/addon-fit @xterm/addon-web-links
@xterm/addon-unicode11`, copy `lib/*.js` (and `css/xterm.css`) over these
files, drop the source-map line, refresh this table and `LICENSES.txt`, then
run `tests/test_claude_terminal.py` and open the panel once by hand. The UMD
globals `terminal.html` relies on are `Terminal`, `FitAddon.FitAddon`,
`WebLinksAddon.WebLinksAddon` and `Unicode11Addon.Unicode11Addon`.
