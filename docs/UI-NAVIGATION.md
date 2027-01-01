# The console: navigation and layout

The console makes its functions searchable and keeps the Run panel for the
current workflow.

## Operator flow

1. Open **Workflows** from the toolbar, or **Choose workflow** or **Change
   workflow** in the Run panel. Filter by category, search by name or
   description, or open **Pinned**.
2. Select **Configure workflow** or press Enter. This prepares a form and shows
   the Run panel if it was hidden. It never acquires and never changes the
   column.
3. Adjust the parameters. You can preview the plan. Press **Run** to execute it.
   The form scrolls; Run and Stop stay at the bottom.
4. Switching workflows keeps each form, nested values included, until the
   console closes. It clears the previous workflow's preview and result. A
   running workflow locks its selection and its parameters until it ends.

**Find a command** also reaches session commands, workspace splits, settings,
the Twin tools, the ptychography lookup table (category Tools, and also Twin ▸
Ptychography lookup…) and commands that show a panel. Menu actions keep their
handlers and guards, and the native File, View, Settings and Twin menus remain.
Pins are preferences and survive a restart. Draft forms live in memory only.
They are never written into the experiment or applied to the instrument.

| Action | Windows / Linux | macOS |
|---|---|---|
| Find a command | Ctrl+K | Cmd+K |
| Browse workflows | Ctrl+Shift+P | Cmd+Shift+P |
| Move through results | Up / Down | Up / Down |
| Open the selection | Enter | Enter |
| Close the browser | Escape | Escape |

## Layout: status in the bar, actions in the docks

**The rule:** a dock is for what the operator *acts on*. What they only *glance
at* goes on one line, the status bar, as segments that say the fact and open the
panel when clicked. Column state stays readable while a workflow is set up.

Status (`tests/test_console_glance.py`):

- **The column board folds** into a one-line header of the Instrument dock: a
  lamp, the vacuum, the mode, the beam and the time of the reading. A click
  unfolds it. The fold state is a preference.
- **Metadata belongs to the frame.** The ⓘ button on a window's title bar shows
  a translucent inspector over the image's top-right corner. It stays current
  while hidden and is remembered in the session's layout.
- **The log is a drawer.** One strip under the workspace shows the last event and
  a badge for unread ones. Its handle, or View ▸ Acquisition log, opens the full
  log at the bottom.
- **The status bar** carries the column's verdict, the held GPU
  (`▮ GPU: B200 held · 2 h 11 min`) and the task counts
  (`⟳ 1 running · 3 done`). A click on one opens where it comes from.

Actions (`tests/test_console_sidebar.py`):

- **A 48 px activity bar** on the left (`qtui/sidebar.py`) has one icon per
  panel (Run, Results, Positions, Compute, Atomic engineering, Tools), and one
  panel shows at a time. Clicking the lit icon folds the sidebar. The *Show …*
  commands and the menus reach the same panels through
  `ConsoleWindow.show_sidebar`. The panel shown last is a preference. The
  sidebar hides the other panels and does not stack them, so the window still
  fits a laptop.
- **The Compute panel** keeps its GPU card on top, with three tabs: *Tasks* (the
  table and the end of the log), *Results* (one row per imported
  reconstruction; a double-click opens it) and *Cluster* (the site's facts and,
  on demand, the scheduler's estimate of the start time for each GPU type).
- **Verbs on the data** (`qtui/verbs.py`): a registry without Qt says which verbs
  a series gets by its kind. Any series gets *Open in a workspace window*. A 4D
  series gets *Reconstruct on GPU…* when the compute plane has the kind. A
  window adds *Show metadata* and *Atomic engineering*. A Panther segment series
  (`panther-segments-…`) gets *Reconstruct iDPC…* and *Export segments (.npz)…*
  (DESIGN §3.22). The right-click menus of the gallery and of the windows are
  built from the registry, so a new capability is one entry.
- **Toasts** (`qtui/toast.py`): a finished reconstruction, a failed task or a GPU
  that came up is a card in the workspace's corner with one action. It goes away
  by itself.

The sidebar on Run, with a frame's inspector and a toast:

![Console with the Run panel, the frame inspector and a toast](screenshots/console-run-panel.png)

The sidebar folded, with the log drawer open:

![Console with the sidebar folded and the log open](screenshots/console-sidebar-folded.png)

The Atomic engineering panel needs about 1000 px of window height.

## Tools: one entry for what runs beside the work

Some functions are the work: a workflow acquires, then ends. Others serve it and
must outlast any one acquisition, such as the drift tracker (DESIGN §3.25). They
do not float in windows of their own. Clicking a tool gives it a pane beside the
work area, and one list shows every tool that is running
(`qtui/tool_views.py`, `tests/test_console_tools.py`):

- **The Tools icon** (a wrench) opens a panel with two lists. **Running** holds
  every tool that is running, waiting for live frames, or failed, with its lamp,
  its status line and Stop. **Available** holds the rest. A failed tool stays
  under Running with its reason until it is started again.
- **Clicking a tool splits the work area.** The workspace keeps its tiles on the
  left, and the tool's pane opens in a column on the right, two fifths of the
  width the first time. The column sits beside the workspace *tabs*, not inside
  one. Switching workspaces, or a run that opens its own tiles, leaves the tool
  in view.
- **The pane's ✕ hides the view, never the tool.** Start and Stop are in the pane
  (parameters apply at Start), and Stop is also in the list. Closing the console
  stops every tool first.
- **A status-bar segment** (`1 tool: drift correction`) is there whenever a tool
  runs: amber, or red when one failed. A click opens the list.
- **Tools see every live-view frame**, shown or not, on a worker thread, so a
  1024 px frame never freezes the console. The pane says how many live frames
  the tool used and how far apart they were. It warns when processing is slower
  than the live view (DESIGN §3.25).
- **Drift correction** needs no second step. Start measures the drift over a few
  frames with the stage still. Then the status reads "correcting: piezo moving
  at … against the drift", and it corrects underneath every acquisition until
  Stop. When live view stops, the tracker keeps its last velocity and resumes
  feedback with the next live frame.

## More pictures

All of these are the working console on the digital twin.

The workflow browser, light and dark:

![Workflow library, light](screenshots/workflow-library-light.png)

![Workflow library, dark](screenshots/workflow-library-dark.png)

A workflow's form and the column board, unfolded, in an earlier layout:

![Console with the workflow inspector](screenshots/console-navigation-light.png)

Twin ▸ Ptychography lookup…, which recomputes on every edit:

![Ptychography lookup table](screenshots/ptycho-lookup.png)

## Implementation

- `qtui/navigation.py` turns the recipe registry and the existing actions into
  searchable entries. A newly registered recipe appears without a second table.
  Category labels and their order affect presentation only, and a new category
  still shows.
- `qtui/panels/run_panel.py` keeps one form per visited workflow. `ParamsForm`
  builds the form from the recipe's parameter schema: detector choices at run
  time, units, limits and nested parameters.
- An open browser checks availability against the live state of the console,
  again just before activation. Its timer reads booleans only and never calls an
  instrument adapter. Settings and the independent Twin tools stay available
  during a run.
- The column board scrolls by itself, so the toolbar cannot squeeze its rows
  into each other on a short display.
- `autoacem doctor` imports the navigation module and lists the workflow entries
  without a window or a connection. That checks the imports and the registry,
  not the display.

```bash
uv run ruff check .
uv run pytest tests/test_navigation.py tests/test_qtui.py \
  tests/test_menu_center.py tests/test_menu_center_fixes.py \
  tests/test_console_session.py tests/test_workspace.py \
  tests/test_live_view_preference.py tests/test_column_board.py tests/test_cli.py -q
uv run autoacem console --config configs/twin-au.yaml
```
