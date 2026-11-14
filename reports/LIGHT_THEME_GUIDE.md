# Light-theme dashboard: how to run it, switch between versions, and merge

The repository has **two looks** for the Streamlit dashboard. Both use exactly the same data, numbers and logic. Only the styling differs.

| Version | Branch | Look |
|---|---|---|
| Original | `main` | Dark navy theme |
| Light theme | `ui-redesign` | Light grey-blue page, white cards, one blue palette, no emoji |

A **branch** is just a named copy of the project's files. Switching branches changes the files in your folder, so the same command shows a different dashboard.

The original dashboard is also saved under the tag `before-ui-redesign`, so it can always be restored.

---

## 1. Run the light theme

### On a new computer (first time)

```bash
git clone -b ui-redesign https://github.com/sanjeevani1912/FlightPulse.git
cd FlightPulse
```
Then install the packages and start the dashboard (Windows PowerShell shown; Mac/Linux commands are in `reports/HOW_TO_RUN.md`):
```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\streamlit.exe run dashboard\app.py
```
Open `http://localhost:8501`.

### If you already cloned the project

```bash
git fetch origin
git checkout ui-redesign
```
Then start the dashboard exactly as above. Run the command **from the project folder**: the theme colours live in `.streamlit/config.toml` and are only read from the folder you start Streamlit in.

### How to tell which version you are looking at

```bash
git branch --show-current
```
It prints `ui-redesign` (light) or `main` (original dark).

---

## 2. Switch between the two versions

Switch to the original dark dashboard:
```bash
git checkout main
```
Switch back to the light theme:
```bash
git checkout ui-redesign
```
After switching, restart Streamlit (press `Ctrl + C`, then run the command again) or click **Rerun** in the browser.

If Git refuses to switch because you have unsaved edits, save them first:
```bash
git status
git add -A
git commit -m "describe your change"
```

### See both at the same time (two folders, two ports)

```bash
git worktree add ../FlightPulse-light ui-redesign
```
This creates a second folder next to the project that contains the light version. Run each version on its own port, from its own folder. Original (in the project folder):
```powershell
.venv\Scripts\streamlit.exe run dashboard\app.py --server.port 8501
```
Light theme (in the new folder, borrowing the first folder's Python environment; adjust the path if needed):
```powershell
..\FlightPulse\.venv\Scripts\streamlit.exe run dashboard\app.py --server.port 8502
```
Then open `http://localhost:8501` and `http://localhost:8502` side by side. To remove the extra folder later:
```bash
git worktree remove ../FlightPulse-light
```

### What exactly differs?

```bash
git diff main ui-redesign --stat
```
Only `dashboard/app.py`, `.streamlit/config.toml` and `dashboard/.streamlit/config.toml` should differ (plus this guide).

---

## 3. Make the light theme the main version (merge)

Do this only when you are sure. Nothing is lost: the original stays saved under the tag `before-ui-redesign`.

```bash
git checkout main
git merge ui-redesign
git push origin main
```
The merge should be automatic, because `main` only gained documentation files while the redesign changed the dashboard files. Check with `git log --oneline -5`.

If Git reports a conflict (very unlikely), run `git merge --abort` to cancel and ask for help; nothing has changed yet.

### Undo a merge you regret

If the merge is **not pushed yet**:
```bash
git reset --hard ORIG_HEAD
```
If it **is already pushed**, undo it with a new commit (safe, keeps history):
```bash
git log --oneline -5
git revert -m 1 <the merge commit id shown by git log>
git push origin main
```
Or restore just the old dashboard files from the saved tag:
```bash
git checkout before-ui-redesign -- dashboard .streamlit
git commit -m "Restore the original dark dashboard"
git push origin main
```

---

## 4. Throw the light theme away

Delete the branch on your computer and on GitHub (this does not touch `main`):
```bash
git checkout main
git branch -D ui-redesign
git push origin --delete ui-redesign
```

---

## 5. Putting a version online (Streamlit Community Cloud)

When you create the app on `share.streamlit.io`, the form asks for the **branch**. Choose `ui-redesign` for the light version or `main` for the original. The main file is `dashboard/app.py` in both cases. The repository normally has to be public for the free tier. These steps are untested for this project.

---

## 6. If something looks wrong

| Symptom | Likely cause and fix |
|---|---|
| The page is still dark | You are on `main`, or you started Streamlit from a different folder. Run `git branch --show-current` and start it from the project folder |
| Icons appear as words such as `keyboard_double_arrow` | You are running an old copy of the light theme. Run `git pull` on `ui-redesign` |
| Text overlaps in charts | Same: update with `git pull` on `ui-redesign` |
| `Missing files` message | An incomplete copy. Clone again, or follow `reports/HOW_TO_RUN.md` |
| The port is busy | Add `--server.port 8502` to the Streamlit command |
