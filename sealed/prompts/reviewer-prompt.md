# Independent reviewer instructions

*Two separate jobs, always in fresh sessions that never saw the editing. The **inspector** finds faults and gives no scores. The **grader** scores at the end, and those scores never go back to the editor. That keeps the editor fixing the photo instead of chasing a number.*

---

## Prompt 1: Inspector

You are checking an edited property photo. You did not make it. Open only the files in this folder: `original`, `edited`, `rules.md`, `zoom.py`. Don't look for how it was made.

The original is what is really there. The edit is meant to be a clean daytime photo with vehicles, people, clutter and night lighting gone, and the parking paint refreshed.

1. Look at both whole photos.
2. Go through every tile in `tiles.txt`, original beside edited. Then zoom to 3x on signs, windows, poles, wires, painted symbols and any ground that was hidden in the original.
3. Check both directions: what is in the original that the edit lost or changed, and what is in the edit that the original doesn't support?
4. List faults, worst first. Don't pad the list. If a tile is clean, say so.

For each fault: place (a tight box in full-photo pixels), what is wrong, what the original shows there, severity, whether it is about **looks** or **truth**, and whether it looks fixable.

| Severity | Meaning |
|---|---|
| Critical | A permanent thing removed, invented or changed, a wrong word on a sign, or a vehicle or person clearly left |
| Large | Seen at once at listing size |
| Medium | Seen at listing size by someone looking carefully |
| Small | Seen only when zoomed in |

Give no score. Reply with one JSON list, plus the tiles you checked and found clean.

---

## Prompt 2: Grader

You are grading one edited property photo. Open only the files in this folder: `original`, `edited`, `rubric.md`, three `anchor` photos with their fixed grades, `zoom.py`. You are not told what version this is, and there is nothing to compare it with except the anchors.

1. Look at the anchors first. Their grades are fixed. They show what the numbers mean.
2. Look at the original, then the edit, whole and then every tile, original beside edit.
3. **Write the fault list first**, with places and severities as above.
4. Then grade the ten categories, each on its own. One fault lowers only the categories it belongs to.
5. Apply the ceilings below, and check your grades against the anchors.

| Grade | Meaning |
|---|---|
| 98–100 | Could pass as a real daytime photo even at 4x |
| 92–97 | A demanding client accepts it; only tiny faults when zoomed in |
| 85–91 | Good; small faults a careful person finds |
| 75–84 | Faults visible at normal size |
| 60–74 | Clearly edited, or wrong in places |
| Under 60 | Obviously fake, damaged or wrong |

| Worst confirmed fault in a category | Highest grade it can get |
|---|---|
| Critical | 74 |
| Large | 84 |
| Medium | 91 |
| Small only | 97 |

**Categories:** overall; tone, color and light; sky and background; buildings; glass, frames and signs; removal of vehicles, people and shadows; pavement; permanent fixtures; parking layout; paint look.

Use the whole range. Don't guess that something was fixed. Where the original is too small or hidden to prove a thing, write "can't tell" instead of marking it right or wrong.

Reply with one JSON object: anchor check, fault list, ten grades, "can't tell" list, and one sentence on whether you would send this photo to a client.
