# Animation gallery assets

Mock tracking data for mplsoccer's animation examples, in SkillCorner
file format so it loads with `fast-forward-football`. Entirely made up
(Rolos Rejects vs Victorious Secret). No provider or proprietary data.

## Files

- `mock_match.json`: match metadata (teams, players, pitch size)
- `mock_tracking_extrapolated.jsonl`: 60 s of tracking at 10 fps
- `generate_mock_tracking.py`: regenerates both (edit + rerun freely)

## Messi v Getafe, 18 April 2007

Body pose for the vision cones example: Messi's solo goal, 14.4 s at
25 fps. **An estimate made with AI from TV footage, not measured
tracking data. Don't use it for analysis.** How it was made and what is
guessed is written up in
[soccerviewer-assets](https://github.com/andrewRowlinson/soccerviewer-assets/tree/main/messi-getafe-2007).

- `messi_getafe_pose.jsonl.gz`: copied from there unchanged
- `messi_getafe_match.json`: copied from there, plus what fast-forward
  needs for each player (`trackable_object`, `player_role.id` and
  `player_role.position_group`) and the frame range of the pose file

## Format notes (learned the hard way)

- fast-forward drops frames whose `possession.group` is null (dead
  ball), so the generator emits a possession carrier on every frame.
  The Messi clip has such frames: load it with `only_alive=False`.
- The tracking `player_id` must equal the match.json players' `id`
  (not `trackable_object`).
- `match_periods` start/end frames must cover the jsonl frame range.
- fast-forward goes by the `.gz` ending of a gzip file, which
  `urlretrieve` drops, so pass the opened file: `open(path, 'rb')`.
  A web address works too, but leaves a copy in `~/kloppy_cache`.
- fast-forward leaves out the points of the body (`joints`). Read them
  with pandas, and load with `orientation='static_away_home'`, or the
  positions are turned round and the points are not.
