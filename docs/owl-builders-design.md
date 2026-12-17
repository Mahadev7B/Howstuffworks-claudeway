# Owl Builders — Design Reference

Durable record of design decisions made **December 13–16, 2026**.

This document is the design reference for Owl Builders. **Level 1 (Guided First Home) is specified.** Levels 2, 3, and 4, and the owl character's in-scene appearance, are open design items for the Lil Owl Game Designer. Concept notes below are starting context. They are not locked specifications.

Nothing in this document authorizes a merge to `main` or a production deploy. See [Standing rules and governance](#6-standing-rules-and-governance).

## 1. Level 1 specification (Guided First Home)

Level 1 is a fully owl-guided first home. The child does not explore freely until that home is finished.

The guided sequence is:

1. Place the first wall.
2. Snap the four walls into a closed room.
3. Add the floor.
4. Add the door.
5. Add the roof.

When the home is complete, the view stays a 3/4 angled showcase. It is never parked flat, straight-on against one wall.

### Voice, start, and controls

- Voice prompts are **pre-recorded Kokoro** clips, committed as static audio files and served from Render. A play session makes **zero live TTS calls and zero live AI calls**.
- **Start** unlocks browser audio, then offers **Resume** and **Start fresh**.
- **Mute** is available as a control. While muted, active audio pauses immediately and new clips do not start.
- **Replay** ("Hear it again") is shown only during active play. It does not appear on the start screen.
- **Delete my builds** stays reachable, as the privacy policy requires.

### Look

Level 1 uses a self-hosted Three.js build at `static/owl_builders/vendor/three.min.js`. The look matches the December 13 frosted ice-blue two-story glass reference:

- Translucent glowing-glass materials.
- Deep navy starry backdrop.
- Glowing blueprint floor grid.
- Frosted translucent ice-blue / cyan glass walls with crisp white-cyan beveled edges.
- A clean architectural overhang roof, or a pitched glass roof.
- A stepped glowing floor foundation.
- A warm golden framed glass doorway.
- A 3/4 angled showcase camera, including on completion.

### Site branding and constraints

- Type is self-hosted **Baloo 2** and **Nunito**, loaded from `static/fonts/fonts.css`.
- The site Lil Owl mark is `static/brand/owl-cutout.png`.
- The game is served only from `www.asklilowl.com`.
- The page makes **zero cross-origin requests** and loads **no third-party CDNs**.
- The game sits behind the site password and the `OWL_BUILDERS_ENABLED` feature flag.

## 2. Known issues fixed and in progress in PR #25

PR [#25](https://github.com/Mahadev7B/Howstuffworks-claudeway/pull/25) (`cursor/owl-builders-entry-db46`) is the entry and polish branch for this work. It is **held for the visual upgrade** before merge: the 3D frosted glowing-glass material, the architectural geometry, and the 3/4 showcase camera.

Already on that branch:

- Homepage (`/`) and `/play` index cards link to `/play/owl-builders` when `OWL_BUILDERS_ENABLED` is on. Those links stay out of the sitemap and `robots.txt`.
- The dead **Let's build** button is fixed: `#start-play` no longer loses clicks to canvas `pointer-events`, session errors surface, and entry goes straight to Wall one.
- Fonts match the site: self-hosted Baloo 2 and Nunito load, and the mark is `owl-cutout.png`.
- Leftover **Hear it again** and **Mute** controls are gone from the start screen.
- **Mute** works: it pauses audio that is already playing and blocks new clips while muted.

## 3. Visual target for later levels (December 13 concept)

The north-star picture for future levels is a multi-story frosted ice-blue translucent glowing-glass architectural home. Stairs and interior rooms read through the glass. A later v2 pass converts that glass build into finished real exterior styles such as modern, brick, siding, or stone.

That picture is the visual target. It is not a Level 2, 3, or 4 specification.

## 4. Open design items — Levels 2, 3, and 4

**Levels 2, 3, and 4 have not been formally specified or briefed.** They remain open design items for the Lil Owl Game Designer.

The notes below are the **December 14 concept-only progression**. They are starting context for that briefing. They are not locked specs.

### Level 2 (concept)

A second room, still in glowing-glass snap-to-grid mode. The child picks which wall or floor piece to start from. The owl steps back and intervenes only on stalls or geometry errors. Voice stays on a fixed phrase list.

### Level 3 (concept)

An exterior style picker (for example Brick, Siding, Stone) wraps the glowing-glass interior in a matching outer shell.

### Level 4 (concept)

"Build on your own": extra rooms, extensions, a tower, a porch, and multi-story building with stairs. Geometry rules still apply. The reward is a normal 3D inside walk-through. No VR headset is required.

### Later expansion ideas (December 13)

Recorded only as ideas, not as a level:

- Multi-story floors.
- Stairs.
- Interior water features (pre-made animated pools and fountains).
- A metric toggle.

## 5. Owl character appearance (open design item)

There is **no formal written appearance spec** and **no 3D owl model** scoped yet. Level 1 uses the 2D `owl-cutout.png` in the top bar.

Open questions for the Game Designer:

- Small corner mascot, or a full-screen tutorial presence?
- How do skip and replay behave?
- Does the in-scene owl adopt the faceted translucent golden-glass owl from the December 14 concept sketches?

## 6. Standing rules and governance

These rules stay in force for Owl Builders and for the rest of the site:

- **Zero paid API calls and zero live AI calls per play.**
- Voice is pre-recorded Kokoro audio, committed as static files and self-hosted on Render. No third-party CDNs.
- **Lil Owl Lawyer sign-off** is required before any new play-data tables, retention changes, consent or COPPA changes, or privacy wording changes.
- **Nothing merges to `main` or deploys to production without Mahadev's explicit OK, in his own words.**
- Stripe stays survey-only.
- The 30 library lessons stay free.
