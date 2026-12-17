# Owl Builders — Design Reference

Durable record of design decisions made **December 13–16, 2026**.

This document is the design reference for Owl Builders. **Level 1 (Guided First Home) is specified.** The mascot is locked for every level (section 5). Where that mascot sits on screen is still open. **Levels 2, 3, and 4 have not been formally specified.** Exact level boundaries stay open until Mahadev selects them from the unlabeled Stage 1–7 build progression renders. December 14 concept notes below are starting context. They are not locked specifications.

**Level 5 — Calm Guided Interior Home Tour** is named on the roadmap (section 6). Concept work on Level 5 starts only after Level 4 is approved.

Nothing in this document authorizes a merge to `main` or a production deploy. See [Standing rules and governance](#7-standing-rules-and-governance).

## 1. Level 1 specification (Guided First Home)

Level 1 is a fully owl-guided first home. The child does not explore freely until that home is finished.

The guided sequence is:

1. Place the first wall.
2. Snap the four walls into a closed room.
3. Add the floor.
4. Add the door.
5. Add the roof.

When the home is complete, the view stays an improved lower architectural-hero 3/4 showcase. It is never parked flat, straight-on against one wall.

### Voice, start, and controls

- Voice prompts are **pre-recorded Kokoro** clips, committed as static audio files and served from Render. A play session makes **zero live TTS calls and zero live AI calls**.
- **Start** unlocks browser audio, then offers **Resume** and **Start fresh**.
- **Mute** is available as a control. While muted, active audio pauses immediately and new clips do not start.
- **Replay** ("Hear it again") is shown only during active play. It does not appear on the start screen.
- **Delete my builds** stays reachable, as the privacy policy requires.

### Look

Level 1 uses a self-hosted Three.js build at `static/owl_builders/vendor/three.min.js`. The look matches the December 13 frosted ice-blue two-story glowing-glass modern home, confirmed December 16. The home reads as architecture, kept clear of a magnetic building-tile look.

- Translucent glowing-glass materials.
- Deep navy starry backdrop.
- Glowing blueprint floor grid.
- Frosted translucent ice-blue / cyan glass walls with crisp white-cyan beveled edges.
- A clean architectural overhang roof, or a pitched glass roof.
- A stepped glowing floor foundation.
- A warm golden framed glass doorway.
- An improved lower architectural-hero 3/4 camera, including on completion.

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

## 3. Visual roadmap (December 13 target, confirmed December 16)

Mahadev confirmed the December 13 two-story frosted ice-blue glowing-glass modern home as the architectural target. The home reads as architecture, kept clear of a magnetic building-tile look. The showcase camera is an improved, lower architectural-hero 3/4 angle.

The north-star picture for future levels is that same multi-story frosted ice-blue translucent glowing-glass home, with stairs and interior rooms visible through the glass.

Real exterior materials — brick, siding, and stone — layered over the glass home are a planned follow-on phase. That phase starts after the glowing-glass architecture is achieved.

This roadmap is the visual target. It does not assign stages to Levels 1–4. Those boundaries remain open until Mahadev selects them from the unlabeled Stage 1–7 build progression renders.

## 4. Open design items — Levels 2, 3, and 4

**Levels 1–4** are the exterior build progression. They end at the revised Level 4 dream home with the luminous faceted golden glass owl. **Levels 2, 3, and 4 have not been formally specified or briefed** inside that span. They remain open design items for the Lil Owl Game Designer. Level 5 is named separately in section 6.

Exact Level 1–4 boundaries remain open pending Mahadev's selection from the unlabeled Stage 1–7 build progression renders.

The notes below are the **December 14 concept-only progression**. They are starting context for that briefing. They are not locked specs, and they do not decide which stage is which level.

### Level 2 (concept)

A second room, still in glowing-glass snap-to-grid mode. The child picks which wall or floor piece to start from. The owl steps back and intervenes only on stalls or geometry errors. Voice stays on a fixed phrase list.

### Level 3 (concept)

An exterior style picker (for example Brick, Siding, Stone) wraps the glowing-glass interior in a matching outer shell. December 16 logs brick, siding, and stone as a follow-on phase after the glowing-glass architecture (section 3), so this note is not a level assignment.

### Level 4 (concept)

"Build on your own": extra rooms, extensions, a tower, a porch, and multi-story building with stairs. Geometry rules still apply. The reward is a normal 3D inside walk-through. No VR headset is required.

### Later expansion ideas (December 13)

Recorded only as ideas, not as a level:

- Multi-story floors.
- Stairs.
- Interior water features (pre-made animated pools and fountains).
- A metric toggle.

## 5. Owl character appearance (locked mascot)

Mahadev approved the **luminous faceted golden glass owl with big golden eyes**, from the December 16 revised Level 4 hero card, as the Owl Builders mascot.

That mascot is consistent across **all levels, starting from Level 1**. Every level's concept renders, and the eventual Three.js implementation, use the same mascot asset, scaled appropriately for that level.

The site logo `static/brand/owl-cutout.png` stays the top-bar brand mark (section 1). It is the site mark. The in-game mascot is the golden glass owl.

Placement and HUD staging stay open for the Game Designer:

- Corner mascot, or in-scene tutorial staging?
- How do skip and replay behave?

## 6. Level 5 — Calm Guided Interior Home Tour

The roadmap names the levels in this order.

**Levels 1–4.** Exterior build progression, ending at the revised Level 4 dream home with the luminous faceted golden glass owl.

**Level 5 — Calm Guided Interior Home Tour.** The natural follow-on to the Level 4 outside-to-inside reveal, once the exterior dream home is complete. Kids move room to room at their own pace, with no running-around gameplay. Each room has one small, quiet activity or discovery moment tied to that room's purpose (for example, finding an item, or a simple matching or counting prompt). The feel is exploring a real home they built, rather than a game level or a timed challenge.

**Priority / sequencing.** Lock Level 1–4 concept renders and level boundaries from the Stage 1–7 build sequence first. Only after Level 4 is approved should work begin on Level 5 interior tour concepts.

## 7. Standing rules and governance

These rules stay in force for Owl Builders and for the rest of the site:

- **Zero paid API calls and zero live AI calls per play.**
- Voice is pre-recorded Kokoro audio, committed as static files and self-hosted on Render. No third-party CDNs.
- **Lil Owl Lawyer sign-off** is required before any new play-data tables, retention changes, consent or COPPA changes, or privacy wording changes.
- **Nothing merges to `main` or deploys to production without Mahadev's explicit OK, in his own words.**
- Stripe stays survey-only.
- The 30 library lessons stay free.
