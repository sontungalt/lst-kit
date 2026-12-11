---
name: game-audio
description: Plan gameplay sound cues and check timing, layering, and mix priorities.
---

# Game audio

1. List the gameplay events the player needs to hear. For each cue, specify its trigger, whether it is world-space or UI audio, and whether repeated events can overlap.
2. Give each cue one job. For example, a pickup can use a short attack for confirmation and a quiet tail to convey its size. Save longer or layered cues for rarer events.
3. Define the mix order across gameplay cues, UI, ambience, and music. Set a cooldown or voice limit for cues that can fire rapidly. Keep important cues readable when several events happen together.
4. Check the result on headphones and a phone speaker. Test the cue by itself, against the busiest mix, and under repeated triggering. Listen for clipping, masking, and tails that pile up.

For a proposed sound, give the trigger, source or asset requirements, timing, and an in-game check. If a project already has audio settings or a mixer, use those conventions.
