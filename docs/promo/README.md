# Promo video

`recognar_promo.mp4` (72 s, 1080p, no voice) is generated from the files in this folder:

| File | What it is |
|---|---|
| `promo.html` | The animation: every scene, text and illustration. Open it in a browser to watch it live. |
| `music.py` | The soundtrack (score + sound effects), synthesised and locked to the scene timings in `promo.html`. |
| `render.mjs` | Renders `promo.html` frame by frame with Playwright and encodes it with ffmpeg. |
| `poster.jpg` | The still used in the main README. |

Rebuild (macOS: the headlines use the system *New York* font):

```bash
node docs/promo/render.mjs <path to playwright-core> /tmp/promo_video.mp4 30
.venv/bin/python docs/promo/music.py /tmp/promo_music.wav
ffmpeg -i /tmp/promo_video.mp4 -i /tmp/promo_music.wav -c:v copy -c:a aac -b:a 192k -shortest docs/promo/recognar_promo.mp4
```

If you change scene timings in `promo.html` (`SC`, `WIPES`), update the matching constants at
the top of `music.py`.

The video is illustrative. "Chair 3 moved" is shown as a single event; today Recognar reports
it as a new static object plus the old one going `not_seen`.
